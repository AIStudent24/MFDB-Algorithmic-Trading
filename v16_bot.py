"""Paper-only V16: deterministic signal replay, one execution attempt/session.
Run --preview first; --run --account-id ID explicitly arms the paper daemon.
"""
import argparse, os, json, time, logging, math, getpass
from pathlib import Path
from datetime import datetime, timedelta, time as walltime
from zoneinfo import ZoneInfo
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
import pandas as pd
import numpy as np
from v16_engine import FinalEngine, FinalConfig
from universe import FIXED_UNIVERSE

NY=ZoneInfo('America/New_York')
ROOT=Path(__file__).resolve().parent
CFG=FinalConfig(version=16,top=20,cadence='monthly')
SYMBOLS=FIXED_UNIVERSE+['SPY','BIL']
TRADE_SYMBOLS=set(FIXED_UNIVERSE)
START='2016-01-01'
LOG=logging.getLogger('V16')

class QuoteUnavailable(RuntimeError): pass

def price_reference(q, trade, stamp):
    # Prefer a fresh narrow quote. Otherwise use a recent executed trade,
    # not the potentially misleading midpoint/ask of a wide IEX quote.
    if q is not None:
        age=(stamp-q.timestamp.astimezone(NY)).total_seconds()
        bid=float(q.bid_price); ask=float(q.ask_price)
        if 0<=age<=120 and math.isfinite(bid) and math.isfinite(ask) and 0<bid<=ask:
            if (ask-bid)/ask<=.02: return (bid+ask)/2,ask,bid,'quote'
    if trade is not None:
        age=(stamp-trade.timestamp.astimezone(NY)).total_seconds()
        price=float(trade.price)
        if 0<=age<=300 and math.isfinite(price) and price>0:
            return price,price,price,'trade'
    return None


def now(): return datetime.now(NY)
def local_dt(day, val):
    if isinstance(val,datetime): val=val.time()
    if isinstance(val,str): val=walltime.fromisoformat(val)
    return datetime.combine(day,val,NY)

def extended_bootstrap_window(t, session):
    # One-time after-hours demo only, on normal full-length market days.
    # Never use overnight or half-day sessions for this initialization.
    if session is None or t.date()!=session.date: return False
    close=local_dt(session.date,session.close)
    return close.hour==16 and close.minute==0 and close<=t<local_dt(session.date,walltime(19,50))

def save(path,obj):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2,default=str)); os.replace(tmp,path)

def plan_changes(target,qty,px,equity,band=CFG.rebalance_band):
    if not math.isfinite(equity) or equity<=0: raise ValueError('Invalid equity')
    if any(not math.isfinite(w) or w<0 for w in target.values()) or sum(target.values())>1.000001: raise ValueError('Invalid targets')
    if any(not math.isfinite(p) or p<=0 for p in px.values()): raise ValueError('Invalid reference price')
    desired={s:int(math.floor(target.get(s,0)*equity/px[s])) for s in px}
    sells={}; buys={}
    for s,d in desired.items():
        q=qty.get(s,0); delta=d-q
        if q and d and abs(delta)*px[s]<band*equity: continue
        if delta<0: sells[s]=-delta
        if delta>0: buys[s]=delta
    return sells,buys

def allocate_buys(buys,limits,cash):
    # Reserve one percent of available cash and never rely on margin/buying power.
    budget=max(0,cash*.99); total=sum(buys[s]*limits[s] for s in buys)
    scale=min(1,budget/total) if total else 0
    return {s:int(math.floor(q*scale)) for s,q in buys.items() if math.floor(q*scale)>0}

def creds():
    return (os.environ.get('ALPACA_API_KEY') or os.environ.get('APCA_API_KEY_ID') or getpass.getpass('Paper API key: '),
            os.environ.get('ALPACA_SECRET_KEY') or os.environ.get('APCA_API_SECRET_KEY') or getpass.getpass('Paper secret key: '))

class Bot:
    def __init__(self,key,secret):
        from alpaca.trading.client import TradingClient
        from alpaca.data.historical import StockHistoricalDataClient
        self.trading=TradingClient(key,secret,paper=True)
        self.data=StockHistoricalDataClient(key,secret)
    def calendar(self,start,end):
        from alpaca.trading.requests import GetCalendarRequest
        return self.trading.get_calendar(GetCalendarRequest(start=start,end=end))
    def positions(self):
        from alpaca.trading.requests import GetOrdersRequest
        from alpaca.trading.enums import QueryOrderStatus
        a=self.trading.get_account()
        if a.trading_blocked or getattr(a,'account_blocked',False): raise RuntimeError('Account blocked')
        if float(a.cash)<0: raise RuntimeError('Negative cash; no margin allowed')
        if self.trading.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN)): raise RuntimeError('Existing open orders; reconcile before continuing')
        positions=self.trading.get_all_positions(); qty={}
        for p in positions:
            q=float(p.qty)
            if p.symbol not in TRADE_SYMBOLS or q<0 or abs(q-round(q))>1e-8:
                raise RuntimeError('Unrelated, short, or fractional position: '+p.symbol)
            qty[p.symbol]=int(round(q))
        return a,qty
    def signal(self,day):
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame
        from alpaca.data.enums import Adjustment,DataFeed
        # Full original warmup/replay. Calendar detects even a missing SPY session.
        start=pd.Timestamp(START).date(); sessions=self.calendar(start,day)
        idx=pd.DatetimeIndex([pd.Timestamp(x.date) for x in sessions]); parts=[]
        end=min(local_dt(day+timedelta(days=1),walltime(0)),now()-timedelta(minutes=16))
        for j in range(0,len(SYMBOLS),15):
            req=StockBarsRequest(symbol_or_symbols=SYMBOLS[j:j+15],timeframe=TimeFrame.Day,start=local_dt(start,walltime(0)),end=end,adjustment=Adjustment.ALL,feed=DataFeed.SIP)
            for attempt in range(3):
                try:
                    parts.append(self.data.get_stock_bars(req).df.reset_index()); break
                except Exception:
                    if attempt==2: raise
                    time.sleep(2**attempt)
        b=pd.concat(parts,ignore_index=True)
        b['date']=pd.to_datetime(b.timestamp,utc=True).dt.tz_convert(NY).dt.tz_localize(None).dt.normalize()
        b=b[b.date<=pd.Timestamp(day)]
        cl=b.pivot(index='date',columns='symbol',values='close').reindex(index=idx,columns=SYMBOLS)
        op=b.pivot(index='date',columns='symbol',values='open').reindex(index=idx,columns=SYMBOLS)
        for x in (cl,op):
            if x.empty or not np.isfinite(x.to_numpy()).all() or (x<=0).any().any():
                raise RuntimeError('Missing/invalid adjusted history: '+str(x.isna().sum().loc[lambda s:s>0].to_dict()))
        if idx[-1]!=pd.Timestamp(day): raise RuntimeError('Missing latest session')
        model=FinalEngine(cl,op).run(CFG)
        if model['signal_date']!=pd.Timestamp(day): raise RuntimeError('Stale signal')
        target={s:float(w) for s,w in model['target'].items() if s in TRADE_SYMBOLS and w>1e-10}
        return {'signal_date':str(day),'pending':bool(model['pending']),'target':target}
    def quotes(self,symbols):
        from alpaca.data.requests import StockLatestQuoteRequest, StockLatestTradeRequest
        from alpaca.data.enums import DataFeed
        if not symbols: return {},{},{}
        feed=DataFeed(os.environ.get('V16_QUOTE_FEED','iex').lower())
        if feed not in (DataFeed.IEX,DataFeed.SIP):
            raise RuntimeError('V16_QUOTE_FEED must be iex or sip')
        names=sorted(symbols)
        req=StockLatestQuoteRequest(symbol_or_symbols=names,feed=feed)
        for attempt in range(3):
            quotes=self.data.get_stock_latest_quote(req)
            stamp=now()
            need=[s for s in names if price_reference(quotes.get(s),None,stamp) is None]
            trades=self.data.get_stock_latest_trade(StockLatestTradeRequest(symbol_or_symbols=need,feed=feed)) if need else {}
            stamp=now(); px={}; asks={}; bids={}; missing=[]; fallback=[]
            for s in names:
                ref=price_reference(quotes.get(s),trades.get(s),stamp)
                if ref is None: missing.append(s); continue
                px[s],asks[s],bids[s],source=ref
                if source=='trade': fallback.append(s)
            if not missing:
                if fallback: LOG.info('PAPER execution: fresh trade reference instead of wide/missing quote: %s',fallback)
                return px,asks,bids
            LOG.warning('Price preflight %s/3: no fresh reference for %s',attempt+1,missing)
            if attempt<2: time.sleep(5)
        raise QuoteUnavailable('No fresh price reference: '+', '.join(missing))
    def prepare(self,signal):
        target=signal['target']; a,qty=self.positions()
        symbols=set(target)|set(qty)
        for s in symbols:
            if not self.trading.get_asset(s).tradable: raise RuntimeError('Nontradable asset '+s)
        px,ask,bid=self.quotes(symbols)
        return a,qty,px,ask,bid
    def batch(self,orders,side,session,limits=None,extended=False):
        from alpaca.trading.requests import MarketOrderRequest,LimitOrderRequest
        from alpaca.trading.enums import OrderSide,TimeInForce
        pending=[]
        try:
            for s,q in sorted(orders.items()):
                if extended:
                    current=now()
                    if current.date()!=session or not walltime(16)<=current.time()<walltime(19,50):
                        raise RuntimeError('After-hours bootstrap window closed')
                elif not self.trading.get_clock().is_open: raise RuntimeError('Market closed')
                oid=f'V16-{session:%Y%m%d}-{s}-{side}'
                common=dict(symbol=s,qty=q,side=OrderSide.SELL if side=='SELL' else OrderSide.BUY,time_in_force=TimeInForce.DAY,client_order_id=oid)
                req=LimitOrderRequest(**common,limit_price=limits[s],extended_hours=extended)
                o=self.trading.submit_order(order_data=req); pending.append((o.id,oid)); LOG.info('ORDER %s qty=%s broker_id=%s',oid,q,o.id)
            deadline=time.monotonic()+90
            while pending:
                for ident,oid in pending[:]:
                    o=self.trading.get_order_by_id(ident); status=getattr(o.status,'value',str(o.status))
                    if status=='filled':
                        LOG.info('FILL %s qty=%s price=%s',oid,o.filled_qty,o.filled_avg_price); pending.remove((ident,oid))
                    elif status in ('canceled','expired','rejected','replaced','done_for_day','suspended','stopped'):
                        raise RuntimeError(f'{oid}: {status}, filled {o.filled_qty}')
                if pending:
                    if time.monotonic()>deadline: raise RuntimeError('Fill timeout; review orders')
                    time.sleep(2)
        except BaseException:
            for ident,oid in pending:
                try: self.trading.cancel_order_by_id(ident); LOG.warning('Requested cancel %s; confirm status',oid)
                except Exception: LOG.warning('Cancel not confirmed for %s',oid)
            raise
    def execute(self,signal,session,prepared,extended=False):
        target=signal['target']; a,qty,px,ask,bid=prepared; equity=float(a.equity)
        sells,buys=plan_changes(target,qty,px,equity)
        LOG.info('PLAN sells=%s buys=%s equity=%.2f',sells,buys,equity)
        floors={s:float((Decimal(str(bid[s]))*Decimal('.995')).quantize(Decimal('.01'),rounding=ROUND_FLOOR)) for s in sells}
        if sells:
            self.batch(sells,'SELL',session,floors,extended=extended)
            a,qty=self.positions(); px,ask,bid=self.quotes(set(target)|set(qty))
            _,buys=plan_changes(target,qty,px,float(a.equity))
        # Limit-price protection remains in force even when an IEX trade is used.
        limits={s:float((Decimal(str(ask[s]))*Decimal('1.005')).quantize(Decimal('.01'),rounding=ROUND_CEILING)) for s in buys}
        buys=allocate_buys(buys,limits,float(a.cash))
        self.batch(buys,'BUY',session,limits,extended=extended)
        a,qty=self.positions(); LOG.info('COMPLETE equity=%s cash=%s positions=%s',a.equity,a.cash,qty)
        return {'equity':float(a.equity),'cash':float(a.cash),'positions':qty}

def main():
    parser=argparse.ArgumentParser(); mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preview',action='store_true'); mode.add_argument('--run',action='store_true')
    parser.add_argument('--account-id'); parser.add_argument('--bootstrap-now',action='store_true',help='First run only: enter during current regular session (late-start demo)')
    parser.add_argument('--bootstrap-extended',action='store_true',help='First run only: initialize during the regular or same-day after-hours window; then resume regular schedule')
    args=parser.parse_args()
    if (args.bootstrap_now or args.bootstrap_extended) and not args.run: parser.error('Bootstrap requires --run')
    if args.bootstrap_now and args.bootstrap_extended: parser.error('Choose one bootstrap flag')
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',handlers=[logging.StreamHandler(),logging.FileHandler(ROOT/'v16_activity.log',encoding='utf-8')])
    bot=Bot(*creds()); acct,qty=bot.positions(); aid=str(acct.id)
    LOG.info('PAPER account ID=%s equity=%s cash=%s',aid,acct.equity,acct.cash)
    if args.run and args.account_id!=aid: raise RuntimeError('Supply matching --account-id from preview; use dedicated paper account')
    state_path=ROOT/f'v16_state_{aid}.json'; lock_path=ROOT/f'v16_{aid}.lock'
    if args.preview:
        today=now().date(); sessions=bot.calendar(today-timedelta(days=14),today)
        complete=[x for x in sessions if now()>=local_dt(x.date,x.close)+timedelta(minutes=20)]
        if not complete: raise RuntimeError('No completed session')
        s=bot.signal(complete[-1].date); LOG.info('PREVIEW %s',json.dumps(s)); print('No orders submitted.'); return
    try: fd=os.open(lock_path,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError: raise RuntimeError('Existing lock: another bot or interrupted run. Inspect before removing lock.')
    os.close(fd)
    try:
        state=json.loads(state_path.read_text()) if state_path.exists() else {}
        if state.get('status') in ('executing','halted'): raise RuntimeError('Previous run interrupted or halted; reconcile manually before restarting')
        if not state and qty: raise RuntimeError('First run requires a flat dedicated paper account')
        if (args.bootstrap_now or args.bootstrap_extended) and state: raise RuntimeError('Bootstrap is for first run only')
        LOG.info('RUNNING paper-only; polling market clock; Ctrl+C stops future automation')
        last_wait=None; cached_signal=None; cached_day=None; launch_day=now().date()
        while True:
            t=now(); today=t.date()
            if today!=launch_day: args.bootstrap_now=False; args.bootstrap_extended=False
            cal=bot.calendar(today-timedelta(days=14),today+timedelta(days=7)); sessions={x.date:x for x in cal}
            session=sessions.get(today); prior=[x.date for x in cal if x.date<today]
            if not prior: raise RuntimeError('Calendar incomplete')
            prev=max(prior)
            if session:
                op=local_dt(today,session.open); close=local_dt(today,session.close)
                eligible=op+timedelta(minutes=2)<=t<op+timedelta(minutes=30)
                bootstrap=(args.bootstrap_now or args.bootstrap_extended) and not state
                if bootstrap: eligible=op+timedelta(minutes=2)<=t<close-timedelta(minutes=10)
                extended=bool(args.bootstrap_extended and not state and extended_bootstrap_window(t,session))
                if state.get('session')!=str(today) and (extended or (eligible and bot.trading.get_clock().is_open)):
                    if state and state.get('session')!=str(prev): raise RuntimeError('Missed previous session; stop and reconcile rather than silently trade stale targets')
                    if cached_day!=today:
                        cached_signal=bot.signal(prev); cached_day=today
                    sig=cached_signal; first=not state
                    LOG.info('SIGNAL %s bootstrap=%s extended_hours=%s',json.dumps(sig),first,extended)
                    save(ROOT/f'signal_{today}.json',sig)
                    if first or sig['pending']:
                        try:
                            prepared=bot.prepare(sig)
                        except QuoteUnavailable as exc:
                            LOG.warning('WAITING: %s; no orders submitted, retrying within execution window',exc)
                            time.sleep(30); continue
                        # Never begin execution after the regular-session window expires.
                        if (extended and not extended_bootstrap_window(now(),session)) or (not extended and now()>= (close-timedelta(minutes=10) if bootstrap else op+timedelta(minutes=30))):
                            LOG.warning('Execution window ended during preflight; no orders submitted')
                            time.sleep(30); continue
                        state={'session':str(today),'signal':sig,'status':'executing','bootstrap':first,'extended_hours':extended}; save(state_path,state)
                        try:
                            state['result']=bot.execute(sig,today,prepared,extended=extended); state['status']='complete'; save(state_path,state)
                        except BaseException:
                            state['status']='halted'; save(state_path,state); raise
                    else:
                        a,qty=bot.positions(); state={'session':str(today),'signal':sig,'status':'no_trade','equity':float(a.equity),'cash':float(a.cash),'positions':qty}; save(state_path,state); LOG.info('NO TRADE: no scheduled rebalance or trend exit')
                    args.bootstrap_now=False; args.bootstrap_extended=False
                elif state and state.get('session')!=str(today) and t>=op+timedelta(minutes=30):
                    raise RuntimeError('Missed execution window; reconcile before restart')
            msg=(str(today),state.get('session'),bool(session and bot.trading.get_clock().is_open))
            if msg!=last_wait: LOG.info('WAITING | session=%s last_processed=%s market_open=%s',*msg); last_wait=msg
            time.sleep(30)
    finally: lock_path.unlink(missing_ok=True)

if __name__=='__main__':
    try: main()
    except KeyboardInterrupt: print('\nStopped. Inspect Alpaca orders if interrupted during execution.')
    except Exception as exc:
        LOG.error('STOPPED: %s',exc); raise SystemExit(1)
