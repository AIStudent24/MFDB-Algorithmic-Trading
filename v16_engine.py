"""Momentum-filtered dip buying: deterministic research engine, no API calls."""
import numpy as np
import pandas as pd
from dataclasses import dataclass, replace

SECTORS = {
'Technology':'AAPL MSFT NVDA AMD AVGO INTC CSCO ORCL IBM QCOM TXN AMAT ADI MU LRCX KLAC CRM ADBE ACN',
'Communication':'GOOGL META NFLX DIS CMCSA VZ T',
'Consumer discretionary':'AMZN HD LOW MCD SBUX NKE TJX BKNG',
'Consumer staples':'WMT COST PG KO PEP CL MDLZ',
'Financials':'JPM BAC WFC GS MS C AXP V MA BLK SCHW',
'Health care':'UNH JNJ MRK ABBV PFE ABT TMO DHR AMGN',
'Industrials':'CAT DE UNP UPS HON RTX LMT GE',
'Energy':'XOM CVX COP SLB',
'Utilities':'NEE DUK SO', 'Materials':'LIN SHW FCX', 'Real estate':'PLD AMT O'}
SECTOR = {s:k for k,v in SECTORS.items() for s in v.split()}
UNIVERSE = sorted(SECTOR)

@dataclass(frozen=True)
class Config:
    version: int = 5
    top: int = 20
    z: float = -1.5
    rsi: float = 45
    stop: float = .07
    max_days: int = 20
    vol_target: float = .15
    max_stock: float = .10
    max_sector: float = .30
    cost_bps: float = 5
    capital: float = 100000
    rf: float = .03
    rebalance_band: float = .01

class Engine:
    def __init__(self, close, opn):
        close = close.sort_index(); opn = opn.reindex(close.index)
        self.c = close.drop(columns='SPY'); self.o = opn.reindex(columns=self.c.columns)
        self.spy = close['SPY']; self.spo = opn['SPY']; self.idx = self.c.index
        self.symbols = list(self.c.columns); self.n = len(self.symbols)
        self.ret = self.c.pct_change(fill_method=None)
        self.ma20 = self.c.rolling(20).mean(); self.ma200 = self.c.rolling(200).mean()
        self.z = (self.c-self.ma20)/self.c.rolling(20).std(ddof=0).replace(0,np.nan)
        d = self.c.diff(); up = d.clip(lower=0).ewm(alpha=1/14,adjust=False,min_periods=14).mean(); dn = (-d.clip(upper=0)).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
        self.rsi = (100-100/(1+up/dn)).mask((dn==0)&(up>0),100).mask((dn==0)&(up==0),50)
        self.r5 = self.c.pct_change(5,fill_method=None)
        self.vol = self.ret.rolling(63).std()*np.sqrt(252)
        self.market = self.spy > self.spy.rolling(200).mean()
        factors = [self.c.shift(21)/self.c.shift(252)-1,self.c/self.c.shift(126)-1,self.c/self.c.shift(63)-1]
        valid = factors[0].notna() & factors[1].notna() & factors[2].notna() & self.ma200.notna()
        self.score = sum(w*f.where(valid).rank(axis=1,pct=True) for w,f in zip([.3,.4,.3],factors))
        self.week = self.idx.to_period('W-FRI')
        self.weekly = np.r_[True,self.week[1:] != self.week[:-1]]
        self.arr = {k:getattr(self,k).to_numpy(float) for k in ['c','o','ma20','ma200','z','rsi','r5','vol','score','ret']}
        self.regime = self.market.to_numpy(bool)
        self.sectors = np.array([SECTOR.get(s,'Other') for s in self.symbols])

    def ranked(self,i,cfg):
        a=self.arr; score=a['score'][i].copy()
        score[~(a['c'][i]>a['ma200'][i])]=np.nan
        ids=np.flatnonzero(np.isfinite(score))
        return ids[np.argsort(-score[ids],kind='stable')[:cfg.top]]

    def weights(self,i,active,cfg):
        w=np.zeros(self.n); ids=np.array(sorted(active),dtype=int)
        if not len(ids): return w
        if cfg.version >= 4:
            vols=self.arr['vol'][i,ids]; vols=np.where(np.isfinite(vols),np.maximum(vols,.10),.35)
            raw=1/vols; raw=raw/raw.sum()
        else: raw=np.ones(len(ids))/len(ids)
        w[ids]=np.minimum(raw,cfg.max_stock)
        for sector in np.unique(self.sectors[ids]):
            mask=self.sectors==sector; total=w[mask].sum()
            if total>cfg.max_sector: w[mask]*=cfg.max_sector/total
        if cfg.version>=5:
            hist=self.arr['ret'][max(0,i-62):i+1,ids]
            hist=hist[np.isfinite(hist).all(axis=1)]
            if len(hist)<40: return np.zeros(self.n)
            cov=np.atleast_2d(np.cov(hist,rowvar=False,ddof=1))*252
            cov=.8*cov+.2*np.diag(np.diag(cov))
            risk=float(np.sqrt(max(0,w[ids]@cov@w[ids])))
            if risk>0: w*=min(1,cfg.vol_target/risk)
        return w

    def run(self,cfg=Config(),start='2017-01-01',end=None):
        a=self.arr; dates=self.idx; n=self.n; cash=cfg.capital; shares=np.zeros(n)
        entries={}; candidates=[]; pending=None; logs=[]; daily=[]; fee=cfg.cost_bps/10000
        prev_equity=cfg.capital; last_target=np.zeros(n); last_close=None
        first=np.searchsorted(dates,pd.Timestamp(start)); last=len(dates) if end is None else np.searchsorted(dates,pd.Timestamp(end),side='right')
        if first>=last: raise ValueError('Empty backtest period')
        # Start flat; generate first signal at the first session close.
        for i in range(first,last):
            date=dates[i]; o=a['o'][i]; c=a['c'][i]
            if np.any((shares>1e-12)&(~np.isfinite(o)|~np.isfinite(c))):
                raise ValueError(f'Missing price for held stock on {date.date()}')
            day_turn=0.; day_cost=0.
            if pending is not None:
                w=pending; op=np.where(np.isfinite(o)&(o>0),o,0.)
                equity=cash+shares@op; current=shares*op
                desired=w*equity; desired[op<=0]=0
                change=desired-current
                # Avoid small rebalances, but never suppress an entry or full exit.
                small=(np.abs(change)<cfg.rebalance_band*equity)&(current>0)&(desired>0)
                change[small]=0
                # Sell first, then fund buys only with available cash (no margin).
                sells=np.maximum(-change,0)
                for j in np.flatnonzero(sells>1e-8):
                    val=min(sells[j],current[j]); q=val/op[j]; shares[j]-=q; cash+=val*(1-fee)
                    day_turn+=val; day_cost+=val*fee
                    logs.append((date,self.symbols[j],'SELL',q,op[j],val,val*fee))
                    if shares[j]<1e-10: shares[j]=0; entries.pop(j,None)
                buys=np.maximum(change,0); scale=min(1,cash/(buys.sum()*(1+fee))) if buys.sum()>0 else 0
                for j in np.flatnonzero(buys*scale>1e-8):
                    val=buys[j]*scale; q=val/op[j]
                    if shares[j]<1e-12: entries[j]=(i,op[j])
                    shares[j]+=q; cash-=val*(1+fee); day_turn+=val; day_cost+=val*fee
                    logs.append((date,self.symbols[j],'BUY',q,op[j],val,val*fee))
                cash=max(0.,cash)
            if np.any((shares>1e-12)&~np.isfinite(c)): raise ValueError(f'Missing close after fill on {date.date()}')
            close_px=np.where(np.isfinite(c),c,0.); equity=cash+shares@close_px
            daily.append((date,equity,equity/prev_equity-1,day_turn/max(prev_equity,1e-12),day_cost,1-cash/equity,int(np.count_nonzero(shares))))
            prev_equity=equity
            if self.weekly[i] or i==first: candidates=self.ranked(i,cfg)
            held=set(np.flatnonzero(shares>1e-12)); active=set(held)
            if cfg.version==1:
                if self.weekly[i] or i==first: active=set(candidates); pending=self.weights(i,active,cfg)
                else: pending=None
            else:
                if cfg.version>=3 and not self.regime[i]: active=set()
                else:
                    for j in held:
                        ent,price=entries[j]
                        if (c[j]>=a['ma20'][i,j] or not c[j]>a['ma200'][i,j] or c[j]<=price*(1-cfg.stop) or i-ent+1>=cfg.max_days): active.discard(j)
                    for j in candidates:
                        if j in held: continue
                        if (c[j]>a['ma200'][i,j] and a['r5'][i,j]<0 and a['z'][i,j]<=cfg.z and a['rsi'][i,j]<cfg.rsi): active.add(j)
                # Daily risk targeting for V4/V5; V2/V3 only trade when holdings change.
                pending=self.weights(i,active,cfg) if active!=held or cfg.version>=4 else None
            # Target for paper reconciliation: preserve drift if no order is scheduled.
            last_target=pending.copy() if pending is not None else shares*close_px/equity
            last_close=date
        hist=pd.DataFrame(daily,columns=['date','equity','return','turnover','cost','exposure','positions']).set_index('date')
        trades=pd.DataFrame(logs,columns=['date','symbol','side','quantity','price','notional','cost'])
        target=pd.Series(last_target,index=self.symbols,name='target_weight')
        return {'history':hist,'trades':trades,'target':target,'signal_date':last_close,'pending':pending is not None,'cfg':cfg}

    def benchmark(self,start,end=None,capital=100000,cost_bps=5):
        c=self.spy.loc[start:end]; o=self.spo.reindex(c.index); fee=cost_bps/10000
        # Same first-close decision and second-session open fill as strategy.
        equity=pd.Series(capital,index=c.index,dtype=float)
        if len(c)>1: equity.iloc[1:]=capital/(1+fee)/o.iloc[1]*c.iloc[1:]
        r=equity.pct_change().fillna(0)
        h=pd.DataFrame({'equity':equity,'return':r,'turnover':0.,'cost':0.,'exposure':0.,'positions':0})
        if len(h)>1: h.iloc[1:,h.columns.get_loc('exposure')]=1; h.iloc[1:,h.columns.get_loc('positions')]=1; h.iloc[1,h.columns.get_loc('cost')]=capital*fee/(1+fee); h.iloc[1,h.columns.get_loc('turnover')]=1/(1+fee)
        return {'history':h,'trades':pd.DataFrame(index=range(int(len(h)>1))),'cfg':Config(capital=capital,cost_bps=cost_bps)}

def metrics(result,rf=.03):
    h=result['history']; r=h['return']; n=len(r); wealth=(1+r).cumprod(); total=wealth.iloc[-1]-1; cagr=wealth.iloc[-1]**(252/n)-1
    vol=r.std(ddof=1)*np.sqrt(252); daily_rf=(1+rf)**(1/252)-1; excess=r-daily_rf
    sharpe=excess.mean()*252/vol if vol>1e-12 else np.nan
    peak=wealth.cummax().clip(lower=1); dd=wealth/peak-1; downside=np.sqrt(np.mean(np.minimum(excess,0)**2))*np.sqrt(252)
    return {'CAGR':cagr,'Total return':total,'Sharpe':sharpe,'Volatility':vol,'Max drawdown':dd.min(),'Sortino':excess.mean()*252/downside if downside>0 else np.nan,'Avg exposure':h.exposure.mean(),'Annual turnover':h.turnover.sum()*252/n,'Trade orders':len(result['trades']),'Costs ($)':h.cost.sum()}


@dataclass(frozen=True)
class NextConfig(Config):
    core_budget: float = .70
    dip_budget: float = .20
    z: float = -1.0
    rsi: float = 50
    rebalance_band: float = .02

class NextEngine(Engine):
    def __init__(self,close,opn):
        super().__init__(close,opn)
        # Rank risk-adjusted returns using only trailing volatility.
        v=self.vol.clip(lower=.10)
        factors=[self.c.shift(21)/self.c.shift(252)-1,self.c/self.c.shift(126)-1,self.c/self.c.shift(63)-1]
        valid=self.score.notna() & v.notna()
        self.risk_score=sum(w*(f/v).where(valid).rank(axis=1,pct=True) for w,f in zip([.3,.4,.3],factors))
        self.risk_arr=self.risk_score.to_numpy(float)
        self.spy50=self.spy.rolling(50).mean().to_numpy()
        self.spy200=self.spy.rolling(200).mean().to_numpy()
        self.spyarr=self.spy.to_numpy()
    def next_rank(self,i,cfg):
        score=(self.risk_arr if cfg.version>=7 else self.arr['score'])[i].copy()
        score[~(self.arr['c'][i]>self.arr['ma200'][i])]=np.nan
        ids=np.flatnonzero(np.isfinite(score))
        return ids[np.argsort(-score[ids],kind='stable')[:cfg.top]]
    def exposure_scale(self,i,cfg):
        if cfg.version<8: return 1.
        p=self.spyarr[i]; short=self.spy50[i]; long=self.spy200[i]
        if not np.isfinite(long): return 0.
        if p>long and p>short: return 1.
        if p>long or p>short: return .70
        return .40
    @staticmethod
    def simplex(v):
        u=np.sort(v)[::-1]; css=np.cumsum(u)-1
        k=np.flatnonzero(u-css/np.arange(1,len(u)+1)>0)[-1]
        return np.maximum(v-css[k]/(k+1),0)
    def next_weights(self,i,core,tactical,cfg,regime):
        w=np.zeros(self.n); ids=np.array(core,dtype=int)
        if not len(ids): return w
        # V6–V8 equal-weight core. V9/V10 blend equal weight with a long-only
        # minimum-variance allocation (shrinkage covariance, projected gradient).
        raw=np.ones(len(ids))/len(ids)
        if cfg.version>=9:
            h=self.arr['ret'][max(0,i-62):i+1,ids]
            h=h[np.isfinite(h).all(axis=1)]
            if len(h)>=40:
                cov=np.atleast_2d(np.cov(h,rowvar=False))*252
                cov=.7*cov+.3*np.diag(np.diag(cov))+np.eye(len(ids))*1e-8
                step=1/max(np.linalg.eigvalsh(cov)[-1],1e-8)
                mv=raw.copy()
                for _ in range(60): mv=self.simplex(mv-step*(cov@mv))
                raw=.5*raw+.5*mv
        w[ids]=cfg.core_budget*raw
        dips=np.array([j for j in sorted(tactical) if j in core],dtype=int)
        if len(dips):
            # Avoid concentrating the tactical sleeve into a single name.
            w[dips]+=min(cfg.dip_budget/len(dips),.04)
        w=np.minimum(w,cfg.max_stock)
        for sector in np.unique(self.sectors[ids]):
            mask=self.sectors==sector; total=w[mask].sum()
            if total>cfg.max_sector: w[mask]*=cfg.max_sector/total
        w*=regime
        if cfg.version>=9:
            ids=np.flatnonzero(w>0)
            h=self.arr['ret'][max(0,i-62):i+1,ids]
            h=h[np.isfinite(h).all(axis=1)]
            if len(ids) and len(h)>=40:
                cov=np.atleast_2d(np.cov(h,rowvar=False))*252
                cov=.7*cov+.3*np.diag(np.diag(cov))
                risk=np.sqrt(max(0,w[ids]@cov@w[ids]))
                if risk>0: w*=min(1,cfg.vol_target/risk)
        return w

    def run(self,cfg=Config(),start='2017-01-01',end=None):
        if cfg.version<=5: return super().run(cfg,start,end)
        a=self.arr; dates=self.idx; n=self.n; cash=cfg.capital; shares=np.zeros(n)
        entries={}; candidates=[]; tactical={}; last_rank=-999; last_signature=None; pending=None; logs=[]; daily=[]; fee=cfg.cost_bps/10000
        prev_equity=cfg.capital; last_target=np.zeros(n); last_close=None
        first=np.searchsorted(dates,pd.Timestamp(start)); last=len(dates) if end is None else np.searchsorted(dates,pd.Timestamp(end),side='right')
        if first>=last: raise ValueError('Empty backtest period')
        # Start flat; generate first signal at the first session close.
        for i in range(first,last):
            date=dates[i]; o=a['o'][i]; c=a['c'][i]
            if np.any((shares>1e-12)&(~np.isfinite(o)|~np.isfinite(c))):
                raise ValueError(f'Missing price for held stock on {date.date()}')
            day_turn=0.; day_cost=0.
            if pending is not None:
                w=pending; op=np.where(np.isfinite(o)&(o>0),o,0.)
                equity=cash+shares@op; current=shares*op
                desired=w*equity; desired[op<=0]=0
                change=desired-current
                # Avoid small rebalances, but never suppress an entry or full exit.
                small=(np.abs(change)<cfg.rebalance_band*equity)&(current>0)&(desired>0)
                change[small]=0
                # Sell first, then fund buys only with available cash (no margin).
                sells=np.maximum(-change,0)
                for j in np.flatnonzero(sells>1e-8):
                    val=min(sells[j],current[j]); q=val/op[j]; shares[j]-=q; cash+=val*(1-fee)
                    day_turn+=val; day_cost+=val*fee
                    logs.append((date,self.symbols[j],'SELL',q,op[j],val,val*fee))
                    if shares[j]<1e-10: shares[j]=0; entries.pop(j,None)
                buys=np.maximum(change,0); scale=min(1,cash/(buys.sum()*(1+fee))) if buys.sum()>0 else 0
                for j in np.flatnonzero(buys*scale>1e-8):
                    val=buys[j]*scale; q=val/op[j]
                    if shares[j]<1e-12: entries[j]=(i,op[j])
                    shares[j]+=q; cash-=val*(1+fee); day_turn+=val; day_cost+=val*fee
                    logs.append((date,self.symbols[j],'BUY',q,op[j],val,val*fee))
                cash=max(0.,cash)
            if np.any((shares>1e-12)&~np.isfinite(c)): raise ValueError(f'Missing close after fill on {date.date()}')
            close_px=np.where(np.isfinite(c),c,0.); equity=cash+shares@close_px
            daily.append((date,equity,equity/prev_equity-1,day_turn/max(prev_equity,1e-12),day_cost,1-cash/equity,int(np.count_nonzero(shares))))
            prev_equity=equity
            # Signals calculated after the close. All fills occur next session.
            scheduled = i==first or (self.weekly[i] and (cfg.version!=10 or (i-last_rank)>=8))
            held=set(np.flatnonzero(shares>1e-12))
            if scheduled:
                candidates=list(self.next_rank(i,cfg)); last_rank=i
            previous_tactical=set(tactical)
            for j in list(tactical):
                if j not in candidates or c[j]>=a['ma20'][i,j] or not c[j]>a['ma200'][i,j] or i-tactical[j]>=10:
                    tactical.pop(j)
            for j in candidates:
                if j not in previous_tactical and j not in tactical and c[j]>a['ma200'][i,j] and a['r5'][i,j]<0 and a['z'][i,j]<=cfg.z and a['rsi'][i,j]<cfg.rsi:
                    tactical[j]=i
            # A broken trend exits immediately at the next open, not at today's close.
            core=tuple(j for j in candidates if c[j]>a['ma200'][i,j])
            regime=self.exposure_scale(i,cfg)
            signature=(core,tuple(sorted(tactical)),regime)
            changed=signature!=last_signature
            pending=self.next_weights(i,core,tactical,cfg,regime) if scheduled or changed else None
            last_signature=signature
            # Target for paper reconciliation: preserve drift if no order is scheduled.
            last_target=pending.copy() if pending is not None else shares*close_px/equity
            last_close=date
        hist=pd.DataFrame(daily,columns=['date','equity','return','turnover','cost','exposure','positions']).set_index('date')
        trades=pd.DataFrame(logs,columns=['date','symbol','side','quantity','price','notional','cost'])
        target=pd.Series(last_target,index=self.symbols,name='target_weight')
        return {'history':hist,'trades':trades,'target':target,'signal_date':last_close,'pending':pending is not None,'cfg':cfg}



@dataclass(frozen=True)
class FinalConfig(Config):
    cadence: str = 'biweekly'
    buffer: int = 10
    dip_alpha: float = .75
    equity_budget: float = .98
    rebalance_band: float = .02

class FinalEngine(Engine):
    """V11–V16. BIL is a defensive ETF, never a momentum candidate."""
    def __init__(self,close,opn):
        super().__init__(close,opn)
        self.bil=self.symbols.index('BIL')
        # Remove BIL from cross-sectional ranking, not just from final candidates.
        self.stock_ids=np.array([i for i,s in enumerate(self.symbols) if s!='BIL'])
        eq=self.c.drop(columns='BIL')
        factors=[eq.shift(21)/eq.shift(252)-1,eq/eq.shift(126)-1,eq/eq.shift(63)-1]
        ok=factors[0].notna() & factors[1].notna() & factors[2].notna() & self.ma200[eq.columns].notna()
        score=sum(w*f.where(ok).rank(axis=1,pct=True) for w,f in zip([.3,.4,.3],factors))
        self.score=score.reindex(columns=self.symbols)
        self.arr['score']=self.score.to_numpy(float)
        self.spy50=self.spy.rolling(50).mean().to_numpy()
        self.spy200=self.spy.rolling(200).mean().to_numpy()
        self.spyarr=self.spy.to_numpy()
    def final_rank(self,i):
        score=self.arr['score'][i].copy()
        score[~(self.arr['c'][i]>self.arr['ma200'][i])]=np.nan
        score[self.bil]=np.nan
        ids=np.flatnonzero(np.isfinite(score))
        return list(ids[np.argsort(-score[ids],kind='stable')])
    def final_regime(self,i,cfg):
        if cfg.version!=15: return 1.
        if not np.isfinite(self.spy200[i]): return 0.
        p=self.spyarr[i]
        return 1. if p>self.spy50[i] and p>self.spy200[i] else .75 if p>self.spy200[i] else .40
    def final_weights(self,i,candidates,cfg,regime):
        w=np.zeros(self.n); ids=np.array(candidates,dtype=int)
        budget=cfg.equity_budget*regime
        if len(ids):
            raw=np.ones(len(ids))
            if cfg.version>=14:
                # Continuous dip tilt: z below zero, scaled to [0,1]; only negative 5d returns qualify.
                z=self.arr['z'][i,ids]; r5=self.arr['r5'][i,ids]
                dip=np.where(np.isfinite(z)&(r5<0),np.clip(-z/2,0,1),0.)
                raw=np.maximum(self.arr['score'][i,ids],.01)*(1+cfg.dip_alpha*dip)
            # Redistribute unused weights across eligible names subject to caps.
            # This is a deterministic proportional water-fill, not a return optimizer.
            remaining=budget; active=np.ones(len(ids),dtype=bool)
            for _ in range(len(ids)+2):
                if remaining<1e-10 or not active.any(): break
                add=np.zeros(len(ids)); add[active]=remaining*raw[active]/raw[active].sum()
                add=np.minimum(add,np.maximum(cfg.max_stock-w[ids],0))
                for sec in np.unique(self.sectors[ids]):
                    m=self.sectors[ids]==sec; room=max(0.,cfg.max_sector-w[ids[m]].sum())
                    if add[m].sum()>room: add[m]*=room/add[m].sum()
                w[ids]+=add; remaining=max(0.,budget-w.sum())
                if add.sum()<1e-12: break
                active=w[ids]<cfg.max_stock-1e-10
                for sec in np.unique(self.sectors[ids]):
                    m=self.sectors[ids]==sec
                    if w[ids[m]].sum()>=cfg.max_sector-1e-10: active[m]=False
        if cfg.version==15:
            # Treasury ETF receives unallocated budget; 2% cash buffer remains.
            w[self.bil]=max(0.,cfg.equity_budget-w.sum())
        return w

    def run(self,cfg=Config(),start='2017-01-01',end=None):
        a=self.arr; dates=self.idx; n=self.n; cash=cfg.capital; shares=np.zeros(n)
        entries={}; candidates=[]; last_rank=0; last_regime=None; pending=None; logs=[]; daily=[]; fee=cfg.cost_bps/10000
        prev_equity=cfg.capital; last_target=np.zeros(n); last_close=None
        first=np.searchsorted(dates,pd.Timestamp(start)); last=len(dates) if end is None else np.searchsorted(dates,pd.Timestamp(end),side='right')
        if first>=last: raise ValueError('Empty backtest period')
        # Start flat; generate first signal at the first session close.
        for i in range(first,last):
            date=dates[i]; o=a['o'][i]; c=a['c'][i]
            if np.any((shares>1e-12)&(~np.isfinite(o)|~np.isfinite(c))):
                raise ValueError(f'Missing price for held stock on {date.date()}')
            day_turn=0.; day_cost=0.
            if pending is not None:
                w=pending; op=np.where(np.isfinite(o)&(o>0),o,0.)
                equity=cash+shares@op; current=shares*op
                desired=w*equity; desired[op<=0]=0
                change=desired-current
                # Avoid small rebalances, but never suppress an entry or full exit.
                small=(np.abs(change)<cfg.rebalance_band*equity)&(current>0)&(desired>0)
                change[small]=0
                # Sell first, then fund buys only with available cash (no margin).
                sells=np.maximum(-change,0)
                for j in np.flatnonzero(sells>1e-8):
                    val=min(sells[j],current[j]); q=val/op[j]; shares[j]-=q; cash+=val*(1-fee)
                    day_turn+=val; day_cost+=val*fee
                    logs.append((date,self.symbols[j],'SELL',q,op[j],val,val*fee))
                    if shares[j]<1e-10: shares[j]=0; entries.pop(j,None)
                buys=np.maximum(change,0); scale=min(1,cash/(buys.sum()*(1+fee))) if buys.sum()>0 else 0
                for j in np.flatnonzero(buys*scale>1e-8):
                    val=buys[j]*scale; q=val/op[j]
                    if shares[j]<1e-12: entries[j]=(i,op[j])
                    shares[j]+=q; cash-=val*(1+fee); day_turn+=val; day_cost+=val*fee
                    logs.append((date,self.symbols[j],'BUY',q,op[j],val,val*fee))
                cash=max(0.,cash)
            if np.any((shares>1e-12)&~np.isfinite(c)): raise ValueError(f'Missing close after fill on {date.date()}')
            close_px=np.where(np.isfinite(c),c,0.); equity=cash+shares@close_px
            daily.append((date,equity,equity/prev_equity-1,day_turn/max(prev_equity,1e-12),day_cost,1-cash/equity,int(np.count_nonzero(shares))))
            prev_equity=equity
            # Rank and signal at close; fill only at next session open.
            week=self.weekly[i]
            month=i==first or dates[i].month!=dates[i-1].month
            scheduled=(i==first or (week if cfg.cadence=='weekly' else month if cfg.cadence=='monthly' else (week and (dates[i]-dates[last_rank]).days>=13)))
            if scheduled:
                ranked=self.final_rank(i)
                if cfg.version>=13:
                    # Keep existing leaders until they leave the wider retention band.
                    allowed=set(ranked[:cfg.top+cfg.buffer])
                    candidates=[j for j in candidates if j in allowed][:cfg.top]
                    candidates += [j for j in ranked if j not in candidates][:cfg.top-len(candidates)]
                else:
                    candidates=list(ranked[:cfg.top])
                last_rank=i
            # Trend exits monitored every day; never re-enter until next ranking date.
            before=tuple(candidates)
            if cfg.version>=13:
                candidates=[j for j in candidates if c[j]>a['ma200'][i,j]]
            regime=self.final_regime(i,cfg)
            if scheduled or tuple(candidates)!=before or (cfg.version==15 and regime!=last_regime):
                pending=self.final_weights(i,candidates,cfg,regime)
            else:
                pending=None
            last_regime=regime
            # Target for paper reconciliation: preserve drift if no order is scheduled.
            last_target=pending.copy() if pending is not None else shares*close_px/equity
            last_close=date
        hist=pd.DataFrame(daily,columns=['date','equity','return','turnover','cost','exposure','positions']).set_index('date')
        trades=pd.DataFrame(logs,columns=['date','symbol','side','quantity','price','notional','cost'])
        target=pd.Series(last_target,index=self.symbols,name='target_weight')
        return {'history':hist,'trades':trades,'target':target,'signal_date':last_close,'pending':pending is not None,'cfg':cfg}

