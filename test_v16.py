import numpy as np
import pandas as pd
from v16_bot import CFG, plan_changes, allocate_buys, SYMBOLS, local_dt
from v16_engine import FinalEngine
from datetime import date,time
rng=np.random.default_rng(23)
idx=pd.bdate_range('2015-12-01',periods=620)
p=pd.DataFrame(100*np.exp(np.cumsum(rng.normal(.0005,.012,(len(idx),len(SYMBOLS))),axis=0)),index=idx,columns=SYMBOLS)
a=FinalEngine(p,p).run(CFG)
assert len(a['history'])>300 and a['target'].sum()<=1.000001 and (a['target']>=0).all()
assert a['target'].loc['BIL']==0 and a['trades'].cost.ge(0).all()
assert plan_changes({'A':.1,'B':.1},{'A':100,'C':50},{'A':100,'B':100,'C':100},100000)==({'C':50},{'B':100})
assert plan_changes({'A':.1},{'A':95},{'A':100},100000)==({}, {})
assert allocate_buys({'A':100,'B':100},{'A':100,'B':100},10000)=={'A':49,'B':49}
assert allocate_buys({'A':100},{'A':100},0)=={}
assert local_dt(date(2026,12,8),time(9,30)).hour==9
print('PASS: synthetic V16 replay, allocation bounds, trade planner, rebalance band, full exits, cash allocation and local calendar time')
