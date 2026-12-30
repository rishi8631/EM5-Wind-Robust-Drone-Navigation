import zipfile,pandas as pd,numpy as np,json
from pathlib import Path
root=Path(__file__).resolve().parent/'results'/'Robust'
read=lambda f: pd.read_csv(root/(f+'.csv'))
f=read('flights');s=read('summary');p=read('paired')

assert len(f)==20 and len(s)==4 and len(p)==10
data={}
for path in ['circle','eight']:
 for seed in [101,202,303,404,505]:
  rng=np.random.default_rng(seed)
  t=np.arange(5280)/240
  force=np.zeros((5280,3))
  for center in [4,9,14]:
   st=center+rng.uniform(-1,1);length=rng.uniform(1.5,2.5);ang=rng.uniform(0,2*np.pi);amp=rng.uniform(.008,.016)
   force[:,:2]+=amp*np.sin(np.clip((t-st)/length,0,1)*np.pi)[:,None]**2*np.array([np.cos(ang),np.sin(ang)])
  t+=1/240
  a=np.pi*np.minimum(t,20)/5-2*np.sin(np.pi*np.minimum(t,20)/10)
  c=path=='circle'
  target=np.c_[.32*np.sin(a),.32*(1-np.cos(a)) if c else .18*np.sin(2*a),1+.12*np.sin(a if c else 2*a)]
  result=[];arr=[target,force[:,:2]]
  for n in ['PPO','SAC']:
   d=read(f'{seed}_{path}_{n}')
   assert np.allclose(d.time,t) and np.allclose(target,d[['tx','ty','tz']]) and np.allclose(force,d[['fx_N','fy_N','fz_N']])
   assert np.allclose(d.base_kg,.027) and np.allclose(d.actual_kg,.0297)
   xyz=d[['x','y','z']].values;arr.append(xyz)
   e=xyz-target;err=np.linalg.norm(e,axis=1)*100;m=err[:4800]
   assert np.isfinite(d.values).all() and not d.failed.any() and err.max()<50 and err[-240:].max()<10
   val=[0,1,np.sqrt(np.mean(m*m)),np.percentile(m,95),max(m),100*np.mean(m<=10),100*e[-240:,2].mean(),err[-1],100*np.mean(np.isclose(abs(d.trim),.08,rtol=0,atol=1e-8))]
   assert np.allclose(f[(f.seed==seed)&(f.path==path)&(f.model==n)].iloc[0,3:].astype(float),val)
   result.append(val[2])
  assert np.allclose(p[(p.seed==seed)&(p.path==path)].iloc[0,2:].astype(float),[*result,result[0]-result[1]])
  rows=np.column_stack(arr)[7::8]
  data[path+str(seed)]=[result,np.vstack([[0,0,1,0,0,0,0,1,0,0,1],rows]).round(6).tolist()]
for r in s.itertuples():
 g=f[(f.path==r.path)&(f.model==r.model)]
 assert np.allclose(r[3:],[0,5,5,g.rmse_cm.mean(),g.rmse_cm.std(),g.peak_cm.max(),g.hold_z_bias_cm.mean(),g.trim_limit_pct.mean()])
print('All 20 logs verified. Mean PPO cm, SAC cm, reduction %')
print(p.PPO.mean(),p.SAC.mean(),100*(1-p.SAC.mean()/p.PPO.mean()))
