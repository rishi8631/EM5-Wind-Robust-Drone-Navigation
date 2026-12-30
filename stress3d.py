"""Team 60 EM5 10E. Paired calm, gust and centered payload simulations.
Keep beside position.py and track3d.py. No new training.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse, zipfile
import pybullet as pb
import numpy as np
import pandas as pd
from track3d import XY, HZ, PATHS, altitude, flight, score, plt

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'EM5_10E'
CONDITIONS=['calm','gust','payload','both']
RUNS=[(n,p,c) for n in ('PPO','SAC') for p in PATHS for c in CONDITIONS]

def ratio(c):
    return 1.10 if c in ('payload','both') else 1.

def push(t,c):
    # Prescribed smooth external force in world axes, newtons. No measured wind.
    if c in ('gust','both'):
        for start,dx,dy in [(4.,1,0),(9.,0,-1),(14.,-.8,.6)]:
            if start<=t<start+2:
                return .012*np.sin(np.pi*(t-start)/2)**2*np.array([dx,dy,0.])
    return np.zeros(3)

class Disturbed:
    def __init__(self,sim,c):
        self.sim,self.c=sim,c
        self.HOVER_RPM,self.MAX_RPM=sim.HOVER_RPM,sim.MAX_RPM
    def reset(self):
        result=self.sim.reset()
        self.k=0
        self.uid=int(self.sim.DRONE_IDS[0])
        self.cid=self.sim.CLIENT
        self.mass=pb.getDynamicsInfo(self.uid,-1,physicsClientId=self.cid)[0]
        if ratio(self.c)>1:
            pb.changeDynamics(self.uid,-1,mass=self.mass*ratio(self.c),physicsClientId=self.cid)
        self.actual=pb.getDynamicsInfo(self.uid,-1,physicsClientId=self.cid)[0]
        if not np.isclose(self.actual,self.mass*ratio(self.c)):
            raise RuntimeError('Payload setup failed')
        return result
    def step(self,rpm):
        force=push(self.k/HZ,self.c)
        if np.any(force):
            center=pb.getBasePositionAndOrientation(self.uid,physicsClientId=self.cid)[0]
            pb.applyExternalForce(self.uid,-1,force.tolist(),center,pb.WORLD_FRAME,physicsClientId=self.cid)
        self.k+=1
        return self.sim.step(rpm)

def name(n,p,c):
    return f'{n}_{p}_{c}.csv'

def run():
    env=XY()
    try:
        for i,(n,p,c) in enumerate(RUNS,1):
            print(i,'/',len(RUNS),n,p,c,flush=True)
            sim=Disturbed(env.sim,c)
            d=flight(SimpleNamespace(sim=sim,mix=env.mix),altitude(n),'assist',p)
            d['base_kg']=sim.mass
            d['actual_kg']=sim.actual
            d[['fx_N','fy_N','fz_N']]=np.array([push(k/HZ,c) for k in range(len(d))])
            d.to_csv(OUT/name(n,p,c),index=False)
    finally:
        env.close()

def report(check):
    rows=[]
    nominal=None
    for n,p,c in RUNS:
        d=pd.read_csv(OUT/name(n,p,c))
        if nominal is None:nominal=d.base_kg.iloc[0]
        if not (nominal>0 and np.allclose(d.base_kg,nominal) and
                np.allclose(d.actual_kg,nominal*ratio(c)) and
                np.allclose(d[['fx_N','fy_N','fz_N']],[push(k/HZ,c) for k in range(len(d))])):
            raise ValueError('Disturbance log mismatch '+name(n,p,c))
        rows.append([n,p,c,*score(d,p)])
    f=pd.DataFrame(rows,columns='model path condition failed settled rmse_cm p95_cm peak_cm within10_pct hold_z_bias_cm final_cm'.split())
    f['extra_rmse_cm']=f.rmse_cm-f.groupby(['model','path']).rmse_cm.transform(lambda s:s.iloc[0])
    file=OUT/'flights.csv'
    if check:
        pd.testing.assert_frame_equal(f,pd.read_csv(file),check_dtype=False)
        print(f[['model','path','condition','failed','settled','rmse_cm','peak_cm','within10_pct','extra_rmse_cm']].round(3).to_string(index=False))
        print('Verified 16 logs. Failures:',f.failed.sum(),'Settled:',f.settled.sum(),'/ 16')
        print('Positive extra_rmse_cm means worse than calm. Failed flights have blank errors.')
    else:f.to_csv(file,index=False)

def plot():
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained',sharex=True,sharey=True)
    for i,n in enumerate(['PPO','SAC']):
        for j,p in enumerate(PATHS):
            ax=axes[i,j]
            for c in CONDITIONS:
                d=pd.read_csv(OUT/name(n,p,c))
                e=d[['x','y','z']].values-d[['tx','ty','tz']].values
                ax.plot(d.time,100*np.linalg.norm(e,axis=1),label=c)
            for start in [4,9,14]:ax.axvspan(start,start+2,color='gray',alpha=.12)
            ax.axhline(10,ls=':',color='gray')
            ax.set(title=n+' / '+p,xlabel='Time (s)',ylabel='3D error (cm)',xlim=(0,22))
            ax.legend(fontsize=8)
    fig.suptitle('Assisted tracking | Shading marks gust windows')
    fig.savefig(OUT/'stress.png',dpi=150)
    plt.close(fig)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    if parser.parse_args().verify:return report(True)
    OUT.mkdir(exist_ok=True)
    run()
    report(False)
    report(True)
    plot()
    archive=ROOT/'EM5-Stress-Results.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for f in ['flights.csv','stress.png']+[name(*r) for r in RUNS]:z.write(OUT/f,f)
        for f in ['position.py','track3d.py','stress3d.py']:z.write(ROOT/f,f)
    print('Saved',archive)
if __name__=='__main__':main()
