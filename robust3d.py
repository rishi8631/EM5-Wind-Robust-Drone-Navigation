"""EM5 10F: paired randomized gusts with fixed +10% centered payload.
Simulation only. Seeds vary disturbances, not the trained policies.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse,zipfile
import numpy as np
import pandas as pd
from stress3d import Disturbed, pb, XY, altitude, HZ, PATHS, flight, score, plt
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'EM5_10F'
SEEDS=[101,202,303,404,505]
RUNS=[(s,p,n) for s in SEEDS for p in PATHS for n in ['PPO','SAC']]
def gusts(seed):
    rng=np.random.default_rng(seed)
    t=np.arange(22*HZ)/HZ
    force=np.zeros((len(t),3))
    for center in [4,9,14]:
        start=center+rng.uniform(-1,1)
        length=rng.uniform(1.5,2.5)
        angle=rng.uniform(0,2*np.pi)
        amplitude=rng.uniform(.008,.016)
        phase=(t-start)/length
        mask=(phase>=0)&(phase<1)
        force[mask,:2]=amplitude*np.sin(np.pi*phase[mask,None])**2*np.array([np.cos(angle),np.sin(angle)])
    return force

class Trial(Disturbed):
    def __init__(self,sim,seed):
        super().__init__(sim,'payload')
        self.forces=gusts(seed)
    def step(self,rpm):
        f=self.forces[self.k]
        if np.any(f):
            xyz=pb.getBasePositionAndOrientation(self.uid,physicsClientId=self.cid)[0]
            pb.applyExternalForce(self.uid,-1,f.tolist(),xyz,pb.WORLD_FRAME,physicsClientId=self.cid)
        self.k+=1
        return self.sim.step(rpm)

def filename(s,p,n):return f'{s}_{p}_{n}.csv'
def run():
    env=XY()
    try:
        for i,(s,p,n) in enumerate(RUNS,1):
            print(i,'/',len(RUNS),s,p,n,flush=True)
            trial=Trial(env.sim,s)
            d=flight(SimpleNamespace(sim=trial,mix=env.mix),altitude(n),'assist',p)
            d['base_kg']=trial.mass
            d['actual_kg']=trial.actual
            d[['fx_N','fy_N','fz_N']]=trial.forces[:len(d)]
            d.to_csv(OUT/filename(s,p,n),index=False)
    finally:env.close()

def report(check):
    rows=[]
    for s,p,n in RUNS:
        d=pd.read_csv(OUT/filename(s,p,n))
        if not (np.allclose(d.base_kg,.027) and np.allclose(d.actual_kg,.0297)
                and np.allclose(d[['fx_N','fy_N','fz_N']],gusts(s)[:len(d)],atol=1e-10)
                and np.max(abs(d.trim))<=.08000001):
            raise ValueError('Check mass, trim or forces in '+filename(s,p,n))
        rows.append([s,p,n,*score(d,p),100*np.mean(np.isclose(abs(d.trim),.08,rtol=0,atol=1e-8))])
    f=pd.DataFrame(rows,columns='seed path model failed settled rmse_cm p95_cm peak_cm within10_pct hold_z_bias_cm final_cm trim_limit_pct'.split())
    summary=f.groupby(['path','model']).agg(failures=('failed','sum'),settled=('settled','sum'),
        completed=('rmse_cm','count'),mean_cm=('rmse_cm','mean'),sd_cm=('rmse_cm','std'),
        worst_peak_cm=('peak_cm','max'),bias_cm=('hold_z_bias_cm','mean'),
        trim_limit_pct=('trim_limit_pct','mean')).reset_index()
    pairs=f.pivot(index=['path','seed'],columns='model',values='rmse_cm').reset_index()
    pairs.columns.name=None
    pairs['ppo_minus_sac_cm']=pairs.PPO-pairs.SAC
    for name,table in [('flights',f),('summary',summary),('paired',pairs)]:
        file=OUT/(name+'.csv')
        if check:pd.testing.assert_frame_equal(table,pd.read_csv(file),check_dtype=False)
        else:table.to_csv(file,index=False)
    if check:
        print(summary.round(3).to_string(index=False))
        print('Verified 20 logs. Settled:',f.settled.sum(),'/ 20. Failures:',f.failed.sum())
        print('Errors exclude failed runs. SD is across disturbance seeds.')
    return pairs

def plot(pairs):
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True,layout='constrained')
    for ax,p in zip(axes,PATHS):
        d=pairs[pairs.path==p]
        for n in ['PPO','SAC']:ax.plot(d.seed.astype(str),d[n],'o-',label=n)
        ax.set(title=p,xlabel='Gust seed',ylabel='Moving 3D RMSE (cm)')
        ax.set_ylim(bottom=0)
        ax.legend()
    fig.suptitle('10% added mass and randomized gusts | Missing points indicate failures')
    fig.savefig(OUT/'paired.png',dpi=160)
    plt.close(fig)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    if parser.parse_args().verify:return report(True)
    OUT.mkdir(exist_ok=True)
    run()
    report(False)
    plot(report(True))
    archive=ROOT/'EM5-Robust-Results.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for f in ['flights.csv','summary.csv','paired.csv','paired.png']+[filename(*r) for r in RUNS]:
            z.write(OUT/f,f)
        for f in ['position.py','track3d.py','stress3d.py','robust3d.py']:z.write(ROOT/f,f)
    print('Saved',archive)
if __name__=='__main__':main()
