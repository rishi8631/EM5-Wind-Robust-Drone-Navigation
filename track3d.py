"""EM5 10D. Moving targets, calm simulation. Run beside Phase 10B position.py."""
from pathlib import Path
import argparse,zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from position import XY,command,altitude

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'EM5_10D'
HZ=240
PATHS=['circle','eight']
MODES=['base','assist']
RUNS=[(n,m,p) for n in ['PPO','SAC'] for m in MODES for p in PATHS]
def reference(path):
    # Two smooth loops in 20 s with a 2 s hold. Start at rest at (0,0,1).
    t=np.arange(22*HZ+1)/HZ
    u=np.minimum(t/20,1)
    a=4*np.pi*(u-np.sin(2*np.pi*u)/(2*np.pi))
    x=.32*np.sin(a)
    y=.32*(1-np.cos(a)) if path=='circle' else .18*np.sin(2*a)
    z=1+.12*np.sin(a if path=='circle' else 2*a)
    pos=np.column_stack([x,y,z])
    vel=np.gradient(pos,1/HZ,axis=0)
    return t,pos,vel,np.gradient(vel,1/HZ,axis=0)

def flight(env,policy,mode,path):
    sim=env.sim
    state=sim.reset()[0][0].copy()
    t,pos,vel,acc=reference(path)
    rows=[]
    trim=0.
    for k in range(len(t)-1):
        ref=pos[k].copy()
        feedback=state.copy()
        if mode=='assist':
            # Track relative velocity. Add horizontal acceleration feedforward
            # through the existing 3.6 position gain. Limit altitude trim to 8 cm.
            feedback[10:13]-=vel[k]
            ref[:2]+=acc[k,:2]/3.6
            trim=float(np.clip(trim+.45*(pos[k,2]-state[2])/HZ,-.08,.08))
            ref[2]+=trim
        if k%10==0:
            thrust=policy(1+state[2]-ref[2],feedback[12])
        rpm=sim.HOVER_RPM*command(feedback,ref[:2],np.zeros(2),thrust,env.mix)
        state=sim.step(np.minimum(rpm,sim.MAX_RPM)[None,:])[0][0].copy()
        if not np.isfinite(state).all():
            raise ValueError("Nonfinite simulation state")
        e=state[:3]-pos[k+1]
        failed=np.linalg.norm(e[:2])>1.5 or abs(e[2])>.5
        rows.append([t[k+1],*pos[k+1],*state[:3],trim,int(failed)])
        if failed:break
    return pd.DataFrame(rows,columns='time tx ty tz x y z trim failed'.split())

def score(d,path):
    t,pos,_,_=reference(path)
    n=len(d)
    if not (0<n<len(t) and np.isfinite(d.values).all() and
            np.allclose(d.time,t[1:n+1],rtol=0,atol=1e-9) and
            np.allclose(d[['tx','ty','tz']],pos[1:n+1],rtol=0,atol=1e-9)):
        raise ValueError('Invalid times or targets')
    e=d[['x','y','z']].values-pos[1:n+1]
    h=np.linalg.norm(e[:,:2],axis=1)
    v=abs(e[:,2])
    bad=(h>1.5)|(v>.5)
    if bad[:-1].any() or not np.array_equal(bad,d.failed) or (not bad[-1] and n!=len(t)-1):
        raise ValueError('Invalid failure flags or incomplete log')
    if bad[-1]:return [1,0]+[np.nan]*6
    # Keep the final hold out of the moving-path metrics.
    moving=np.linalg.norm(e[:20*HZ],axis=1)*100
    settled=max(h[-HZ:].max(),v[-HZ:].max())<=.1
    return [0,int(settled),np.sqrt(np.mean(moving**2)),np.percentile(moving,95),
            moving.max(),100*np.mean(moving<=10),100*e[-HZ:,2].mean(),
            100*np.linalg.norm(e[-1])]

def filename(n,m,p):return f'{n}_{m}_{p}.csv'

def report(verify):
    rows=[]
    for n,m,p in RUNS:
        d=pd.read_csv(OUT/filename(n,m,p))
        rows.append([n,m,p,*score(d,p)])
    f=pd.DataFrame(rows,columns='model mode path failed settled rmse_cm p95_cm peak_cm within10_pct hold_z_bias_cm final_cm'.split())
    pairs=f.pivot(index=['model','path'],columns='mode',values='rmse_cm').reset_index()
    pairs['reduction_pct']=100*(1-pairs.assist/pairs.base.replace(0,np.nan))
    for name,df in [('flights',f),('comparison',pairs)]:
        file=OUT/(name+'.csv')
        if verify:pd.testing.assert_frame_equal(df,pd.read_csv(file),check_dtype=False,check_names=False)
        else:df.to_csv(file,index=False)
    if verify:
        print(f.round(3).to_string(index=False))
        print('Moving RMSE in cm. Positive reduction means lower error with assistance.')
        print(pairs.round(2).to_string(index=False))
        print('Verified 8 logs. Failures:',f.failed.sum(),'Settled:',f.settled.sum(),'/ 8')

def plot():
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for i,n in enumerate(['PPO','SAC']):
        for j,p in enumerate(PATHS):
            ax=axes[i,j]
            for m,color in zip(MODES,['#345590','#07816a']):
                d=pd.read_csv(OUT/filename(n,m,p))
                err=100*np.linalg.norm(d[['x','y','z']].values-d[['tx','ty','tz']].values,axis=1)
                ax.plot(d.time,err,label=m,color=color)
            ax.axvspan(20,22,color='gray',alpha=.12,label='hold')
            ax.axhline(10,ls=':',color='gray')
            ax.set(title=n+' / '+p,xlabel='Time (s)',ylabel='3D error (cm)',xlim=(0,22))
            ax.set_ylim(bottom=0)
            ax.legend()
    fig.savefig(OUT/'tracking.png',dpi=160)
    plt.close(fig)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    if parser.parse_args().verify:return report(True)
    OUT.mkdir(exist_ok=True)
    env=XY()
    try:
        for i,(n,m,p) in enumerate(RUNS,1):
            print(i,'/ 8',n,m,p,flush=True)
            flight(env,altitude(n),m,p).to_csv(OUT/filename(n,m,p),index=False)
    finally:env.close()
    report(False)
    report(True)
    plot()
    archive=ROOT/'EM5-Tracking-Results.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for file in ['flights.csv','comparison.csv','tracking.png']+[filename(*r) for r in RUNS]:
            z.write(OUT/file,file)
        z.write(__file__,'track3d.py')
        z.write(ROOT/'position.py','position.py')
    print('Saved',archive)

if __name__=='__main__':main()
