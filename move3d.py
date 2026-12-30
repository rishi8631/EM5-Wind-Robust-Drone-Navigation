"""Team 60 EM5 Phase 10C. Simulation only. Run beside Phase 10B position.py."""
from pathlib import Path
import argparse
import zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from position import XY, altitude, command

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "EM5_3D_10C"
CASES = {f"{a}_{b}_{c}": np.array([x,y,z])
         for a,x in [('forward',.30),('back',-.30)]
         for b,y in [('left',.30),('right',-.30)]
         for c,z in [('up',1.20),('down',.80)]}
NAMES = ['PPO','SAC']

def fly(sim, mix, hold, target):
    state = sim.reset()[0][0].copy()
    rows = []
    for step in range(1,1441):
        if step % 10 == 1:
            # The frozen hover policy expects 1 - altitude. Shift its reference.
            thrust = hold(1.0 + state[2] - target[2], state[12])
        rpm = sim.HOVER_RPM * command(state,target[:2],np.zeros(2),thrust,mix)
        state = sim.step(np.minimum(rpm,sim.MAX_RPM)[None,:])[0][0].copy()
        if not np.isfinite(state).all():
            raise ValueError("Non-finite simulation output")
        error = state[:3] - target
        failed = np.linalg.norm(error[:2]) > 1.5 or abs(error[2]) > .5
        rows.append([step/240,*state[:3],*target,int(failed)])
        if failed:
            break
    return pd.DataFrame(rows,columns="seconds x y z tx ty tz failed".split())

def measure(d, target):
    xyz = d[['x','y','z']].to_numpy()
    delta = xyz - target
    horizontal = np.linalg.norm(delta[:,:2],axis=1)
    vertical = abs(delta[:,2])
    distance = np.linalg.norm(delta,axis=1)
    fail = (horizontal>1.5) | (vertical>.5)
    if not (0<len(d)<=1440 and np.isfinite(d.values).all()
            and np.allclose(d.seconds,np.arange(1,len(d)+1)/240)
            and np.allclose(d[['tx','ty','tz']],target)
            and np.array_equal(fail,d.failed) and not fail[:-1].any()
            and (fail[-1] or len(d)==1440)):
        raise ValueError("Incomplete or inconsistent flight log")
    settled = not fail[-1] and horizontal[-240:].max()<=.1 and vertical[-240:].max()<=.1
    rms = lambda a: 100*np.sqrt(np.mean(a*a))
    return [int(fail[-1]),int(settled),rms(horizontal),rms(vertical),rms(distance),100*distance[-1]]

def report(verify):
    rows = []
    for name in NAMES:
        for case,target in CASES.items():
            d = pd.read_csv(OUT/f"{name}_{case}.csv")
            rows.append([name,case,*measure(d,target)])
    flights = pd.DataFrame(rows,columns="controller case failed settled xy_cm z_cm rmse3d_cm final3d_cm".split())
    completed = flights.copy()
    completed.loc[completed.failed==1,['xy_cm','z_cm','rmse3d_cm','final3d_cm']] = np.nan
    summary = completed.groupby('controller').agg(failures=('failed','sum'),settled=('settled','sum'),
        xy_rmse_cm=('xy_cm','mean'),z_rmse_cm=('z_cm','mean'),rmse3d_cm=('rmse3d_cm','mean'),
        final3d_cm=('final3d_cm','mean')).reset_index()
    for file,table in [('flights.csv',flights),('summary.csv',summary)]:
        if verify:
            pd.testing.assert_frame_equal(table,pd.read_csv(OUT/file),check_dtype=False)
        else:
            table.to_csv(OUT/file,index=False)
    if verify:
        print(summary.round(3).to_string(index=False))
        print("Verified 16 logs. Errors are means over completed flights only.")
        print("PASS" if flights.settled.sum()==16 else "REVIEW","- settled",flights.settled.sum(),"of 16")

def plot():
    fig = plt.figure(figsize=(11,5))
    for i,case in enumerate(['forward_left_up','forward_left_down'],1):
        ax = fig.add_subplot(1,2,i,projection='3d')
        for name in NAMES:
            d = pd.read_csv(OUT/f"{name}_{case}.csv")
            ax.plot(d.x,d.y,d.z,label=name)
        ax.scatter(0,0,1,color='black',label='Start')
        ax.scatter(*CASES[case],marker='*',s=120,color='green',label='Target')
        ax.set(xlabel='X (m)',ylabel='Y (m)',zlabel='Height (m)',title=case.replace('_',' ').title())
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT/'paths.png',dpi=160)
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    if parser.parse_args().verify:
        return report(True)
    OUT.mkdir(exist_ok=True)
    env = XY()
    try:
        for name in NAMES:
            hold = altitude(name)
            for case,target in CASES.items():
                print(name,case,flush=True)
                fly(env.sim,env.mix,hold,target).to_csv(OUT/f"{name}_{case}.csv",index=False)
    finally:
        env.close()
    report(False)
    report(True)
    plot()
    archive = ROOT/'EM5-3D-Results.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for f in ['summary.csv','flights.csv','paths.png']+[f'{n}_{c}.csv' for n in NAMES for c in CASES]:
            z.write(OUT/f,f)
        z.write(__file__,'move3d.py')
        z.write(ROOT/'position.py','position.py')
    print("Saved",archive)

if __name__=='__main__':
    main()
