"""Team 60 / EM5 Phase 10A: simulated collective-thrust altitude control only.
Run from EM5-Phase10 with .venv\x5cScripts\x5cpython.exe hover.py.
This pilot uses nominal mass, no PID and no horizontal disturbances.
"""
from pathlib import Path
import sys,os,shutil,zipfile,hashlib,argparse,math,subprocess
os.environ['MPLBACKEND']='Agg'
import numpy as np
import pandas as pd
import gymnasium as gym
import pybullet as p
import torch
from stable_baselines3 import PPO,SAC
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.utils.enums import DroneModel
torch.set_num_threads(1)
HZ=240
PER=10
DURATION=6
CASES=['level','low','high','push_up','push_down']
class Hover(gym.Env):
    def __init__(self):
        self.sim=CtrlAviary(drone_model=DroneModel.CF2X,initial_xyzs=np.array([[0.,0.,1.]]),pyb_freq=HZ,ctrl_freq=HZ,gui=False,record=False)
        self.action_space=gym.spaces.Box(-1.,1.,(1,),dtype=np.float32)
        self.observation_space=gym.spaces.Box(-np.inf,np.inf,(2,),dtype=np.float32)
    def obs(self):
        return np.array([(1-self.z)*4,self.v*2],dtype=np.float32)
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        self.sim.reset()
        self.k=0
        self.cid=self.sim.CLIENT
        self.body=int(self.sim.DRONE_IDS[0])
        r=self.np_random
        if options is None:
            self.z=float(r.uniform(.8,1.2))
            self.v=float(r.uniform(-.12,.12))
            self.push=float(r.uniform(-.035,.035))
        else:
            case=options['case']
            self.z={'low':.85,'high':1.15}.get(case,1.)
            self.v=0.
            self.push={'push_up':.03,'push_down':-.03}.get(case,0.)
        p.resetBasePositionAndOrientation(self.body,[0.,0.,self.z],[0.,0.,0.,1.],physicsClientId=self.cid)
        p.resetBaseVelocity(self.body,linearVelocity=[0.,0.,self.v],angularVelocity=[0.,0.,0.],physicsClientId=self.cid)
        return self.obs(),{}
    def step(self,action):
        u=float(np.clip(action[0],-1,1))
        rpm=float(np.clip(self.sim.HOVER_RPM*(1+.12*u),0,self.sim.MAX_RPM))
        cmd=np.full((1,4),rpm)
        reason=''
        for _ in range(PER):
            if self.push and 480<=self.k<528:
                p.applyExternalForce(self.body,-1,[0.,0.,self.push],[0.,0.,0.],p.LINK_FRAME,physicsClientId=self.cid)
            s=self.sim.step(cmd)[0][0]
            self.k+=1
            self.z=float(s[2]);self.v=float(s[12])
            if not np.isfinite([self.z,self.v]).all():raise ValueError('Invalid state')
            if abs(1-self.z)>.5:
                reason='too low' if self.z<.5 else 'too high'
                break
        reward=1.-4*abs(self.z-1)-.4*abs(self.v)-.02*u*u-5*bool(reason)
        return self.obs(),reward,bool(reason),self.k>=DURATION*HZ,{'reason':reason}
    def close(self): self.sim.close()

def evaluate(env,name,agent,out):
    rows=[]
    for case in CASES:
        obs,_=env.reset(seed=101,options={'case':case})
        log=[]
        while True:
            action=np.zeros(1) if agent is None else agent.predict(obs,deterministic=True)[0]
            obs,_,failed,end,info=env.step(action)
            log.append([env.k/HZ,env.z,env.v,float(action[0])])
            if failed or end:break
        d=pd.DataFrame(log,columns=['seconds','height_m','vertical_speed_mps','collective'])
        d.to_csv(out/f'{name}_{case}.csv',index=False)
        err=(d.height_m-1).abs()
        rows.append([name,case,env.k/HZ,int(failed),info['reason'] or 'finished',100*np.sqrt(np.mean(err**2)),int(not failed and err.tail(24).max()<=.10)])
    df=pd.DataFrame(rows,columns=['controller','test','seconds','failed','reason','partial_or_full_rmse_cm','settled'])
    df.to_csv(out/f'{name}.csv',index=False)
    print(df.round(3).to_string(index=False),flush=True)
    return df

def verify(out):
    tables=[]
    for name in ['Fixed','PPO','SAC']:
        df=pd.read_csv(out/f'{name}.csv')
        assert list(df.test)==CASES and (df.controller==name).all()
        for a in df.itertuples():
            d=pd.read_csv(out/f'{name}_{a.test}.csv')
            err=(d.height_m-1).abs()
            assert np.isfinite(d.values).all() and d.seconds.is_monotonic_increasing
            assert math.isclose(d.seconds.iloc[-1],a.seconds,abs_tol=1e-8)
            assert math.isclose(100*np.sqrt(np.mean(err**2)),a.partial_or_full_rmse_cm,abs_tol=1e-7)
            assert (err.iloc[:-1]<=.500000001).all()
            assert bool(a.failed)==bool(err.iloc[-1]>.5)
            assert a.failed or len(d)==144
            assert a.settled==int(not a.failed and err.tail(24).max()<=.1)
        tables.append(df)
    allrows=pd.concat(tables,ignore_index=True)
    allrows.to_csv(out/'flights.csv',index=False)
    allrows['finished_cm']=allrows.partial_or_full_rmse_cm.where(allrows.failed==0)
    summary=allrows.groupby('controller').agg(tests=('test','size'),failures=('failed','sum'),settled=('settled','sum'),mean_seconds=('seconds','mean'),completed_rmse_cm=('finished_cm','mean'))
    print(summary.round(3).to_string())
    summary.to_csv(out/'summary.csv')
    print('Verified 15 logs. Settled = finished and within 10 cm for the last second.')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--quick',action='store_true')
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    steps=512 if args.quick else 4096
    out=Path(__file__).resolve().parent/f'EM5_Hover_{steps}'
    if args.verify:
        verify(out);return
    out.mkdir(exist_ok=True)
    env=Hover()
    try:
        ref=evaluate(env,'Fixed',None,out)
        if not ref.settled.iloc[0] or ref.partial_or_full_rmse_cm.iloc[0]>1 or ref.settled.iloc[1:3].sum():
            raise RuntimeError('Check nominal hover RPM and altitude reset before training.')
        print('Fixed RPM check passed')
        if args.check:return
        key=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        shutil.copy2(__file__,out/'hover.py')
        (out/'packages.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
        (out/'command.txt').write_text('python hover.py'+(' --quick' if args.quick else ''))
        for name in ['PPO','SAC']:
            marker=out/(name+'.done')
            modelpath=out/(name+'.zip')
            params=dict(seed=42,device='cpu',verbose=1,policy_kwargs=dict(net_arch=[32,32]),batch_size=64)
            algo=PPO if name=='PPO' else SAC
            if marker.exists() and marker.read_text()==key and zipfile.is_zipfile(modelpath):
                print('Reusing',name)
                agent=algo.load(str(modelpath),device='cpu')
            else:
                if name=='PPO':
                    agent=PPO('MlpPolicy',env,n_steps=256,n_epochs=6,learning_rate=.001,**params)
                else:
                    agent=SAC('MlpPolicy',env,buffer_size=20000,learning_starts=128,train_freq=1,gradient_steps=1,**params)
                print('Training',name,steps,flush=True)
                agent.learn(total_timesteps=steps)
                agent.save(str(modelpath))
                marker.write_text(key)
            evaluate(env,name,agent,out)
    finally:env.close()
    verify(out)
    dest=out.parent/('EM5-Hover-Quick' if args.quick else 'EM5-Hover-Results')
    archive=shutil.make_archive(str(dest),'zip',root_dir=out.parent,base_dir=out.name)
    print('COMPLETE:',archive)
if __name__=='__main__':main()
