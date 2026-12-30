# Team 60 · EM5 | Drone trajectory tracking

**22AIE213 Machine Learning Capstone** · Simulated quadrotor tracking with PPO and SAC altitude control, conventional horizontal steering and motion compensation.

Download the project and open [EM5-Project.html](EM5-Project.html) locally to rotate the replay, choose a route and change gust seeds. [EM5-Demo.mp4](EM5-Demo.mp4) shows the figure eight for seed 505. Neither requires Python.

## Main result

| Route | PPO mean ± SD (cm) | SAC mean ± SD (cm) |
|---|---:|---:|
| Circle | 7.59 ± 0.25 | 3.60 ± 0.49 |
| Figure eight | 7.94 ± 0.23 | 4.48 ± 0.39 |

SAC had lower moving 3D RMSE in all ten paired scenarios. The mean of the ten per-flight RMSEs fell from 7.7654 cm to 4.0361 cm, a 48.02% reduction. All 20 flights settled. Seeds vary disturbances only. This comparison applies to the tested simulation, with no hardware validation.

## Dataset and evaluation

[Final data](results/Robust) • [Matched comparisons](results/Robust/paired.csv) • [Summary](results/Robust/summary.csv)

The simulator generated 20 CSV logs named by gust seed, path and policy. Each contains 5,280 rows at 240 Hz. Time is in seconds, t-prefixed coordinates are targets, x/y/z are actual positions in meters, trim is the height correction in meters, masses are kilograms, and forces are newtons. Each run has three synthetic force pulses and 10% extra base mass. No external weather records enter this benchmark.

For each flight compute 100 times the square root of the mean squared 3D distance over 4,800 moving samples. Reserve the last two seconds for holding. Settled means horizontal and absolute vertical errors each remained within 10 cm during the final second. Failure means horizontal error exceeded 1.5 m or vertical error exceeded 0.5 m. Summary SD is the sample standard deviation across five disturbance seeds.

## Verify the saved data

From the extracted folder in Windows Command Prompt, use Python with NumPy and pandas. The script checks the targets, gusts, masses, errors and summary tables without running PyBullet.

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install numpy pandas
.venv\Scripts\python.exe verify_results.py
```

## Reproduce the simulation

Use the existing EM5 environment or continue with the commands below. PyBullet may require Microsoft C++ Build Tools with the Windows SDK. The simulator revision matches the recorded training environment.

```bat
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install --no-deps https://github.com/learnsyslab/gym-pybullet-drones/archive/8d9fb0eeac092b600cd6c646f6301a4d3e31d47d.zip
.venv\Scripts\python.exe robust3d.py
.venv\Scripts\python.exe robust3d.py --verify
```

New logs go into EM5_10F. The archived results stay separate. The replay uses saved data and does not refresh after a rerun.

## Experiment history

Direct motor control failed all 24 initial tests. The Direct folder retains that summary. The final approach separates altitude learning from horizontal steering.

- hover.py trains the altitude policies. position.py embeds frozen policy weights from the original run. Retraining does not replace them.
- position.py tests horizontal motion. move3d.py combines altitude and diagonal movement.
- track3d.py compares baseline and assisted tracking. stress3d.py varies force and mass.
- robust3d.py compares the assisted policies under matched randomized gusts.

Only the final study includes every raw log here. Earlier folders contain selected results. The five seeds are 101, 202, 303, 404 and 505.
