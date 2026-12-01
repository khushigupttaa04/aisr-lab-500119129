# Experiment 7: Webots notes

Webots version: R2025a   OS / CPU:Windows 11, 13th Gen Intel Core i7-1355U (1.70 GHz), 16 GB RAM, Dell Inspiron 14 5430
Python 3.11.18
## Commands run
```bash
set WEBOTS_HOME=C:\Users\Public\Webots
python run_repeats.py C:\aisr\webots-robotics-sim 3        # default, cruise=0.9, pioneer default, bubble=0.15
# Exercise 1 (cruise 0.2 to 1.0), same script with ONLY=swarm_cruise0.2,... 
python tools\run_experiment.py swarm --seconds 120 --name swarm_dt64_run1   # Exercise 4, run 1-3 each for 64 ms and 8 ms
```
Runs are in `runs/` (CSV per run) and `runs/log.txt` (printed tables).

## Done by hand
- Screenshot of the swarm arena in Webots (own screen): `figs/swarm_arena.png`
- Trajectory plots: `plot_labelled.py runs/<file>.csv` (axis labels added to the course plot script), PNGs copied to `figs/`
- Figure 7.4: `plot_ex1.py`
- Exercises attempted: 1 (speed vs safety, cruise 0.2 to 1.0) and 4 (time step 8 and 64 ms)

## Changed files
- tools/run_experiment.py: Windows backslash fix in the logger output path
- worlds/swarm_arena.wbt: basicTimeStep changed to 64 and to 8 for Exercise 4, then restored to 32

## Notes
- Repeats of one setting gave identical results in the same session. An earlier test run under CPU load gave 65% coverage (default setting).