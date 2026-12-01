# Experiment 8: cross-embodiment transfer notes

Environment: conda env `aisr-xembody`, Python _x.y_, PyBullet _x.y.z_   OS / CPU: Windows 11, 13th Gen Intel Core i7-1355U (1.70 GHz), 16 GB RAM, Dell Inspiron 14 5430
Python 3.11.18
## Commands run
```bash
conda activate aisr-xembody
python run_exp08.py <path-to>/AISR-Cross-Embodiment-PyBullet            # parts 0-5 -> results/
python run_exp08.py <path-to>/AISR-Cross-Embodiment-PyBullet exercises  # E1, E2 -> exercises/
```
Terminal output of each command: `results/*_output.txt`, `exercises/*/*_output.txt`.
The instructor's reference results were set aside (renamed `results_instructor`) before running.

## Exercises chosen
- E1: source robot xarm6 (`--source xarm6`)
- E2: fewer demonstrations (`--demos 10, 20, 40`)

## Files not committed
The project's `xembody/` and `experiments/` folders are the instructor's; they are not re-uploaded.
