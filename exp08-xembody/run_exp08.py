"""Run Experiment 8 (PyBullet cross-embodiment) and keep your own outputs.

Usage:
    conda activate aisr-xembody
    python run_exp08.py <path-to-AISR-Cross-Embodiment-PyBullet>            # parts 0-5
    python run_exp08.py <path-to-AISR-Cross-Embodiment-PyBullet> exercises   # E1 and E2

The project's own results/ folder (the instructor's reference run) is renamed
to results_instructor first, so every file you submit comes from your run.
Outputs are copied here: results/ (parts 0-5), exercises/<name>/ (exercises),
and the terminal output of every command is saved as a .txt next to them.
"""
import os, shutil, subprocess, sys, platform

proj = os.path.abspath(sys.argv[1])
mode = sys.argv[2] if len(sys.argv) > 2 else "main"
here = os.path.dirname(os.path.abspath(__file__))
res_dir = os.path.join(proj, "results")
old = os.path.join(proj, "results_instructor")

if os.path.isdir(res_dir) and not os.path.isdir(old):
    os.rename(res_dir, old)
os.makedirs(res_dir, exist_ok=True)

def run(label, args, dest):
    cmd = [sys.executable] + args
    print("\n>>>", " ".join(cmd), flush=True)
    p = subprocess.run(cmd, cwd=proj, capture_output=True, text=True)
    text = p.stdout + p.stderr
    print(text[-3000:])
    os.makedirs(dest, exist_ok=True)
    with open(os.path.join(dest, label + "_output.txt"), "w") as f:
        f.write(" ".join(cmd) + "\n\n" + text)
    return p.returncode

if mode == "main":
    dest = os.path.join(here, "results")
    steps = [
        ("00_check_setup", ["experiments/00_check_setup.py"]),
        ("01_explore", ["experiments/01_explore_embodiments.py"]),
        ("02_joint_space", ["experiments/02_joint_space_transfer.py", "--episodes", "10"]),
        ("03_task_space", ["experiments/03_task_space_transfer.py", "--episodes", "20"]),
        ("04_learn_once", ["experiments/04_learn_once_deploy_many.py"]),
        ("05_multi", ["experiments/05_multi_embodiment.py"]),
    ]
    for label, args in steps:
        if run(label, args, dest) != 0:
            print("FAILED:", label, "- fix the error above, then rerun."); break
    if os.path.isdir(res_dir):
        shutil.copytree(res_dir, dest, dirs_exist_ok=True)
else:
    # Exercises E1 and E2. Each run is copied out before the next one overwrites results/.
    ex = [("E1_source_xarm6", ["--source", "xarm6"]),
          ("E2_demos10", ["--demos", "10"]),
          ("E2_demos20", ["--demos", "20"]),
          ("E2_demos40", ["--demos", "40"])]
    for label, extra in ex:
        dest = os.path.join(here, "exercises", label)
        run(label, ["experiments/04_learn_once_deploy_many.py"] + extra, dest)
        shutil.copytree(res_dir, dest, dirs_exist_ok=True)

with open(os.path.join(here, "environment_used.txt"), "w") as f:
    f.write(f"Python {sys.version}\n{platform.platform()}\n{platform.processor()}\n")
print("\nDone. Your files are in", here)
