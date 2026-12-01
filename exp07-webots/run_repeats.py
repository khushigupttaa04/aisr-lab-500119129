"""Run the Webots experiments several times per setting and keep every run.

Usage (from anywhere):
    python run_repeats.py <path-to-webots-robotics-sim> [repeats]

Needs Webots R2025a installed. Takes a while: each run is 120 s (swarm) or 180 s
(pioneer) of simulated time, run in fast mode. Every run's CSV is copied to
runs/ with a run number, and the printed metric table goes to runs/log.txt,
so nothing is overwritten.
"""
import os, subprocess, sys, shutil

repo = os.path.abspath(sys.argv[1])
repeats = int(sys.argv[2]) if len(sys.argv) > 2 else 3
here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "runs")
os.makedirs(out, exist_ok=True)

# (world, seconds, label, --set parameters)
SETTINGS = [
    ("swarm", 120, "swarm_default", []),
    ("swarm", 120, "swarm_cruise0.9", ["cruise=0.9"]),
    ("pioneer", 180, "pioneer_default", []),
    ("pioneer", 180, "pioneer_bubble0.15", ["bubble=0.15"]),
    # Exercise 1 (speed vs safety): extra cruise values
    ("swarm", 120, "swarm_cruise0.2", ["cruise=0.2"]),
    ("swarm", 120, "swarm_cruise0.4", ["cruise=0.4"]),
    ("swarm", 120, "swarm_cruise0.6", ["cruise=0.6"]),
    ("swarm", 120, "swarm_cruise0.8", ["cruise=0.8"]),
    ("swarm", 120, "swarm_cruise1.0", ["cruise=1.0"]),
]
only = os.environ.get("ONLY")          # e.g. ONLY=swarm_default,swarm_cruise0.9
if only:
    SETTINGS = [s for s in SETTINGS if s[2] in only.split(",")]

with open(os.path.join(out, "log.txt"), "a") as log:
    for world, secs, label, params in SETTINGS:
        for i in range(1, repeats + 1):
            name = f"{label}_run{i}"
            cmd = [sys.executable, os.path.join(repo, "tools", "run_experiment.py"), world,
                   "--seconds", str(secs), "--name", name]
            if params:
                cmd += ["--set"] + params
            print("RUN", name, flush=True)
            res = subprocess.run(cmd, capture_output=True, text=True, cwd=repo)
            text = f"===== {name} ({' '.join(params) or 'default'}) =====\n{res.stdout}{res.stderr}\n"
            print(text, flush=True); log.write(text); log.flush()
            src = os.path.join(repo, "analysis", "runs", name + ".csv")
            if os.path.exists(src):
                shutil.copy(src, os.path.join(out, name + ".csv"))
print("Done. CSVs and log.txt are in", out)
