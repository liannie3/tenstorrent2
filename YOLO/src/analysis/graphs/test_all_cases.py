import os
import sys
import csv
import time
import signal #stops a run that went over its time limit
import argparse
import subprocess #runs the harness / stage share
from pathlib import Path

#NOTE: GOAL is to fill benchmarking/ with every run the graphs notebook needs, for every combination of the lists below
#      runs ONE AT A TIME (nothing shares the card or a tt-smi window), and skips any combination that's already
#      in the logs, so rerunning this only fills the gaps and never adds the same run twice
#      order: latency + e2e first (fast), then stage share, then hardware (slow), so the quick graphs work early
#NOTE: TT always runs bf16 (the harness has no --precision), PRECISIONS is only used to match the precision column in the logs
#NOTE: no nsys on TT, the stage share runs tracy itself (host run + card profiler run)
#NOTE: the card is used by every run, check nobody else is using it before starting, and tracy runs are CPU heavy
#NOTE: any run still going after its TIME_LIMIT_MIN is stopped and marked FAILED (TIMED OUT) so one hang can't block the rest
#      it stops the run AND everything the run started (tracy, the harness under stage share), nothing else on the machine
#      it asks them to stop first, and only force kills whatever is still running 30 s later. nothing is deleted
#LOCATION: YOLO/src/analysis/graphs/fill_logs.py (next to the graphs notebook)
#USAGE: python fill_logs.py --dry_run     list what would run, run nothing
#       python fill_logs.py               run everything that's missing (leave it in tmux)

#WHAT TO RUN (edit these)
BATCH_SIZES = [1, 2, 4, 8, 16, 32]
STEPS = [4]
OPTIMIZATIONS = [0, 1, 2] #TT-XLA optimization levels
PRECISIONS = ["bf16"] #see NOTE at the top
SETTINGS = ["latency", "e2e", "stage_share", "hardware"] #remove any you don't want
#minutes a run can take before it counts as hung, raise one if real runs get stopped (each "done in" line shows how long they take)
TIME_LIMIT_MIN = {"latency" : 10, "e2e" : 10, "stage_share" : 15, "hardware" : 15}

parser = argparse.ArgumentParser()
parser.add_argument("--dry_run", action = "store_true", help = "list the runs that are missing, run nothing")
args = parser.parse_args()

SRC_DIR = Path(__file__).parent.parent.parent #this file is in YOLO/src/analysis/graphs, 3 parents up is YOLO/src
BENCH_DIR = SRC_DIR.parent / "benchmarking"
HARNESS = "xla_yolo/main.py" #NOTE: must match the harness folder name
STAGE_SHARE = "analysis/stage_share_latency/main.py"
LOG_DIR = BENCH_DIR / "fill_logs" #full output of every run, for when one fails
LOG_DIR.mkdir(parents = True, exist_ok = True)

#helper func that reads a csv into a list of dicts (empty list if it doesn't exist yet)
def read(name):
    path = BENCH_DIR / name
    if not path.exists():
        return []
    return list(csv.DictReader(open(path)))

#helper func that is True when a run with these settings is already in the logs
def done(setting, b, step, opt, prec):
    if setting == "stage_share":
        #NOTE: also needs this run's tracy folders (the tracy timeline in the notebook reads them), older runs don't have them
        tracy = BENCH_DIR / f"tracy_e2e_b{b}_opt{opt}_{prec}_host" / ".logs" / "tracy_ops_data.csv"
        if not tracy.exists():
            return False
        for r in read("stage_share.csv"):
            if (r.get("batch_size") == str(b) and r.get("step") == str(step)
                    and r.get("optimization") == str(opt) and r.get("precision") == prec):
                return True
        return False
    if setting == "hardware": #no precision column in the hardware csvs
        for r in read("hw_stages.csv"):
            if r.get("batch_size") == str(b) and r.get("step") == str(step) and r.get("optimization") == str(opt):
                return True
        return False
    wanted_pass = "substep_timing" if setting == "latency" else "e2e" #latency writes PASS 1 then PASS 2, PASS 2 last means it finished
    for r in read("stage_timings.csv"):
        if (r.get("pass") == wanted_pass and r.get("batch_size") == str(b) and r.get("step") == str(step)
                and r.get("optimization") == str(opt) and r.get("precision") == prec):
            return True
    return False

#helper func that stops a run and everything it started (they all share one process group, see start_new_session below)
#NOTE: asks nicely first (SIGTERM) so the card gets closed properly, force kills (SIGKILL) only what's still running after 30 s
def stop(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError: #already finished
        return
    try:
        proc.wait(timeout = 30)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL) #anything left in the group (e.g. tracy's capture) even if the run itself exited
    except ProcessLookupError:
        pass

#helper func that runs one command from YOLO/src, saves its whole output to a log, and returns True if it worked
#NOTE: start_new_session puts the run and everything it starts in their own process group, so stop() only hits those
def run(cmd, log_name, limit_min):
    log = LOG_DIR / f"{log_name}.log"
    start = time.time()
    header = "$ " + " ".join(str(c) for c in cmd) + "\n\n"
    try:
        proc = subprocess.Popen([str(c) for c in cmd], cwd = SRC_DIR, stdout = subprocess.PIPE, stderr = subprocess.PIPE,
                                text = True, start_new_session = True)
    except FileNotFoundError: #program not installed, count it as failed and keep going
        log.write_text(header + f"ERROR: {cmd[0]} NOT FOUND")
        print(f"    FAILED: {cmd[0]} not found")
        return False
    try:
        out, err = proc.communicate(timeout = limit_min * 60)
    except subprocess.TimeoutExpired: #hung, stop it and move on
        stop(proc)
        out, err = proc.communicate()
        log.write_text(header + out + "\n" + err + f"\n\nERROR: TIMED OUT, STOPPED AFTER {limit_min} MIN")
        print(f"    FAILED: TIMED OUT after {limit_min} min, stopped  (output: {log})")
        return False
    except KeyboardInterrupt: #ctrl-c on this script also stops the run it started (it's in its own group, so ctrl-c doesn't reach it)
        print("\n    ctrl-c, stopping the current run...")
        stop(proc)
        raise
    log.write_text(header + out + "\n" + err)
    print(f"    {'done' if proc.returncode == 0 else 'FAILED'} in {time.time() - start:.0f} s  (output: {log})")
    return proc.returncode == 0

#every missing run, in order
todo = []
for setting in SETTINGS:
    for prec in PRECISIONS:
        for opt in OPTIMIZATIONS:
            for step in STEPS:
                for b in BATCH_SIZES:
                    if opt == 2 and b == 32: #opt 2 runs out of L1 memory at batch 32, it fails every time
                        continue
                    if not done(setting, b, step, opt, prec):
                        todo.append((setting, b, step, opt, prec))

print(f"{len(todo)} runs missing")
for setting, b, step, opt, prec in todo:
    print(f"  {setting:<11} batch {b:<3} step {step:<3} opt {opt:<3} {prec}")
if args.dry_run or not todo:
    sys.exit()

results = [] #(name, "done" / "FAILED" / "skipped") for the summary at the end
start_all = time.time()
for i, (setting, b, step, opt, prec) in enumerate(todo):
    name = f"{setting}_b{b}_step{step}_opt{opt}_{prec}"
    print(f"\n[{i + 1}/{len(todo)}] {name}  ({time.strftime('%H:%M:%S')})")
    if done(setting, b, step, opt, prec): #another run filled it in the meantime
        print("    already in the logs, skipped")
        results.append((name, "skipped"))
        continue
    harness_args = ["--batch_size", b, "--step", step, "--optimization", opt]
    if setting == "stage_share":
        ok = run([sys.executable, STAGE_SHARE] + harness_args, name, TIME_LIMIT_MIN[setting])
    else:
        ok = run([sys.executable, HARNESS, "--setting", setting] + harness_args, name, TIME_LIMIT_MIN[setting])
    if ok:
        results.append((name, "done"))
    else:
        results.append((name, "FAILED"))

#SUMMARY: every run and how it went, then the failed ones with where to find their output
summary = [f"FINISHED {time.strftime('%m-%d %H:%M:%S')}, {(time.time() - start_all) / 60:.0f} min", ""]
for name, status in results:
    summary.append(f"  {status:<8} {name}")
failed = []
for name, status in results:
    if status == "FAILED":
        failed.append(name)
summary.append("")
summary.append(f"{len(results) - len(failed)} of {len(results)} worked")
if failed:
    summary.append("FAILED, output of each one is in benchmarking/fill_logs/:")
    for name in failed:
        summary.append(f"  {name}.log")
else:
    summary.append("NOTHING FAILED")
print("\n" + "\n".join(summary))
(LOG_DIR / "summary.txt").write_text("\n".join(summary) + "\n") #same summary saved, in case the terminal is gone
