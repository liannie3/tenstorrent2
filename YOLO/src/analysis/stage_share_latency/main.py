import sys
import csv #open and read csvs
import time #timestamp for stage_share.csv
import argparse #cli args

import subprocess #runs the harness and nsys for you
from pathlib import Path #find paths relative to this script

from helper import run, latest_e2e_ms, read_nsys_csv, clean, col, avg, cost
from config import HARNESS_DIR, BENCH_DIR, STAGES, TIMED_LOOP, E2E_STEPS

#finds the average percentage of each batch spent in every stage and substage of an ASYNC (no forced syncs) e2e run,
#from nsys + the harness' NVTX ranges, then multiplies it by the unprofiled e2e batch time to estimate each substage's time
#USAGE: python3 main.py --batch_size 16 --step 4
#       python3 main.py --batch_size 16 --step 4 --reuse   (skip the runs, re-read the last saved profile for this batch size)

#does:  1. runs main.py --setting e2e with no profiler            -> unprofiled ms per batch (from stage_timings.csv)
#       2. runs main.py --setting e2e --profiled under nsys       -> NVTX ranges + the GPU work launched inside each one
#       3. exports two nsys reports to csv:
#            nvtx_pushpop_trace   host (CPU) start/end of every range
#            nvtx_gpu_proj_trace  the same ranges projected onto the GPU: first to last GPU op launched inside the range
#       4. per batch: each substep costs max(host ms, GPU ms), its share = that / the batch's total
#          host ms leaves out the OVERLAP: host time while GPU work launched by earlier substeps was still running. That
#          time is already counted in the earlier substep's GPU ms, whether the CPU was waiting on it (NMS blocking until
#          inference finishes) or working behind it (launching neck kernels while backbone runs)
#       5. saves the results table to benchmarking/stage_share.csv (one row per substep + one STAGE_TOTAL row per stage)


#NOTE: reason for inaccuracy compared to cuda events async latency timing (pass 2)
#      nsys adds a small overhead to every CUDA API call it records, so the profiled run is slower than the unprofiled run
#      importantly not evenly slower, as substeps that make many small API calls like NMS and rescale (loop over every img in the batch)
#      are inflated more than substeps with few calls like inference (only launcches a handful of compiled kernels)
#      the profiled percentages are multiplied by ONE unprofiled e2e total, which assumes every substep was slowed down equally
#      so substeps with many API calls get a larger share than reality (higher than expected latency)
#      and substeps with few API calls get a smaller share than reality (lower than expected latency)
#
#      explains why we see inference substages measure lower latency than gpu event latency implies, and nms substage incurss greater latency than events imply
#      e.g. measured on the jetson at batch 16: postprocess +49%, inference -15%, preprocess -10% vs cuda events

#NOTE: we are okay with this because the profiled async latency is only intended to give us an objective async comparison between tt and cuda (since tt lacks gpu event)
#      thus we don't have to worry about its accuracy to reality (async gpu event timing)

#CLI ARGS
parser = argparse.ArgumentParser(formatter_class = lambda prog: argparse.HelpFormatter(prog, max_help_position = 60)) #keeps help text on the same line as each flag
#NOTE: should be unncessary, only e2e runs
#parser.add_argument("--setting", choices = ["latency", "hardware", "holistic", "profile", "e2e"], default = "latency", help = "determines what setting harness runs under (defaulted to e2e)")
#NOTE: should be unnecessary, only bf16 runs for now
parser.add_argument("--precision", choices = ["bf16", "fp32"], default = "bf16", help = "determines model data percision (defaulted to bf16)") #model data precision, optional, bf16 default to best match TT
parser.add_argument("--optimization", choices = ["inductor", "aot_eager", "eager"], default = "inductor", help = "determines torch.compile backend, aot_eager = no fusion / no Triton optimization (defaulted to inductor)") #set level of compile time optimization via compilation backend tuning
parser.add_argument("--batch_size", type = int, choices = [1, 2, 4, 8, 16, 32, 64] , default = 1, help = "determines throughput of images sent through the model per batch (defaulted to 1)")
parser.add_argument("--step", type = int, choices = [1,2,4,8,16], default = 1, help = "creates subset of image database composed of every nth image (defaulted to 1)") #used to create accurate subset of db
parser.add_argument("--reuse", action = "store_true", help = "indicates that previous runs profiled data may be reused for calculation (defaulted to false, useful for demo)") #indicates if step 1-3 are to be skipped, and only recalculates stale data
args = parser.parse_args()

batch_size = str(args.batch_size) #NOTE: string, since it goes on the command line and is compared to the csv's text
harness_args = ["main.py", "--setting", "e2e", "--batch_size", batch_size, "--step", str(args.step),
                "--optimization", args.optimization, "--precision", args.precision] #args to be passed to harness run
profile = BENCH_DIR / f"nsys_e2e_b{batch_size}_{args.optimization}_{args.precision}" #nsys adds .nsys-rep, nsys stats adds _<report>.csv

#paths to traces from current or previous runs (recalculated in --reuse case)
host_csv = Path(f"{profile}_nvtx_pushpop_trace.csv")
gpu_csv = Path(f"{profile}_nvtx_gpu_proj_trace.csv")

if not args.reuse:
    #1. unprofiled run
    run("STEP 1: unprofiled e2e run", [sys.executable] + harness_args, HARNESS_DIR) #run harness in unprofiled (e2e) mode and capture e2e latency

    #2. profiled run (same command under nsys, plus --profiled)
    run("STEP 2: profiled e2e run under nsys", ["nsys", "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                                                 "--force-overwrite=true", "-o", str(profile), sys.executable]
                                                 + harness_args + ["--profiled"], HARNESS_DIR) #run harness in profiled mode and capture e2e latency

    #3. export host ranges and their GPU projection to csv
    host_csv.unlink(missing_ok = True) #remove old exports so nsys stats doesn't stop to ask about them
    gpu_csv.unlink(missing_ok = True) #remove old exports so nsys stats doesn't stop to ask about them

    Path(f"{profile}.sqlite").unlink(missing_ok = True)     #nsys stats converts the profile to sqlite first and won't overwrite an old one
    run("STEP 3: exporting NVTX ranges", ["nsys", "stats", "--force-export=true", "--report", "nvtx_pushpop_trace",
                                          "--report", "nvtx_gpu_proj_trace", "--format", "csv", "--output", str(profile),
                                          f"{profile}.nsys-rep"], HARNESS_DIR) #run nsys stats saving host and gpu timeline reports as csvs

elif not (host_csv.exists() and gpu_csv.exists()): #no previous work to recalculate off of
    sys.exit(f"ERROR: --reuse flag BUT NO SAVED EXPORTS FOR BATCH {batch_size} ({host_csv.name}, {gpu_csv.name})")
e2e_ms, e2e_step = latest_e2e_ms(BENCH_DIR / "stage_timings.csv", batch_size, E2E_STEPS, str(args.step), args.optimization, args.precision)

#read host ranges: (name, start, end) in ns
ranges = []
for row in read_nsys_csv(host_csv):
    try:
        ranges.append((clean(col(row, "Name")), float(col(row, "Start")), float(col(row, "End"))))
    except (TypeError, ValueError): #if row is cut off or not a range
        pass #skip current line
ranges.sort(key = lambda r: r[1]) #order by start time

#read GPU projections: (name, host start) -> (GPU ms, GPU end ns)
#ignores ranges that launched no gpu work
gpu = {}
for row in read_nsys_csv(gpu_csv):
    try:
        key = (clean(col(row, "Name")), float(col(row, "Orig Start")))
        start, dur = float(col(row, "Projected Start")), float(col(row, "Projected Duration"))
        gpu[key] = (dur / 1e6, start + dur)
    except (TypeError, ValueError):
        pass

#only keep ranges inside the timed loop to eliminate any warmup batche data
loop = [r for r in ranges if r[0] == TIMED_LOOP]
if not loop:
    sys.exit(f"ERROR: NO {TIMED_LOOP} RANGE FOUND")
loop_start, loop_end = loop[-1][1], loop[-1][2] #latest timed loop in the file
ranges = [r for r in ranges if loop_start <= r[1] and r[2] <= loop_end and r[0] != TIMED_LOOP]

#split into batches (a new batch starts at every first-stage range) and give every substep its stage
batches = [] #list of batches, each a list of (stage, substep, host ms, overlap ms, GPU ms)
stage, stage_end, sub_end = None, 0, 0
gpu_done = 0 #ns when the GPU finished everything launched so far (on the same clock as the CPU ranges)
for name, start, end in ranges:
    if name in STAGES:
        if name == STAGES[0]:
            batches.append([])
        stage, stage_end = name, end
        continue
    if not (batches and stage and start < stage_end): #not inside a stage
        continue
    if start < sub_end: #nested inside the previous substep (a library's own range), already counted in that substep
        continue
    sub_end = end
    g_ms, g_end = gpu.get((name, start), (0.0, 0))
    overlap = max(0.0, min(end, gpu_done) - start) #part of this range while earlier GPU work was still running
    batches[-1].append((stage, name, (end - start) / 1e6, overlap / 1e6, g_ms))
    gpu_done = max(gpu_done, g_end)
if not batches:
    sys.exit(f"ERROR: NO BATCHES FOUND (check STAGES match the range names in {host_csv})")

order = [] #(stage, substep) in the order they ran
shares, host, overlaps, gpu_t = {}, {}, {}, {}
for batch in batches:
    total = sum(cost(h, w, g) for _, _, h, w, g in batch)
    if total <= 0:
        continue
    for st, name, h, w, g in batch:
        key = (st, name)
        if key not in shares:
            order.append(key)
            shares[key], host[key], overlaps[key], gpu_t[key] = [], [], [], []
        shares[key].append(cost(h, w, g) / total * 100)
        host[key].append(h)
        overlaps[key].append(w)
        gpu_t[key].append(g)

#display results in command line
#prints the average % of every substep (grouped by stage), times the unprofiled e2e time
n = len(batches)
bs = int(batch_size)
stage_ms = {} #stage -> est. ms per image
rows = [] #rows for stage_share.csv, same numbers as the table printed below
print(f"\n    RESULTS: batch {batch_size}, {n} batches, unprofiled e2e {e2e_ms:.3f} ms per batch ({e2e_step})    ")
print(f"  {'STAGE':<16} {'SUBSTEP':<22} {'host ms':>8} {'overlap':>8} {'GPU ms':>8} {'avg %':>7} {'est. ms/img':>12}")
for st in STAGES:
    stage_pct = 0.0
    for key in [k for k in order if k[0] == st]:
        pct = avg(shares[key])
        stage_pct += pct
        print(f"  {st:<16} {key[1]:<22} {avg(host[key]):>8.3f} {avg(overlaps[key]):>8.3f} {avg(gpu_t[key]):>8.3f} {pct:>7.2f} "
              f"{pct / 100 * e2e_ms / bs:>12.3f}")
        rows.append({"stage" : st, "substep" : key[1], "host_ms" : avg(host[key]), "overlap_ms" : avg(overlaps[key]),
                     "gpu_ms" : avg(gpu_t[key]), "avg_pct" : pct, "ms_per_image" : pct / 100 * e2e_ms / bs})
    stage_ms[st] = stage_pct / 100 * e2e_ms / bs #store this stage's est. ms per image
    print(f"  {st:<16} {'STAGE TOTAL':<22} {'':>8} {'':>8} {'':>8} {stage_pct:>7.2f} {stage_ms[st]:>12.3f}")
    rows.append({"stage" : st, "substep" : "STAGE_TOTAL", "host_ms" : "", "overlap_ms" : "", "gpu_ms" : "",
                 "avg_pct" : stage_pct, "ms_per_image" : stage_ms[st]})

#per image and per batch totals of every stage
print()
for st in STAGES:
    print(f"  {st:<16} EST. TIME PER IMAGE {stage_ms[st]:>10.3f} ms   PER BATCH {stage_ms[st] * bs:>10.3f} ms")

print(f"\n  NOTE: host / overlap / GPU ms are from the profiled run, per batch. overlap = host time while earlier GPU work still ran")
print(f"        est. ms/img = avg % x unprofiled e2e per batch / batch size")
print(f"\n  SAVED: {profile}.nsys-rep  (open in Nsight Systems to see the timeline)")
print(f"  SAVED: {host_csv}")
print(f"  SAVED: {gpu_csv}")

#save the results table to stage_share.csv
#NOTE: optimization / precision are the harness defaults, since this script doesn't pass them (see the commented out args above)
#NOTE: only saved on a fresh run, --reuse re-reads a profile that's already saved, so saving again would add the same run twice
if args.reuse:
    print(f"  NOT SAVED TO stage_share.csv (--reuse, this profile was saved when it was made)")
else:
    share_csv = BENCH_DIR / "stage_share.csv"
    fields = ["timestamp", "batch_size", "step", "optimization", "precision", "batches", "e2e_ms_per_batch",
              "stage", "substep", "host_ms", "overlap_ms", "gpu_ms", "avg_pct", "ms_per_image"]
    new_file = not share_csv.exists()
    with open(share_csv, "a", newline = "") as f:
        writer = csv.DictWriter(f, fieldnames = fields)
        if new_file:
            writer.writeheader()
        for row in rows:
            writer.writerow({"timestamp" : time.strftime("%Y-%m-%d %H:%M:%S"), "batch_size" : batch_size, "step" : args.step,
                             "optimization" : args.optimization, "precision" : args.precision, "batches" : n, "e2e_ms_per_batch" : e2e_ms, **row})
    print(f"  SAVED: {share_csv}")
