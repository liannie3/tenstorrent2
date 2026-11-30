import sys, os
import argparse #cli arguments
from pathlib import Path
import torch

#PATH LOGIC
HARNESS_DIR = Path(__file__).parent.parent.parent / "ai_nn_yolo" #NOTE: harness that produces the detections, must match the folder name
sys.path.insert(0, str(HARNESS_DIR)) #lets this file import main.py and config.py from the harness folder
os.chdir(HARNESS_DIR) #run from the harness folder so relative paths like the yolov8n.pt weights still work

import config
from main import main, load_image_path

#NOTE: runs the ttnn harness once and saves every image's detections, keyed by image file name, to be compared later
#      keyed by name so a --step subset can be checked against a full (step 1) golden, image by image
#      no TT-XLA here: the ttnn harness opens the card itself, so there's no device type or optimization level to set
#      always bf16 (the card's native format), bf16 stays in the file name so tags line up with the CUDA golden files
#USAGE: python save_golden_ttnn.py --name ttnn                          full set reference (step 1)
#       python save_golden_ttnn.py --name ttnn --step 4 --batch_size 8   every 4th image, batch 8
parser = argparse.ArgumentParser(formatter_class = lambda prog: argparse.HelpFormatter(prog, max_help_position = 60)) #keeps help text on the same line as each flag
parser.add_argument("--name", default = "ttnn", help = "platform tag for the golden file's name (defaulted to ttnn)")
parser.add_argument("--step", type = int, choices = [1,2,4,8,16], default = 1, help = "creates subset of image database composed of every nth image (defaulted to 1, the full set)")
parser.add_argument("--batch_size", type = int, choices = [1, 2, 4, 8, 16, 32, 64], default = 1, help = "determines throughput of images sent through the model per batch (defaulted to 1)")
args = parser.parse_args()

#temporarily override the config.py file's settings for this run only (same as the harness main.py does from its own args)
#NOTE: for the subset consistency check keep everything but --step the same on both files
from argparse import Namespace

#ai_nn_yolo's main() takes its own argparse args, so build them here
#NOTE: "latency" is the setting that returns detections (from its last pass, the unsynchronized end to end run)
results = main(Namespace(setting = "latency", batch_size = args.batch_size, step = args.step))
if results is None:
    sys.exit("NO DETECTIONS RETURNED, check what run_pipeline in ai_nn_yolo/run.py returns")

#flatten into one detection tensor per image (rows: x1, y1, x2, y2, confidence, class)
#NOTE: works whether run_pipeline returns one list per batch or one tensor per image
dets = []
for item in results:
    if torch.is_tensor(item):
        dets.append(item.float().cpu())
    else:
        dets.extend(d.float().cpu() for d in item)
#the harness runs img_paths[::step] in order and only drops the last partial batch, so detection i belongs to name i
names = [p.name for p in load_image_path(config.IMG_DIR)[::args.step]][:len(dets)]

#ensure directory for golden to be saved to exists
out_dir = config.BENCH_DIR / "golden_files"
out_dir.mkdir(parents = True, exist_ok = True)
#only non default options go in the name, e.g. ttnn_bf16_step4, ttnn_bf16_step4_b8
tag = (f"{args.name}_bf16" + (f"_step{args.step}" if args.step != 1 else "") + (f"_b{args.batch_size}" if args.batch_size != 1 else ""))
out_path = out_dir / f"golden_{tag}.pt"
torch.save({"names": names, "dets": dets, "step": args.step, "batch_size": args.batch_size, "precision": "bf16",
            "optimization": "ttnn"}, out_path)
print(f"saved golden file at {out_path} ({len(dets)} images)") #indicates where the golden file was saved, and what name it's saved under
print(f"compare with: python compare.py <reference tag> {tag}")
