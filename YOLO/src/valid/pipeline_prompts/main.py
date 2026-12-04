import sys
import os
import json
import argparse #cli arguments
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent.parent #YOLO/src (this file is in YOLO/src/valid/golden_file_accuracy)
sys.path.insert(0, str(SRC_DIR / "yolo"))
from yoloPIPE import make_hybrid_prompt, harness_detect, native_detect

#NOTE: PIPELINE VALIDATION: runs yoloPIPE's front end over every nth dataset image and saves each image's hybrid prompt
#      run it on both platforms with the same --step and --prompt, copy one file over, then --compare
#USAGE: python pipeline_prompts.py --name jetson --step 4
#       python pipeline_prompts.py --name tt --step 4 --compare jetson_step4      (after copying prompts_jetson_step4.json to the TT pc)
parser = argparse.ArgumentParser(formatter_class = lambda prog: argparse.HelpFormatter(prog, max_help_position = 60))
parser.add_argument("--name", required = True, help = "platform tag for the saved file, e.g. jetson or tt")
parser.add_argument("--step", type = int, choices = [4,8,16], default = 4, help = "every nth image of the dataset (defaulted to 4)")
parser.add_argument("--prompt", default = "What should the driver watch out for", help = "VQA prompt the classes get added to")
parser.add_argument("--optimization", default = None, help = "same as yoloPIPE.py: TT 0, 1 or 2 / jetson inductor, aot_eager or eager")
parser.add_argument("--native", action = "store_true", help = "plain ultralytics instead of the harness")
parser.add_argument("--compare", default = None, help = "tag of another prompts file to compare against, e.g. jetson_step4")
args = parser.parse_args()

IMG_DIR = SRC_DIR.parent / "input_images" / "CAM_FRONT"
OUT_DIR = SRC_DIR.parent / "benchmarking" / "pipeline_prompts"
OUT_DIR.mkdir(parents = True, exist_ok = True)

images = sorted(str(p) for p in IMG_DIR.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[::args.step]
if not images:
    sys.exit(f"ERROR: NO IMAGES IN {IMG_DIR}")

#NOTE: harness_detect loads and compiles the model on every call, so after the first image hand back the same compiled model
#      otherwise every image would recompile (minutes each on TT)
if not args.native:
    import torch
    harness_dir = SRC_DIR / ("substage_compiled" if torch.cuda.is_available() else "xla_yolo") #same pick as harness_detect
    sys.path.insert(0, str(harness_dir))
    import main as harness_main
    first_load = harness_main.load_model
    loaded = []
    def load_once():
        if not loaded:
            loaded.append(first_load())
        return loaded[0]
    harness_main.load_model = load_once #harness_detect's "from main import load_model" now gets this

#run yoloPIPE's front end once per image, one hybrid prompt per image keyed by file name
prompts = {}
for img in images:
    if args.native:
        dets, names = native_detect(img)
    else:
        dets, names = harness_detect(img, args.optimization)
    prompts[Path(img).name] = make_hybrid_prompt(args.prompt, dets[:, 5], names)

tag = args.name + ("_native" if args.native else "") + (f"_{args.optimization}" if args.optimization else "") + f"_step{args.step}"
out_path = OUT_DIR / f"prompts_{tag}.json"
with open(out_path, "w") as f:
    json.dump({"prompt": args.prompt, "prompts": prompts}, f, indent = 1)
print(f"saved {len(prompts)} hybrid prompts at {out_path}")

if args.compare:
    other_path = OUT_DIR / f"prompts_{args.compare}.json"
    if not other_path.exists():
        sys.exit(f"ERROR: NO PROMPTS FILE {other_path}")
    with open(other_path) as f:
        other = json.load(f)
    if other["prompt"] != args.prompt:
        sys.exit("ERROR: THE TWO FILES USED DIFFERENT --prompt")
    common = [n for n in prompts if n in other["prompts"]]
    same = 0
    shown = 0
    for n in common:
        if prompts[n] == other["prompts"][n]:
            same += 1
        elif shown < 3: #print a few that differ
            print(f"{n}\n  {tag}: {prompts[n]}\n  {args.compare}: {other['prompts'][n]}")
            shown += 1
    print(f"identical hybrid prompts vs {args.compare}: {same} / {len(common)} = {100 * same / len(common):.1f} %")

#NOTE: on TT the nanobind leak report prints at exit, hide it once everything above has printed
sys.stdout.flush()
sys.stderr.flush()
os.dup2(os.open(os.devnull, os.O_WRONLY), 2)
