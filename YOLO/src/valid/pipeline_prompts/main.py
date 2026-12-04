import sys
import os
import json
import argparse #cli arguments
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent.parent #YOLO/src (this file is in YOLO/src/valid/golden_file_accuracy)
sys.path.insert(0, str(SRC_DIR / "yolo"))
from yoloPIPE import make_hybrid_prompt, harness_detect, native_detect, plural

#NOTE: PIPELINE VALIDATION: runs yoloPIPE's front end over every nth dataset image and saves each image's hybrid prompt
#      run it on both platforms with the same --step and --prompt, copy one file over, then --compare
#USAGE: python pipeline_prompts.py --name jetson --step 4
#       python pipeline_prompts.py --name tt --step 4 --compare jetson_step4      (after copying prompts_jetson_step4.json to the TT pc)
parser = argparse.ArgumentParser(formatter_class = lambda prog: argparse.HelpFormatter(prog, max_help_position = 60))
parser.add_argument("--name", required = True, help = "platform tag for the saved file, e.g. jetson or tt")
parser.add_argument("--step", type = int, choices = [1,2,4,8,16], default = 4, help = "every nth image of the dataset (defaulted to 4)")
parser.add_argument("--prompt", default = "What should the driver watch out for", help = "VQA prompt the classes get added to")
parser.add_argument("--optimization", default = None, help = "same as yoloPIPE.py: TT 0, 1 or 2 / jetson inductor, aot_eager or eager")
parser.add_argument("--native", action = "store_true", help = "plain ultralytics instead of the harness")
parser.add_argument("--compare", default = None, help = "tag of another prompts file to compare against, e.g. jetson_step4")
args = parser.parse_args()

IMG_DIR = SRC_DIR.parent / "input_images" / "CAM_FRONT"
OUT_DIR = SRC_DIR.parent / "benchmarking" / "pipeline_prompts"
OUT_DIR.mkdir(parents = True, exist_ok = True)

#VALIDATION 1: INPUT DATA, the data path exists and every image in the step can be read as a 3 channel (BGR) color image
#NOTE: checked before the harness runs, since run_pipeline skips unreadable images and the prompts would no longer line up with their files
print("VALIDATION 1: input data")
if not IMG_DIR.is_dir():
    sys.exit(f"FAIL: DATA PATH NOT FOUND: {IMG_DIR}")
print(f"  data path found: {IMG_DIR}")
images = sorted(str(p) for p in IMG_DIR.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[::args.step]
if not images:
    sys.exit(f"FAIL: NO .jpg, .jpeg OR .png IMAGES IN {IMG_DIR}")
import cv2
bad_inputs = 0
for img in images:
    im = cv2.imread(img)
    if im is None:
        print(f"  UNREADABLE IMAGE: {Path(img).name}")
        bad_inputs += 1
    elif im.ndim != 3 or im.shape[2] != 3:
        print(f"  NOT A 3 CHANNEL COLOR IMAGE: {Path(img).name} (shape {im.shape})")
        bad_inputs += 1
print(f"  {len(images) - bad_inputs} / {len(images)} images valid (step {args.step} of the dataset)")
if bad_inputs:
    sys.exit("FAIL: fix or remove the images above before running the pipeline")
print("PASS: data path found and every image is valid\n")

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
#NOTE: the harness's setup and stage time prints are hidden, only the prompts matter here
import io
import contextlib
prompts = {}
for img in images:
    with contextlib.redirect_stdout(io.StringIO()):
        if args.native:
            dets, names = native_detect(img)
        else:
            dets, names = harness_detect(img, args.optimization)
    prompts[Path(img).name] = make_hybrid_prompt(args.prompt, dets[:, 5], names)
    print(f"  {Path(img).name}: {prompts[Path(img).name]}")

#VALIDATION 2: OUTPUT PROMPTS, every image got a hybrid prompt the next model can take as input:
#  a non empty printable string, in the T' = [T; T_obj] format yoloPIPE builds, and only naming classes yolo actually has
print("\nVALIDATION 2: hybrid prompts")
start = args.prompt + ". Notably scan for: "
end = " objects during analysis."
valid_items = set() #everything yoloPIPE can write for the model's 80 coco names, e.g. "car" or "multiple cars"
for n in names.values():
    valid_items.update([n, "multiple " + plural(n)])
bad_outputs = 0
no_classes = 0
if len(prompts) != len(images):
    print(f"  ONLY {len(prompts)} PROMPTS FOR {len(images)} IMAGES")
    bad_outputs += 1
for n, p in prompts.items():
    problem = None
    if not isinstance(p, str) or not p.strip():
        problem = "NOT A NON EMPTY STRING"
    elif not p.isprintable():
        problem = "HAS NON PRINTABLE CHARACTERS (e.g. newlines)"
    elif not p.startswith(start) or not p.endswith(end):
        problem = "NOT IN THE T' = [T; T_obj] FORMAT"
    else:
        added = added.replace(", and ", ", ").removeprefix("and ").replace(" and ", ", ") #splits "a, b, and c" and "a and b"
        added = [c.strip() for c in added.split(", ") if c.strip()]
        unknown = [c for c in added if c not in valid_items]
        if unknown:
            problem = f"NAMES CLASSES YOLO DOESN'T HAVE: {unknown}"
        elif not added:
            no_classes += 1 #still a usable string, yolo just found nothing new to add
    if problem:
        print(f"  {n}: {problem}\n    {p!r}")
        bad_outputs += 1
longest = max(prompts.values(), key = len)
print(f"  {len(prompts) - bad_outputs} / {len(prompts)} prompts valid, {no_classes} with no classes added, longest is {len(longest.split())} words / {len(longest)} characters")
print("PASS: every output is a hybrid prompt string ready for the next model" if bad_outputs == 0 else "FAIL: see the prompts above")
print()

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
