import sys
import os
import json
import argparse #cli arguments
import io
import contextlib
from pathlib import Path
import cv2

SRC_DIR = Path(__file__).resolve().parent.parent.parent #YOLO/src (this file is in YOLO/src/valid/pipeline_prompts)
sys.path.insert(0, str(SRC_DIR / "yolo"))
from yoloPIPE import make_hybrid_prompt, harness_detect, native_detect, plural

#NOTE: PIPELINE VALIDATION: runs yoloPIPE's front end over every nth dataset image and saves each image's hybrid prompt
#      check 1: data path is found and every input image is valid
#      check 2: every output is a hybrid prompt string the next model can take as input
#      check 3 (--compare): another run (other platform or --native) made the same hybrid prompts
#USAGE: python pipeline_prompts/main.py --name jetson --step 16
#       python pipeline_prompts/main.py --name tt --step 16 --compare jetson_step16      (after copying prompts_jetson_step16.json to the TT pc)
parser = argparse.ArgumentParser(formatter_class = lambda prog: argparse.HelpFormatter(prog, max_help_position = 60))
parser.add_argument("--name", required = True, help = "platform tag for the saved file, e.g. jetson or tt")
parser.add_argument("--step", type = int, choices = [1,2,4,8,16], default = 4, help = "every nth image of the dataset (defaulted to 4)")
parser.add_argument("--prompt", default = "What should the driver watch out for", help = "VQA prompt the classes get added to")
parser.add_argument("--optimization", default = None, help = "same as yoloPIPE.py: TT 0, 1 or 2 / jetson inductor, aot_eager or eager")
parser.add_argument("--native", action = "store_true", help = "plain ultralytics instead of the harness")
parser.add_argument("--compare", default = None, help = "tag of another prompts file to compare against, e.g. jetson_step16")
args = parser.parse_args()

IMG_DIR = SRC_DIR.parent / "input_images" / "CAM_FRONT"
OUT_DIR = SRC_DIR.parent / "benchmarking" / "pipeline_prompts"
OUT_DIR.mkdir(parents = True, exist_ok = True)
MATCH_PCT = 95 #% of images that must get the same added classes and counts on both runs (--compare)

#VALIDATION CHECK 1: INPUT DATA, the data path exists and every image in the step can be read as a 3 channel (BGR) color image
#NOTE: checked before the harness runs, since run_pipeline skips unreadable images and the prompts would no longer line up with their files
if not IMG_DIR.is_dir():
    print(f"    ===Pipeline input data validation check FAILED!===\n    ===Expected data path {IMG_DIR}, actual: not found===")
    sys.exit(1)
images = sorted(str(p) for p in IMG_DIR.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[::args.step]
bad_inputs = 0
for img in images:
    im = cv2.imread(img)
    if im is None:
        print(f"  UNREADABLE IMAGE: {Path(img).name}")
        bad_inputs += 1
    elif im.ndim != 3 or im.shape[2] != 3:
        print(f"  NOT A 3 CHANNEL COLOR IMAGE: {Path(img).name} (shape {im.shape})")
        bad_inputs += 1
print("data path:", IMG_DIR)
print("valid images:", len(images) - bad_inputs, "/", len(images), f"(step {args.step} of the dataset)")
if images and bad_inputs == 0:
    print(f"    ===Pipeline input data validation check PASSED!===\n    ===Expected data path found and every image valid, actual: {len(images)} / {len(images)} valid===")
else:
    print(f"    ===Pipeline input data validation check FAILED!===\n    ===Expected data path found and every image valid, actual: {len(images) - bad_inputs} / {len(images)} valid===")
    sys.exit(1)
print()

#run yoloPIPE's front end once per image, one hybrid prompt per image keyed by file name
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

#NOTE: native_detect also loads yolov8n.pt on every call, so hand back the first loaded model for every image after it
if args.native:
    import yoloPIPE
    first_yolo = yoloPIPE.YOLO
    yolo_models = {}
    def yolo_once(path):
        if path not in yolo_models:
            yolo_models[path] = first_yolo(path)
        return yolo_models[path]
    yoloPIPE.YOLO = yolo_once #native_detect's YOLO(...) now gets this

#NOTE: the harness's setup and stage time prints are hidden, only the prompts matter here
prompts = {}
for img in images:
    with contextlib.redirect_stdout(io.StringIO()):
        if args.native:
            dets, names = native_detect(img)
        else:
            dets, names = harness_detect(img, args.optimization)
    prompts[Path(img).name] = make_hybrid_prompt(args.prompt, dets[:, 5], names)
    print(f"  {Path(img).name}: {prompts[Path(img).name]}")
print()

#VALIDATION CHECK 2: OUTPUT PROMPTS, every image got a hybrid prompt the next model can take as input:
#  a non empty printable string, in the T' = [T; T_obj] format yoloPIPE builds, only naming classes yolo actually has
start = args.prompt + ". Notably scan for: "
end = " objects during analysis."

#helper function that pulls the added items out of a hybrid prompt, e.g. ["multiple cars", "truck", "bus"]
def added_items(p):
    added = p[len(start):len(p) - len(end)] #e.g. "multiple cars, truck, and bus"
    added = added.replace(", and ", ", ").removeprefix("and ").replace(" and ", ", ") #splits "a, b, and c" and "a and b"
    return [c.strip() for c in added.split(", ") if c.strip()]

valid_items = set() #everything yoloPIPE can write for the model's 80 coco names, e.g. "car" or "multiple cars"
for n in names.values():
    valid_items.update([n, "multiple " + plural(n)])
bad_outputs = 0
no_classes = 0
for n, p in prompts.items():
    problem = None
    if not isinstance(p, str) or not p.strip():
        problem = "NOT A NON EMPTY STRING"
    elif not p.isprintable():
        problem = "HAS NON PRINTABLE CHARACTERS (e.g. newlines)"
    elif not p.startswith(start) or not p.endswith(end):
        problem = "NOT IN THE T' = [T; T_obj] FORMAT"
    else:
        added = added_items(p)
        unknown = [c for c in added if c not in valid_items]
        if unknown:
            problem = f"NAMES CLASSES YOLO DOESN'T HAVE: {unknown}"
        elif not added:
            no_classes += 1 #still a usable string, yolo just found nothing new to add
    if problem:
        print(f"  {n}: {problem}\n    {p!r}")
        bad_outputs += 1
if len(prompts) != len(images):
    bad_outputs += len(images) - len(prompts) #images that got no prompt at all
longest = max(prompts.values(), key = len)
print("hybrid prompts:", len(prompts), "  with no classes added:", no_classes, "  longest:", len(longest.split()), "words /", len(longest), "characters")
if bad_outputs == 0:
    print(f"    ===Pipeline hybrid prompt output validation check PASSED!===\n    ===Expected every image to get a valid hybrid prompt string, actual: {len(prompts)} / {len(images)} valid===")
else:
    print(f"    ===Pipeline hybrid prompt output validation check FAILED!===\n    ===Expected every image to get a valid hybrid prompt string, actual: {len(images) - bad_outputs} / {len(images)} valid===")

tag = args.name + ("_native" if args.native else "") + (f"_{args.optimization}" if args.optimization else "") + f"_step{args.step}"
out_path = OUT_DIR / f"prompts_{tag}.json"
with open(out_path, "w") as f:
    json.dump({"prompt": args.prompt, "prompts": prompts}, f, indent = 1)
print(f"\nsaved {len(prompts)} hybrid prompts at {out_path}")

#VALIDATION CHECK 3 (--compare): the other run's pipeline tells the next model the same thing on the same images
#NOTE: classes are listed in confidence order, so a tiny confidence shift can swap two of them without changing what the next model is told
#      so the check passes on the same added items in any order, identical strings are reported alongside
if args.compare:
    other_path = OUT_DIR / f"prompts_{args.compare}.json"
    if not other_path.exists():
        sys.exit(f"ERROR: NO PROMPTS FILE {other_path}")
    with open(other_path) as f:
        other = json.load(f)
    if other["prompt"] != args.prompt:
        sys.exit("ERROR: THE TWO FILES USED DIFFERENT --prompt")
    common = [n for n in prompts if n in other["prompts"]]
    if not common:
        sys.exit("ERROR: NO IMAGES IN COMMON, use the same --step on both runs")
    identical = 0
    same_items = 0
    shown = 0
    for n in common:
        if prompts[n] == other["prompts"][n]:
            identical += 1
        if sorted(added_items(prompts[n])) == sorted(added_items(other["prompts"][n])):
            same_items += 1
        elif shown < 3: #print a few where the next model would be told something different
            print(f"  {n}\n    {tag}: {prompts[n]}\n    {args.compare}: {other['prompts'][n]}")
            shown += 1
    identical_pct = round(100 * identical / len(common), 1)
    match = round(100 * same_items / len(common), 1)
    print("identical hybrid prompts:", identical, "/", len(common), "=", identical_pct, "%")
    print("same added classes and counts (order ignored):", same_items, "/", len(common), "=", match, "%")
    if match >= MATCH_PCT:
        print(f"    ===Pipeline hybrid prompt match validation check PASSED!===\n    ===Expected {MATCH_PCT}% matching or above, actual: {match}%===")
    else:
        print(f"    ===Pipeline hybrid prompt match validation check FAILED!===\n    ===Expected {MATCH_PCT}% matching or above, actual: {match}%===")

#NOTE: on TT the nanobind leak report prints at exit, hide it once everything above has printed
sys.stdout.flush()
sys.stderr.flush()
os.dup2(os.open(os.devnull, os.O_WRONLY), 2)
