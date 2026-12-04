import torch
import sys
import os
import argparse #cli arguments
from pathlib import Path

from ultralytics import YOLO
from ultralytics.engine.results import Results

SCRIPT_DIR = Path(__file__).resolve().parent 
SRC_DIR = SCRIPT_DIR.parent #YOLO/src, where both harness folders are

#NOTE: yolo front end of the pipeline
#      runs provided front view image and adds the classes it finds that're not mentioned in the prompt
#      to a hybrid prompt 
#USAGE: python yoloPIPE.py path/to/image.jpg "what should the driver watch out for"


#helper function that turns a class name plural (person -> people, bus -> buses, car -> cars)
def plural(class_name):
    if class_name == "person":
        return "people"
    if class_name.endswith(("s", "sh", "ch", "x")): #bus, bench, toothbrush
        return class_name + "es"
    return class_name + "s"

def make_hybrid_prompt(prompt, class_ids, names):
    #detect classes undetected in prompt to add front-end context, counting the boxes of each
    counts = {} #class name -> number of boxes, in the order yolo found them
    for class_tensor in class_ids:
        class_id = int(class_tensor) #class id are encoded  as ints
        class_name = names[class_id] #fetch string associated with class id
        if not (class_name in prompt):
            counts[class_name] = counts.get(class_name, 0) + 1

    cat_list = []
    for class_name, n in counts.items():
        if n == 1:
            cat_list.append(class_name) #car
        else:
            cat_list.append("multiple " + plural(class_name)) #multiple cars

    #format T_obj into readable english
    if len(cat_list) == 1:
        cat = cat_list[0] #car
    elif len(cat_list) == 2:
        cat = cat_list[0] + " and " + cat_list[1] #car and multiple people
    else:
        cat = ", ".join(cat_list[:-1]) + ", and " + cat_list[-1] if cat_list else "" #multiple cars, bus, and multiple people

    #return hybrid prompt
    return prompt + ". Notably scan for: " + cat + " objects during analysis."

#helper function that runs imagee through platform's harness and returns its detections and associated class names
#NOTE: currently uses same precision and a batch size of 1 to match pipeline set up
def harness_detect(image, optimization):
    jetson = torch.cuda.is_available() #detect if on jetson or not
    HARNESS_DIR = SRC_DIR / ("substage_compiled" if jetson else "xla_yolo")
    if not HARNESS_DIR.exists():
        sys.exit(f"ERROR: NO HARNESS FOLDER AT {HARNESS_DIR}")
    sys.path.insert(0, str(HARNESS_DIR)) #lets this file import the harness's config.py, main.py and run.py
    os.chdir(HARNESS_DIR) #run from the harness folder so its relative yolov8n.pt weights path still works
    import config
    from main import load_model
    from run import run_pipeline

    config.DTYPE = torch.bfloat16 #maintain data percision for objectivity
    config.PROFILE = True #indicates no recording of run
    if jetson: #running on jetson side
        if optimization is None:
            optimization = "inductor"
        if optimization not in ("inductor", "aot_eager", "eager"):
            sys.exit(f"ERROR: JETSON only accomodates --optimization levels of inductor, aot_eager OR eager, NOT {optimization}")
        config.COMPILE_BACKEND = optimization #NOTE: set before load_model compiles the stages
    else: #running on tt side
        import torch_xla.runtime as xr #used to pick the bh p150a card as the xla device
        import torch_xla #used to set the compiler options (optimization level)
        if optimization is None:
            optimization = "2"
        if optimization not in ("0", "1", "2"):
            sys.exit(f"ERROR: TT BH p150a only accomodates --optimization levels of 0, 1 OR 2, NOT {optimization}")
        xr.set_device_type("TT") #select TT card as device before model
        torch_xla.set_custom_compile_options({"optimization_level": int(optimization)})
    print(f"   harness: {HARNESS_DIR.name}, optimization lvl: {optimization}, data precision of: bf16, batch: 1")
    model = load_model()
    outputs = run_pipeline(model, [image], 1, config.DEVICE) #2 warmup calls compile the graphs, then 1 timed run (prints its stage times)

    #NOTE: return (x1, y1, x2, y2, confidence, class) detections for the image and corresponding dictionary of class IDs used by model to translate from int to detected class
    return outputs[0][0].float().cpu(), model.names #first batch, first image
    
#helper function that runs plain ultralytics on the image (NOT THROUGH HARNESS)
def native_detect(image):
    device = "cpu" #runs on NVIDIA and APL devices only so set to CPU for objectivity with tt side
    model = YOLO(str(SCRIPT_DIR / "yolov8n.pt")) #set model as pretrained nano yolo
    with torch.autocast("cpu", dtype = torch.bfloat16):
        results = model(image, profile = True, device = device) #run detection on input img with pipeline level benchmarking
    
    #NOTE: return (x1, y1, x2, y2, confidence, class) detections for the image and corresponding dictionary of class IDs used by model to translate from int to detected class
    return results[0].boxes.data.float().cpu(), model.names
    
def main():
    parser = argparse.ArgumentParser(formatter_class = lambda prog: argparse.HelpFormatter(prog, max_help_position = 60))
    parser.add_argument("image", help = "front view image path (.png, .jpg or .jpeg)")
    parser.add_argument("prompt", help = "VQA prompt, group together within quotes")
    parser.add_argument("--optimization", default = None, help = "TT: 0, 1 or 2 (defaulted to 2)   jetson: inductor, aot_eager, or eager (defaulted to inductor)")
    parser.add_argument("--native", action = "store_true", help = "use native ultralytics (fp32, CPU) instead of this platform's harness")    
    args = parser.parse_args()
    
    if not args.image.lower().endswith((".png",".jpg",".jpeg")): #ensure valid img type
        sys.exit(f"ERROR: {args.image} IS NOT A .png, .jpg OR .jpeg")
    image = str(Path(args.image).expanduser().resolve()) #absolute path, since harness_detect changes folder
    if not os.path.exists(image):
        sys.exit(f"ERROR: {image} DOESN'T EXIST")
    
    if args.native:
        dets, names = native_detect(image)
    else:
        dets, names = harness_detect(image, args.optimization)
    
    #save to be viewed outside of shell
    import cv2
    os.makedirs(SCRIPT_DIR / "output_images", exist_ok = True)
    Results(cv2.imread(image), path = image, names = names, boxes = dets).save(filename = str(SCRIPT_DIR / "output_images" / "output.jpg"))

    #pass only 6th column of dets which contains the detected class ids from yolo
    hybrid_prompt = make_hybrid_prompt(args.prompt, dets[:, 5], names)
    print(hybrid_prompt)
    
if __name__ == "__main__":
    main()
    #NOTE: on TT the nanobind leak report prints at exit, hide it once everything above has printed
    sys.stdout.flush()
    sys.stderr.flush()
    os.dup2(os.open(os.devnull, os.O_WRONLY), 2)
