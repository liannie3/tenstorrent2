#!/usr/bin/env python3
"""Build a unified P150 project from an existing functional checkout and this update."""
import argparse, shutil, sys, zipfile
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--original',type=Path,required=True,help='Directory containing working bench.py, metrics.py, TinyLlama backend')
p.add_argument('--output',type=Path,default=Path('p150_tracy_complete'))
p.add_argument('--zip',action='store_true',help='Create a ZIP of the combined source folder')
a=p.parse_args()
src=a.original.expanduser().resolve(); dst=a.output.expanduser().resolve(); overlay=Path(__file__).resolve().parent
needed=['bench.py','metrics.py','tinyllama_stage.py']
missing=[x for x in needed if not (src/x).is_file()]
if missing: sys.exit('Missing original project files: '+', '.join(missing))
if dst.exists(): sys.exit(f'Output already exists, refusing to overwrite: {dst}')
if dst == src or src in dst.parents or dst in src.parents: sys.exit('Output must be outside original project folder')
ignore=shutil.ignore_patterns('.git','__pycache__','*.pyc','venv','venv-tt','.venv','models','results','*.nsys-rep','*.sqlite','*.pt','*.pth','*.safetensors','*.bin','*.gguf')
shutil.copytree(src,dst,ignore=ignore)
for name in ['worker.py','analyze_p150.py','validate_p150.py','plot_p150.py','check_install.py','requirements_analysis.txt']:
 shutil.copy2(overlay/name,dst/name)
(dst/'README_COMBINED.md').write_text('''# Unified P150 Tracy source folder\n\nThis folder combines your existing functional P150 Tracy source with the interval-telemetry update. The original bench.py, metrics.py and TT-NN backend are retained; worker.py is replaced by the interval-monitoring version.\n\n1. Activate your original working Tenstorrent Python environment.\n2. Set TT_METAL_HOME and other required runtime variables as before.\n3. Keep model weights in the original location, or point --model to their location.\n4. Run `python3 check_install.py` and `python3 bench.py --help`.\n5. Run a short benchmark before full-length runs.\n6. Run `python3 -m pip install -r requirements_analysis.txt` for graphing dependencies.\n7. Run `python3 analyze_p150.py --input YOUR_RESULTS_FOLDER --expected-interval-ms 30`.\n\nCaution: Integration has not been verified on physical P150. Original bench.py must supply config keys expected by worker.py. Sensor discovery depends on the original metrics.py. No Jetson comparison is included.\n''')
print('Created:',dst)
if a.zip:
 zpath=dst.with_suffix('.zip')
 with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED) as z:
  for f in dst.rglob('*'):
   if f.is_file(): z.write(f,arcname=str(Path(dst.name)/f.relative_to(dst)))
 print('Created:',zpath)
print('Run: cd',dst,'&& python3 check_install.py')
