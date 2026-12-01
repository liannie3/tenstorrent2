#!/usr/bin/env python3
"""Check required original files and runtime without running a benchmark."""
from pathlib import Path
import importlib.util,sys,os
root=Path(__file__).resolve().parent
required=['bench.py','metrics.py','tinyllama_stage.py','worker.py','analyze_p150.py','validate_p150.py','plot_p150.py']
missing=[name for name in required if not (root/name).is_file()]
for name in required: print(('MISSING' if name in missing else 'OK     '),name)
print('\nOptional dependencies:')
for name in ['torch','transformers','ttnn','tracy','numpy','pandas','matplotlib']:
 try: found=importlib.util.find_spec(name) is not None
 except (ValueError,ImportError): found=False
 print(('OK     ' if found else 'MISSING'),name)
print('\nTT_METAL_HOME:',os.environ.get('TT_METAL_HOME','NOT SET'))
print('P150_CONFIG:',os.environ.get('P150_CONFIG','NOT SET (normal outside worker)'))
if missing:
 print('\nSTOP: Copy missing original model/runtime files from your working p150_tracy checkout.')
 sys.exit(2)
print('\nFile preflight passed. This does not prove TT-NN execution or device access.')
