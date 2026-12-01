#!/usr/bin/env python3
"""Copy interval-analysis overlay into an existing working p150_tracy checkout, backing up collisions."""
import argparse,shutil,sys
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--target',required=True,type=Path,help='Existing p150_tracy folder')
a=p.parse_args()
source=Path(__file__).resolve().parent
target=a.target.expanduser().resolve()
required=('bench.py','metrics.py','tinyllama_stage.py')
missing=[x for x in required if not (target/x).is_file()]
if missing:
 print('REFUSING installation: original P150 runtime files missing:',', '.join(missing));sys.exit(2)
for name in ('worker.py','analyze_p150.py','validate_p150.py','plot_p150.py','check_install.py','requirements_analysis.txt'):
 dst=target/name
 if dst.exists():
  backup=dst.with_suffix(dst.suffix+'.before_interval_update')
  if backup.exists():
   print('REFUSING: backup already exists, move it first:',backup);sys.exit(3)
  shutil.copy2(dst,backup)
  print('BACKUP:',backup)
 shutil.copy2(source/name,dst)
 print('COPIED:',dst)
print('\nNext: cd',target,'&& python3 check_install.py')
