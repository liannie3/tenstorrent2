#!/usr/bin/env python3
"""Run P150 terminal validation and generate PNG figures in one command.

Example:
    python analyze_p150.py --input results/p150_validation_01 --expected-interval-ms 100
"""
import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path, help='Folder containing latency/cpu/device/power subfolders')
    parser.add_argument('--output', type=Path, help='Folder for validation reports and plots (default INPUT/analysis)')
    parser.add_argument('--expected-interval-ms', type=float, default=100)
    parser.add_argument('--cv-limit', type=float, default=5.0)
    parser.add_argument('--discard-first', type=int, default=1)
    parser.add_argument('--min-runs', type=int, default=5)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    out = args.output or args.input / 'analysis'
    shared = ['--input', str(args.input), '--output', str(out)]
    validation = [sys.executable, str(root/'validate_p150.py'), *shared,
                  '--cv-limit', str(args.cv_limit),
                  '--discard-first', str(args.discard_first),
                  '--min-runs', str(args.min_runs),
                  '--expected-interval-ms', str(args.expected_interval_ms)]
    plot = [sys.executable, str(root/'plot_p150.py'), *shared]
    print('\n========== P150 VALIDATION / CV (%) ==========\n', flush=True)
    validate = subprocess.run(validation, check=False)
    print('\n========== P150 GRAPHS ==========\n', flush=True)
    graphs = subprocess.run(plot, check=False)
    print('\nSaved results in:', out)
    if validate.returncode or graphs.returncode:
        print('Some tasks failed. Review messages above for missing files or unsupported formats.')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
