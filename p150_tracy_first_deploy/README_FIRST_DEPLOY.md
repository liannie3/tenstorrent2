# P150 Tracy — first deployment package (interval telemetry + independent validation)

**This package is an overlay, NOT a standalone TT-NN implementation.** It includes every new file needed for the interval monitoring and analysis changes. Your original working `p150_tracy` checkout must supply `bench.py`, `metrics.py`, `tinyllama_stage.py`, its TT-NN decoder/backend modules, any `pipeline.py`/adapters you use, `tracy` setup, model weights, and the device-specific Tenstorrent runtime. These cannot safely be recreated from the available worker alone.

## Package files
- `worker.py`: modified P150 worker, interval host `/proc` and existing TT sensor sampler in every mode.
- `analyze_p150.py`: single-command graphs and terminal validation.
- `validate_p150.py`: CSV quality checks, CV and interval sampling validation.
- `plot_p150.py`: separate P150 figures.
- `check_install.py`: verifies original core files and installed Python packages.
- `install_overlay.py`: installs files into existing checkout and backs up overwritten files.
- `requirements_analysis.txt`: dependencies for plotting and validation only.

## First install on P150 host

1. Upload/extract this ZIP on the P150 Linux host (e.g. into your home folder). Keep the original `p150_tracy` checkout intact.
2. Activate the **existing working** Tenstorrent virtual environment; do not install ordinary pip `torch` over a device-specific build.
3. Run the installer, replacing both paths with your actual folders:

```bash
cd ~/p150_tracy_first_deploy
python3 install_overlay.py --target /path/to/your/existing/p150_tracy
cd /path/to/your/existing/p150_tracy
python3 check_install.py
python3 -m py_compile worker.py analyze_p150.py validate_p150.py plot_p150.py
python3 bench.py --help
```

Install plotting dependencies in a separate analysis venv or on your Windows PC if preferred:

```bash
python3 -m pip install -r requirements_analysis.txt
```

**Do not blindly replace** your TT-NN backend, model weights, `bench.py`, or `metrics.py`. This overlay calls the existing `metrics.sensors`, `metrics.Sampler`, `metrics.energy`, and `metrics.Observer` APIs; compatibility with your actual checkout must be tested. It also requires the existing `bench.py` to pass an `interval_ms` value in the worker configuration.

## Capture

```bash
python3 bench.py --help
```

Your original CLI may support the following, but verify the options in `--help` before running:

```bash
python3 bench.py all --device 0 --model models/tinyllama-chat \
 --question 'What are the benefits of renewable energy?' \
 --warmup 2 --runs 6 --max-new-tokens 128 \
 --interval-ms 100 --results results/p150_interval_01 --bdf 0000:01:00.0
```

Each mode writes `requests.csv`, `stages.csv`, `tokens.csv`, `host_samples.csv`, `sensors.csv`, `answers.json` when it runs successfully. Power/temperature fields depend on what the original sensor discovery can read. Empty or missing sensor readings are reported rather than fabricated.

## Analyze P150 only

```bash
python3 analyze_p150.py --input results/p150_interval_01 --expected-interval-ms 100
```

Or copy the result folders and these three analysis files to Windows and run:

```powershell
python -m pip install -r requirements_analysis.txt
python analyze_p150.py --input results/p150_interval_01 --expected-interval-ms 100
```

This produces terminal CV results, CSV validation reports and PNGs in `results/p150_interval_01/analysis`. No Jetson data is used or compared.

## Important limits
- `check_install.py` verifies presence/importability only; **it cannot verify device access**.
- CPU sampling measures the host computer running P150; host RAM is **not** P150 GDDR6 memory.
- Native device memory remains unmeasured until its TT-NN allocator API is confirmed.
- Tracy profiling remains dependent on the original `bench.py` and profiling environment.
- This code has not been run on physical Blackhole hardware. Start with a short smoke test and inspect the CSV columns and sampling gaps before longer runs.

## Make one complete folder (recommended)

Run this command from the extracted deployment directory. It copies your **existing working P150 project**, then merges the interval-monitoring updates into a **new** folder without modifying the original:

```bash
python3 make_complete_folder.py --original ../p150_tracy --output ../p150_tracy_complete --zip
cd ../p150_tracy_complete
python3 check_install.py
python3 bench.py --help
```

The script excludes model weights, virtual environments, Git history, and large result/profiler files. Continue using your existing model path and environment. The combined ZIP is created locally on the P150 host. This download package cannot contain your original TT-NN backend because those original files were not provided here.
