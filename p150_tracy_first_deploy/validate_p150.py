#!/usr/bin/env python3
"""Validate existing P150 latency/cpu/device/power CSV results; no accelerator needed.

Run: python validate_p150.py --input results/my_run --cv-limit 5
"""
import argparse,csv,json,math,statistics
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--input',required=True,type=Path)
p.add_argument('--output',type=Path,default=None)
p.add_argument('--cv-limit',type=float,default=5)
p.add_argument('--discard-first',type=int,default=1)
p.add_argument('--min-runs',type=int,default=5)
p.add_argument('--expected-interval-ms',type=float,default=100)
args=p.parse_args()
root=args.input; out=args.output or root/'analysis';out.mkdir(parents=True,exist_ok=True)

def rows(path):
    with path.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def num(v):
    try:
        x=float(v)
        return x if math.isfinite(x) else None
    except (ValueError,TypeError):return None

def locate_modes(root):
    found={}
    for path in root.rglob('requests.csv'):
        rel=path.parent.relative_to(root)
        if len(rel.parts)>4:continue
        mode=rel.parts[-1] if rel.parts else 'single'
        if mode not in ('latency','cpu','device','power'):
            cfg=path.parent/'config.json'
            if cfg.exists():
                try:mode=json.loads(cfg.read_text()).get('mode',mode)
                except (OSError,ValueError):pass
        found.setdefault(mode,[]).append(path.parent)
    return found

modes=locate_modes(root)
if not modes:raise SystemExit(f'No requests.csv found under {root}')
checks=[];summary=[];overall=[]
def check(mode,folder,name,status,detail):
    checks.append(dict(mode=mode,folder=str(folder),check=name,status=status,detail=detail))
    print(f'[{status:4}] {mode:8} {name}: {detail}')

METRICS={
 'request_latency_ms':['pipeline_latency_ms','latency_ms','request_latency_ms','end_to_end_ms','duration_ms'],
 'ttft_ms':['ttft_ms'], 'tpot_ms':['tpot_ms'],
 'throughput_tokens_s':['output_tokens_per_second','throughput_tps','throughput_tokens_s','tokens_per_second','request_tokens_s','decode_tokens_s'],
 'output_tokens':['output_tokens','output_token_count','generated_tokens'],
 'process_cpu_pct':['process_cpu_pct'],
 'system_cpu_pct':['mean_system_cpu_percent'],
 'peak_host_rss_mib':['max_process_rss_mib','process_lifetime_peak_rss_mib'],
 'peak_device_memory_bytes':['peak_device_memory_bytes'],
 'board_energy_j':['board_energy_j'], 'j_per_token':['j_per_token'],
 'tokens_per_j':['tokens_per_j']}

def metric(row,keys):
    for k in keys:
        v=num(row.get(k))
        if v is not None:return v
    return None

for mode,folders in sorted(modes.items()):
    for folder in folders:
        rs=rows(folder/'requests.csv');rs.sort(key=lambda r:num(r.get('request')) or 0)
        label=folder.relative_to(root).as_posix()
        check(mode,label,'requests_present','PASS' if rs else 'FAIL',str(len(rs))+' records')
        if not rs:continue
        keep=rs[args.discard_first:]
        check(mode,label,'repeatability_count','PASS' if len(keep)>=args.min_runs else 'WARN',
              f'{len(keep)} retained; minimum {args.min_runs} (excluded {min(len(rs),args.discard_first)})')
        for m,keys in METRICS.items():
            vals=[metric(r,keys) for r in keep]
            vals=[x for x in vals if x is not None]
            if not vals:continue
            mean=statistics.mean(vals)
            sd=statistics.stdev(vals) if len(vals)>=2 else None
            cv=100*sd/abs(mean) if sd is not None and mean!=0 else None
            status=('PASS' if cv is not None and cv<=args.cv_limit and len(vals)>=args.min_runs
                    else 'FAIL' if cv is not None and cv>args.cv_limit and len(vals)>=args.min_runs else 'WARN')
            summary.append(dict(mode=mode,folder=label,metric=m,n=len(vals),mean=mean,
                                sample_std=sd,cv_percent=cv,status=status))
            if m in ('request_latency_ms','ttft_ms','tpot_ms','throughput_tokens_s'):
                check(mode,label,'CV_'+m,status,f'mean={mean:.4f} sd={sd if sd is not None else "N/A"} CV={cv:.2f}%' if cv is not None else 'Insufficient data')
        # Internal timing/token identity checks.
        timing_fail=0; token_fail=0
        for r in rs:
            total=metric(r,METRICS['request_latency_ms'])
            ttft=metric(r,['ttft_ms']);tpot=metric(r,['tpot_ms']); n=metric(r,METRICS['output_tokens'])
            if total is not None and ttft is not None and (ttft<0 or ttft>total*1.05):timing_fail+=1
            if tpot is not None and tpot<0:timing_fail+=1
            if n is not None and n<0:token_fail+=1
        check(mode,label,'timing_sanity','FAIL' if timing_fail else 'PASS',f'{timing_fail} inconsistent rows')
        check(mode,label,'token_sanity','FAIL' if token_fail else 'PASS',f'{token_fail} inconsistent rows')
        tp=folder/'tokens.csv'
        if tp.exists():
            ts=rows(tp)
            for r in rs:
                request=int(num(r.get('request')) or 0)
                token_count=sum(1 for x in ts if int(num(x.get('request')) or -1)==request)
                declared=metric(r,METRICS['output_tokens'])
                if declared is not None and token_count!=int(declared):token_fail+=1
            check(mode,label,'token_event_count','FAIL' if token_fail else 'PASS',f'{token_fail} mismatch(es)')
        else:check(mode,label,'token_event_count','WARN','tokens.csv missing')
        env=folder/'environment.json'
        if env.exists():
            try:
                e=json.loads(env.read_text()); overall.append((mode,label,e))
                check(mode,label,'environment','PASS' if e.get('dtype') and e.get('metal_commit') else 'WARN',
                      'dtype='+str(e.get('dtype'))+' metal_commit='+str(e.get('metal_commit','missing')[:10]))
            except (OSError,ValueError):check(mode,label,'environment','WARN','invalid JSON')
        else:check(mode,label,'environment','WARN','environment.json missing')
        if True:  # Every mode requests sensor samples, not just 'power'.
            fields=['board_energy_j','j_per_token','tokens_per_j']
            for f in fields:
                good=sum(1 for r in rs if num(r.get(f)) is not None)
                check(mode,label,'available_'+f,'PASS' if good==len(rs) else 'WARN',f'{good}/{len(rs)} requests')
            sen=folder/'sensors.csv'
            if sen.exists():
                ss=rows(sen)
                intervals=[]
                by={}
                for r in ss:
                    i=r.get('request');t=num(r.get('relative_s'))
                    if t is not None:by.setdefault(i,[]).append(t)
                for ar in by.values():
                    ar.sort();intervals.extend(b-a for a,b in zip(ar,ar[1:]) if b>=a)
                if intervals:
                    med=statistics.median(intervals)*1000
                    check(mode,label,'sensor_polling','PASS' if med<=2.5*args.expected_interval_ms else 'WARN',
                          f'median observed {med:.1f} ms vs requested {args.expected_interval_ms:g} ms')
                    max_gap=max(intervals)*1000
                    check(mode,label,'sensor_max_gap','PASS' if max_gap<=2.5*args.expected_interval_ms else 'WARN',
                          f'max observed gap {max_gap:.1f} ms')
                else:check(mode,label,'sensor_polling','WARN','too few timestamped sensor samples')
            else:check(mode,label,'sensor_polling','WARN','sensors.csv missing')
        host=folder/'host_samples.csv'
        if host.exists():
            hh=rows(host)
            check(mode,label,'host_samples','PASS' if len(hh)>=2 else 'WARN',f'{len(hh)} samples')
        else:check(mode,label,'host_samples','WARN','host_samples.csv missing')
        if mode=='device':
            stage_file=folder/'stages.csv'
            check(mode,label,'stage_trace','PASS' if stage_file.exists() and len(rows(stage_file)) else 'WARN',
                  'stage spans saved' if stage_file.exists() and len(rows(stage_file)) else 'No stage spans')
        if mode in ('device','power'):
            valid=sum(1 for r in rs if num(r.get('peak_device_memory_bytes')) is not None)
            check(mode,label,'peak_device_memory','PASS' if valid==len(rs) else 'WARN',
                  f'{valid}/{len(rs)} requests; no verified TT-NN allocator API in current patch')

if overall:
    vals=[(m,l,e.get('model_revision'),e.get('dtype'),e.get('benchmark_settings',{})) for m,l,e in overall]
    dtypes={str(v[3]) for v in vals};qs={str(v[4].get('question')) for v in vals};limits={str(v[4].get('max_new_tokens')) for v in vals}
    check('all','.','configuration_alignment','PASS' if len(qs)<=1 and len(limits)<=1 else 'WARN',
          'prompts='+str(len(qs))+' max-new-tokens='+str(len(limits))+' dtypes='+','.join(dtypes))

def write_csv(name,arr):
    if not arr:return
    fields=list(dict.fromkeys(k for row in arr for k in row))
    with (out/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(arr)
write_csv('validation_summary.csv',summary)
write_csv('validation_checks.csv',checks)
(out/'validation_report.json').write_text(json.dumps(dict(checks=checks,summary=summary),indent=2))
print('\n=== CV SUMMARY (first measured run excluded) ===')
for r in summary:
    cv='N/A' if r['cv_percent'] is None else f"{r['cv_percent']:.2f}%"
    print(f"{r['mode']:8} {r['metric']:26} n={r['n']:2d} mean={r['mean']:12.5f} CV={cv:>8} {r['status']}")
print('\nSaved validation output to',out)
