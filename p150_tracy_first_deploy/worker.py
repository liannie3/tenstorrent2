"""P150 TinyLlama worker; compatible with original p150_tracy bench.py/metrics.py.

Extends existing CSV capture with request CPU/RAM samples and comparison provenance.
Does NOT change model operations, observer callback contract, Tracy mode or power
source. Original TT-NN files (decoder.py, tinyllama_stage.py, metrics.py) stay as-is.
"""
import importlib
import json
import os
import platform
import resource
import subprocess
import threading
import time
from contextlib import nullcontext
from pathlib import Path

from metrics import Observer, Sampler, energy, sensors, write_csv


def _read_proc():
    """Instantaneous Linux CPU counters; reads may be unavailable on some hosts."""
    d = {"time_s": time.perf_counter()}
    try:
        with open('/proc/stat', encoding='utf-8') as f:
            parts = f.readline().split()
        ticks = [int(x) for x in parts[1:]]
        d['cpu_total_ticks'] = sum(ticks)
        d['cpu_idle_ticks'] = ticks[3] + (ticks[4] if len(ticks) > 4 else 0)
    except (OSError, ValueError, IndexError):
        pass
    try:
        contents = Path(f'/proc/{os.getpid()}/stat').read_text()
        fields = contents.rsplit(')', 1)[1].split()
        # After the process name, utime/stime are indices 11/12.
        d['process_cpu_s'] = (int(fields[11])+int(fields[12]))/os.sysconf('SC_CLK_TCK')
        d['process_threads'] = int(fields[17])
        resident_pages = int(Path(f'/proc/{os.getpid()}/statm').read_text().split()[1])
        d['process_rss_mib'] = resident_pages*os.sysconf('SC_PAGE_SIZE')/2**20
    except (OSError, ValueError, IndexError):
        pass
    try:
        mem = {}
        for line in Path('/proc/meminfo').read_text().splitlines():
            key,_,rest=line.partition(':')
            mem[key] = int(rest.split()[0])*1024
        d['system_ram_used_mib'] = (mem['MemTotal']-mem['MemAvailable'])/2**20
        d['system_ram_available_mib'] = mem['MemAvailable']/2**20
        d['system_swap_used_mib'] = (mem['SwapTotal']-mem['SwapFree'])/2**20
    except (OSError, KeyError, ValueError, IndexError):
        pass
    return d


class HostSampler:
    def __init__(self, interval_s):
        self.interval=max(.02,float(interval_s))
        self.rows=[]
        self._stop=threading.Event()
        self._thread=None
    def __enter__(self):
        self._thread=threading.Thread(target=self._loop,daemon=True,name='P150_host_sampler')
        self._thread.start()
        return self
    def _loop(self):
        while not self._stop.is_set():
            self.rows.append(_read_proc())
            self._stop.wait(self.interval)
    def __exit__(self,*unused):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)


def summarize_host(rows,start,end):
    points=[x for x in rows if start<=x['time_s']<=end]
    out={'host_samples':len(points)}
    for field in ('process_rss_mib','system_ram_used_mib','process_threads','system_swap_used_mib'):
        vals=[r[field] for r in points if field in r]
        out['max_'+field] = max(vals) if vals else None
    cpus=[]; systems=[]
    for a,b in zip(points,points[1:]):
        dt=b['time_s']-a['time_s']
        if dt>0 and 'process_cpu_s' in a and 'process_cpu_s' in b:
            cpus.append(100*(b['process_cpu_s']-a['process_cpu_s'])/dt)
        total=b.get('cpu_total_ticks',0)-a.get('cpu_total_ticks',0)
        idle=b.get('cpu_idle_ticks',0)-a.get('cpu_idle_ticks',0)
        if total>0: systems.append(100*(1-idle/total))
    out['mean_process_cpu_percent_one_core']=sum(cpus)/len(cpus) if cpus else None
    out['mean_system_cpu_percent']=sum(systems)/len(systems) if systems else None
    return out,points


def _model_meta(config):
    cfg_path=Path(config['model'])/'config.json'
    result={}
    if cfg_path.exists():
        try:
            raw=json.loads(cfg_path.read_text())
            for key in ('_name_or_path','model_type','hidden_size','num_hidden_layers','max_position_embeddings','torch_dtype'):
                result[key]=raw.get(key)
        except (OSError,ValueError):
            result['config_read_error']=True
    provenance=Path(config['model'])/'download_provenance.json'
    if provenance.exists():
        try:result['download_provenance']=json.loads(provenance.read_text())
        except (OSError,ValueError):result['download_provenance_read_error']=True
    return result


def run(config, device, tt):
    import torch
    from tinyllama_stage import TinyLlamaStage
    root=Path(config['output'])
    root.mkdir(parents=True,exist_ok=True)
    mode=config['mode']
    llm=TinyLlamaStage(config['model'], device=device, alignment_manifest=config['alignment'])
    pipeline=None
    if config['adapters']:
        from pipeline import AVPipeline
        module,factory=config['adapters'].split(':')
        pipeline=AVPipeline(llm, **getattr(importlib.import_module(module),factory)(llm),
                            rag_query_mode=config['rag_query_mode'],embedding_id=config['embedding_id'])
    def request(observer=None):
        args=dict(max_new_tokens=config['max_new_tokens'],benchmark=observer)
        if pipeline:
            return pipeline.run(config['image'], config['question'], **args).answer
        return llm.answer(config['question'], **args)

    for _ in range(config['warmup']):
        request()
    tt.synchronize_device(device)
    # Sample available board sensors in every mode, as Jetson does with Tegrastats.
    # A missing sensor is explicitly reported; no synthetic device values.
    try:
        paths=sensors(config['bdf'])
    except (OSError, ValueError, KeyError) as exc:
        print(f'WARNING: device sensor discovery failed: {exc}')
        paths={}
    print(f'P150 telemetry: {len(paths)} discovered sensor(s), requested interval={config["interval_ms"]} ms')
    if paths:
        (root/'sensors.json').write_text(json.dumps({k:str(v[0]) for k,v in paths.items()},indent=2))
    mark=None
    if mode=='device':
        from tracy import signpost as mark
    results, stages, tokens, samples, answers, host_samples=[],[],[],[],[],[]
    interval=max(.02,config['interval_ms']/1000)
    for i in range(1,config['runs']+1):
        obs=Observer(mark)
        if mark:mark(header='measured_begin',message=str(i))
        sampler=Sampler(paths,interval) if paths else nullcontext()
        with HostSampler(interval) as host, sampler as sensor:
            cpu_start=time.process_time()
            start=time.perf_counter()
            answer=request(obs)
            tt.synchronize_device(device)
            end=time.perf_counter()
            cpu_used=time.process_time()-cpu_start
        if mark:mark(header='measured_end',message=str(i))
        row=dict(request=i,**obs.timing(start,end),finish_reason=answer.finish_reason,
                 duration_s=end-start,process_cpu_ms=cpu_used*1000,
                 process_cpu_pct=100*cpu_used/(end-start) if end>start else None,
                 process_lifetime_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                 output_token_count=len(obs.tokens),
                 requested_max_new_tokens=config['max_new_tokens'])
        hs,hs_rows=summarize_host(host.rows,start,end)
        row.update(hs)
        host_samples.extend(dict(request=i,relative_s=r['time_s']-start,
                                 **{k:v for k,v in r.items() if k!='time_s'}) for r in hs_rows)
        if paths:
            # Sensor rows are timestamps recorded by the original metrics.Sampler.
            # Energy is estimated only when the underlying sampler returns a value.
            joules,coverage=energy(sensor.rows,start,end,interval)
            row.update(board_energy_j=joules,power_coverage=coverage,
                       board_mean_w=joules/(end-start) if joules is not None and end>start else None,
                       j_per_token=joules/len(obs.tokens) if joules is not None and obs.tokens else None,
                       tokens_per_j=len(obs.tokens)/joules if joules else None)
            for key in ('temp_c','aiclk_mhz','power_w','board_power_w'):
                vals=[r[key] for r in sensor.rows if start<=r['time_s']<=end and r.get(key) is not None]
                row['mean_'+key]=sum(vals)/len(vals) if vals else None
                row['max_'+key]=max(vals,default=None)
            for s in sensor.rows:
                samples.append(dict(request=i,relative_s=s['time_s']-start,
                                    **{k:v for k,v in s.items() if k!='time_s'}))
        else:
            row.update(board_energy_j=None,power_coverage=None,board_mean_w=None,
                       j_per_token=None,tokens_per_j=None)
        row['requested_telemetry_interval_ms']=config['interval_ms']
        row['device_sensor_samples']=sum(1 for s in samples if s['request']==i)
        row['device_sensor_status']='available' if paths and row['device_sensor_samples'] else 'unavailable'
        # No verified cross-version TT-NN allocator API is known here.
        # A missing peak_device_memory_bytes is an explicit validation gap.
        row['peak_device_memory_bytes']=None
        results.append(row)
        stages.extend(dict(request=i,**s) for s in obs.spans)
        tokens.extend(dict(request=i,token_index=j,token_id=t,ready_ms=(stamp-start)*1000)
                      for j,(stamp,t) in enumerate(zip(obs.tokens,answer.token_ids),1))
        answers.append(dict(request=i,text=answer.text,ids=answer.token_ids))
    for name,rows in [('requests',results),('stages',stages),('tokens',tokens),('sensors',samples),('host_samples',host_samples)]:
        write_csv(root/(name+'.csv'),rows)
    (root/'answers.json').write_text(json.dumps(answers,indent=2))
    print(json.dumps(results,indent=2))


def main():
    import ttnn as tt
    import torch
    import transformers
    cfg=json.loads(Path(os.environ['P150_CONFIG']).read_text())
    root=Path(cfg['output']);root.mkdir(parents=True,exist_ok=True)
    git=subprocess.run(['git','-C',os.environ.get('TT_METAL_HOME','.'),'rev-parse','HEAD'],capture_output=True,text=True)
    env=dict(kernel=platform.release(),python=platform.python_version(),torch=str(torch.__version__),
             transformers=transformers.__version__,ttnn_path=tt.__file__,metal_commit=git.stdout.strip(),
             model_revision=_model_meta(cfg),dtype='bfloat16',device_id=cfg['device'],
             telemetry_mode='all_modes_when_sensors_available',host_sample_interval_ms=cfg['interval_ms'],device_sample_interval_ms=cfg['interval_ms'],
             power_boundary='P150 board/device sensor from original metrics.sensors; not system wall power',
             device_memory_status='not_available_from_verified_api',
             benchmark_settings={k:cfg.get(k) for k in ('question','max_new_tokens','warmup','runs','interval_ms','mode','model')})
    (root/'environment.json').write_text(json.dumps(env,indent=2,default=str))
    d=tt.open_device(device_id=cfg['device'])
    try:
        with torch.inference_mode():run(cfg,d,tt)
    finally:
        tt.close_device(d)

if __name__=='__main__':main()
