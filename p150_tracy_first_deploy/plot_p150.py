#!/usr/bin/env python3
"""Graph P150 mini-benchmark CSV outputs, analogous to Jetson demo figures.

Usage: python plot_p150.py --input results/p150_01
Requires: pandas matplotlib numpy
"""
import argparse, math
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--input',required=True,type=Path)
p.add_argument('--output',type=Path)
a=p.parse_args()
root=a.input; out=a.output or root/'analysis';out.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'axes.grid':True,'grid.alpha':.2,'figure.figsize':(10,4.5),'font.size':10})

def read(folder,file):
    q=folder/file
    if not q.exists() or q.stat().st_size==0:return pd.DataFrame()
    try:return pd.read_csv(q)
    except (ValueError,pd.errors.EmptyDataError):return pd.DataFrame()

def discover():
    ans={}
    for file in root.rglob('requests.csv'):
        if len(file.relative_to(root).parts)>5:continue
        folder=file.parent
        key=folder.name
        if key not in ('latency','cpu','device','power'):
            import json
            meta=folder/'config.json'
            if meta.exists():
                try:key=json.loads(meta.read_text()).get('mode',key)
                except (ValueError,OSError):pass
        ans[key]=folder
    return ans

folders=discover()
if not folders:raise SystemExit('No requests.csv under '+str(root))

def save(fig,name):
    fig.tight_layout()
    fig.savefig(out/name,dpi=190,bbox_inches='tight')
    plt.close(fig)
    print('Saved',out/name)

def textcol(df,cols):
    return next((k for k in cols if k in df and df[k].notna().any()),None)

def firstcol(df,cols):
    for col in cols:
        if col in df:
            vals=pd.to_numeric(df[col],errors='coerce')
            if vals.notna().any():return col
    return None

def make_bars(df, candidates, name,title,ylabel):
    found=[(label,firstcol(df,keys)) for label,keys in candidates]
    found=[(label,col) for label,col in found if col]
    if not found:print('Skipped',name,'(no relevant columns)');return
    fig,ax=plt.subplots()
    x=pd.to_numeric(df['request'],errors='coerce') if 'request' in df else range(1,len(df)+1)
    for label,col in found:
        y=pd.to_numeric(df[col],errors='coerce')
        ax.plot(x,y,marker='o',label=label)
    ax.set(xlabel='Measured request',ylabel=ylabel,title=title)
    ax.legend()
    save(fig,name)

def line(df,keys,name,title,ylabel='Value'):
    if df.empty:return
    xcol=firstcol(df,['relative_s','elapsed_s','time_s'])
    if not xcol:return
    found=[k for k in keys if k in df and pd.to_numeric(df[k],errors='coerce').notna().any()]
    if not found:return
    fig,ax=plt.subplots()
    if 'request' in df:
        for request,grp in df.groupby('request'):
            x=pd.to_numeric(grp[xcol],errors='coerce')
            for col in found:
                ax.plot(x,pd.to_numeric(grp[col],errors='coerce'),label=f'{col} · request {request}',alpha=.75)
    else:
        for col in found:ax.plot(df[xcol],df[col],label=col)
    ax.set(xlabel='Time relative to request (s)',ylabel=ylabel,title=title)
    if len(ax.lines)<=16:ax.legend(fontsize=8,ncol=2)
    save(fig,name)

for mode,folder in folders.items():
    df=read(folder,'requests.csv')
    if df.empty:continue
    make_bars(df,[('Request latency',['pipeline_latency_ms','latency_ms','request_latency_ms','duration_ms'])],
              f'{mode}_01_request_latency.png',f'{mode.title()} — request latency','ms')
    make_bars(df,[('TTFT',['ttft_ms']),('TPOT',['tpot_ms'])],
              f'{mode}_02_ttft_tpot.png',f'{mode.title()} — TTFT and TPOT','ms')
    make_bars(df,[('Throughput',['output_tokens_per_second','throughput_tps','throughput_tokens_s','tokens_per_second','request_tokens_s'])],
              f'{mode}_03_throughput.png',f'{mode.title()} — output throughput','tokens/s')
    make_bars(df,[('Process CPU',['process_cpu_pct','mean_process_cpu_percent_one_core']),
                  ('System CPU',['mean_system_cpu_percent'])],
              f'{mode}_04_cpu_utilization.png',f'{mode.title()} — host CPU utilization','%')
    make_bars(df,[('Max process RSS',['max_process_rss_mib','process_lifetime_peak_rss_mib']),
                  ('Max system RAM used',['max_system_ram_used_mib'])],
              f'{mode}_05_host_memory.png',f'{mode.title()} — host memory','MiB')
    make_bars(df,[('Energy per request',['board_energy_j'])],
              f'{mode}_06_energy.png',f'{mode.title()} — board energy per request','J')
    make_bars(df,[('Energy per token',['j_per_token'])],
              f'{mode}_06b_energy_per_token.png',f'{mode.title()} — board energy per generated token','J/token')
    make_bars(df,[('Tokens per joule',['tokens_per_j'])],
              f'{mode}_07_tokens_per_joule.png',f'{mode.title()} — energy efficiency','tokens/J')
    # Interval-derived host CPU utilization, matching Jetson-style time-series analysis.
    hs=read(folder,'host_samples.csv')
    if not hs.empty and {'request','relative_s'} <= set(hs.columns):
        fig,ax=plt.subplots()
        has=False
        for req,g in hs.groupby('request'):
            g=g.sort_values('relative_s')
            t=pd.to_numeric(g['relative_s'],errors='coerce')
            if 'process_cpu_s' in g:
                cpu=pd.to_numeric(g['process_cpu_s'],errors='coerce')
                y=100*cpu.diff()/t.diff()
                ax.plot(t,y,label=f'Process · request {req}',alpha=.7)
                has=True
            if {'cpu_total_ticks','cpu_idle_ticks'} <= set(g.columns):
                total=pd.to_numeric(g['cpu_total_ticks'],errors='coerce').diff()
                idle=pd.to_numeric(g['cpu_idle_ticks'],errors='coerce').diff()
                y=100*(1-idle/total.where(total>0))
                ax.plot(t,y,linestyle='--',label=f'System · request {req}',alpha=.65)
                has=True
        if has:
            ax.set(xlabel='Time relative to request (s)',ylabel='CPU utilization (%)',title=f'{mode.title()} — interval CPU activity')
            if len(ax.lines)<=12:ax.legend(fontsize=7,ncol=2)
            save(fig,f'{mode}_04b_cpu_interval.png')
        else:plt.close(fig)
    line(read(folder,'host_samples.csv'),['process_rss_mib','system_ram_used_mib'],
         f'{mode}_08_host_memory_timeline.png',f'{mode.title()} — host memory over time','MiB')
    line(read(folder,'sensors.csv'),['temp_c'],
         f'{mode}_09_device_temperature.png',f'{mode.title()} — device temperature','°C')
    line(read(folder,'sensors.csv'),['power_w','board_power_w'],
         f'{mode}_10_power.png',f'{mode.title()} — sampled board power','W')
    line(read(folder,'sensors.csv'),['aiclk_mhz'],
         f'{mode}_10b_clock.png',f'{mode.title()} — device clock','MHz')
    # Token arrival: normalized to first token; no cross-platform time alignment assumed.
    tokens=read(folder,'tokens.csv')
    if not tokens.empty and {'ready_ms','token_index'} <= set(tokens.columns):
        fig,ax=plt.subplots()
        for req,g in tokens.groupby('request'):
            ax.plot(g['token_index'],g['ready_ms'],marker='.',label=f'Request {req}',alpha=.65)
        ax.set(xlabel='Generated token index',ylabel='Time since request start (ms)',title=f'{mode.title()} — token arrival timeline')
        if tokens.request.nunique()<10:ax.legend()
        save(fig,f'{mode}_11_token_arrivals.png')
    spans=read(folder,'stages.csv')
    if not spans.empty:
        name=textcol(spans,['stage','name','label','span'])
        duration=firstcol(spans,['duration_ms','elapsed_ms','latency_ms','time_ms'])
        if name and duration:
            # Avoid summing ancestor/descendant ranges into end-to-end.
            grouped=spans.assign(value=pd.to_numeric(spans[duration],errors='coerce')).groupby(name).value.mean().dropna().nlargest(20)
            if not grouped.empty:
                fig,ax=plt.subplots(figsize=(10,max(4,len(grouped)*.35)))
                grouped.sort_values().plot.barh(ax=ax)
                ax.set(xlabel='Mean reported stage duration (ms)',title=f'{mode.title()} — reported stages (may overlap)')
                save(fig,f'{mode}_12_stage_durations.png')
            # Build an honest top-level decomposition only if unambiguous stage names supplied.
            # Nested stage sum is NOT assumed equivalent to synchronized end-to-end latency.
            print(f'{mode}: Stage graph shows individual reported ranges; do not sum nested stages as end-to-end time.')


# ==================== OPTIONAL HONEST END-TO-END STAGE SHARE ====================
# Only top-level stage labels are eligible. Exclude transformer block nested ranges
# and the model-hook's duplicate prefill range. Never force stage time to equal E2E.
TOP_LEVEL={
    'prompt_preparation':'Prompt setup', 'tokenization':'Tokenization',
    'input_transfer':'Input transfer', 'embedding_and_input_setup':'Embedding setup',
    'prefill':'Prefill', 'token_selection':'Token selection',
    'decode_step':'Decode', 'output_detokenization':'Detokenization',
    'decode':'Decode'
}
priority=['Prompt setup','Tokenization','Input transfer','Embedding setup',
          'Prefill','Token selection','Decode','Detokenization','Uninstrumented']
for mode,folder in folders.items():
    rs=read(folder,'requests.csv'); sp=read(folder,'stages.csv')
    if rs.empty or sp.empty or 'request' not in sp:continue
    label_col=textcol(sp,['stage','name','label','span'])
    duration_col=firstcol(sp,['duration_ms','elapsed_ms','latency_ms','time_ms'])
    total_col=firstcol(rs,['pipeline_latency_ms','latency_ms','request_latency_ms','end_to_end_ms','duration_ms'])
    if not label_col or not duration_col or not total_col:
        print('Skipped stage percentage for',mode,': missing comparable duration fields');continue
    sp=sp.copy()
    sp['component']=sp[label_col].astype(str).map(TOP_LEVEL)
    sp=sp[sp.component.notna()].copy()
    sp['stage_ms']=pd.to_numeric(sp[duration_col],errors='coerce')
    if sp.empty:continue
    details=[]
    for _,r in rs.iterrows():
        total=pd.to_numeric(pd.Series([r[total_col]]),errors='coerce').iloc[0]
        if pd.isna(total) or total<=0:continue
        s=sp[sp.request==r['request']]
        if s.empty:continue
        components={name:0. for name in priority}
        for component,g in s.groupby('component'):
            times=g.stage_ms.dropna()
            if times.empty:continue
            # 'prefill' can be both a parent span and a model-hook span.
            # Keep longest duration instead of adding duplicates.
            components[component]=float(times.max()) if component=='Prefill' else float(times.sum())
        measured=sum(components.values())
        if measured>total*1.02:
            print(f'Skipped {mode} request {r["request"]}: nested/overlapping spans exceed total request')
            continue
        components['Uninstrumented']=max(0.,float(total)-measured)
        details.append(dict(request=r['request'],total_ms=float(total),**components))
    if not details:continue
    breakdown=pd.DataFrame(details)
    breakdown.to_csv(out/f'{mode}_end_to_end_stage_breakdown.csv',index=False)
    for percentage in (True,False):
        fig,ax=plt.subplots(figsize=(11,max(3.5,len(breakdown)*.6)))
        left=pd.Series(0.,index=breakdown.index)
        for key in priority:
            values=breakdown[key]/breakdown.total_ms*100 if percentage else breakdown[key]
            if values.fillna(0).sum()==0:continue
            ax.barh(breakdown.request.astype(str),values,left=left,label=key)
            left=left+values
        ax.set(xlabel='% of synchronized request' if percentage else 'Duration (ms)',
               ylabel='Measured request',title=f'{mode.title()} — main stage contribution to end-to-end latency')
        ax.legend(fontsize=8,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.16))
        save(fig,f'{mode}_34_stage_percent.png' if percentage else f'{mode}_35_stage_ms.png')

print('\nGraph output:',out)
print('Note: Tenstorrent uses device telemetry, not NVIDIA GR3D/EMC metrics; those plots are not equivalent.')
