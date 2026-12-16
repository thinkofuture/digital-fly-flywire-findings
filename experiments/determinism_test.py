"""Full v783 LIF reproducibility and sugar-GRN output-block experiment.

Each condition runs in a fresh Python process and a separate C++ build directory.
On reruns, make reuses unchanged compiled objects; every simulation executes anew.
Upstream model constructors, equations, parameters and silencing are reused.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import resource
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/'experiments/results'
sys.path.insert(0, str(ROOT/'code'))
import brian2 as b
import numpy as np
import pandas as pd
from benchmark import get_experiment, path_comp, path_con
from run_brian2_cuda import default_params, create_network, add_poisson_inputs, silence_neurons

SEED = 783
DURATION = 0.1
DT_MS = 0.1

def save_json(name, obj):
    (RESULTS/name).write_text(json.dumps(obj, indent=2, allow_nan=False))

def validate(df, n, duration):
    assert len(df) and df.neuron_index.nunique() > 0
    assert {'trial','neuron_index','flywire_id','time_ms','exp_name','t'} <= set(df)
    assert not df.isna().any().any()
    assert np.isfinite(df.select_dtypes(include='number')).all().all()
    assert df.time_ms.between(0, duration*1000, inclusive='left').all()
    assert df.neuron_index.between(0,n-1).all()
    assert np.allclose(df.time_ms, df.t*1000, atol=1e-10, rtol=0)

def summary(df):
    top = df.groupby(['neuron_index','flywire_id']).size().sort_values(ascending=False).head(10)
    return dict(total_spikes=len(df), active_neurons=int(df.neuron_index.nunique()), first_spike_ms=float(df.time_ms.min()), last_spike_ms=float(df.time_ms.max()), top_10=[dict(neuron_index=int(i), flywire_id=str(f), spikes=int(v)) for (i,f),v in top.items()])

def run_condition(label):
    assert platform.machine() == 'arm64'
    start = perf_counter()
    b.start_scope()
    b.set_device('cpp_standalone', build_on_run=False)
    b.prefs.codegen.cpp.compiler = 'unix'
    b.prefs.codegen.cpp.extra_compile_args = ['-O3', '-std=c++11']
    b.prefs.devices.cpp_standalone.extra_make_args_unix = ['-j2']
    b.prefs.devices.cpp_standalone.openmp_threads = 0
    b.defaultclock.dt = DT_MS*b.ms
    # Must occur AFTER activating standalone: this queues a C++ RNG seed.
    random.seed(SEED)
    np.random.seed(SEED)
    b.seed(SEED)
    exp = get_experiment('sugar')
    params = dict(default_params)
    params['r_poi'] = exp['stim_rate']*b.Hz
    neu, syn, mon, comp, timing = create_network(path_comp, path_con, params)
    mapping = {int(f):i for i,f in enumerate(comp.index)}
    exc = [mapping[f] for f in exp['neu_exc']]
    pois = add_poisson_inputs(neu, exc, [], params)
    if label == 'B':
        # Upstream silence means OUTPUT synapses only, not membrane clamping.
        silence_neurons(syn, exc)
    net = b.Network(neu, syn, mon, *pois)
    timing['setup_total'] = perf_counter()-start
    t = perf_counter()
    net.run(DURATION*b.second)
    timing['code_generation_prepare'] = perf_counter()-t
    build = ROOT/'experiments'/f'build_{label}'
    t = perf_counter()
    b.device.build(directory=str(build), run=False, with_output=True)
    timing['compile_and_build'] = perf_counter()-t
    print(f'{label}: compiled; starting full-brain simulation', flush=True)
    t = perf_counter()
    b.device.run(with_output=True)
    timing['executable_run'] = perf_counter()-t
    solver_seconds, completed = map(float, (build/'results/last_run_info.txt').read_text().split())
    assert completed == 1.0
    timing['brian_solver_loop_seconds'] = solver_seconds
    idx = np.asarray(mon.i[:],dtype=np.int64)
    time_ms = np.asarray(mon.t[:]/b.ms)
    df = pd.DataFrame(dict(trial=np.zeros(len(idx),dtype=np.int64), neuron_index=idx, flywire_id=comp.index.to_numpy()[idx], time_ms=time_ms, t=time_ms/1000, exp_name=label))
    validate(df, len(comp), DURATION)
    assert np.isfinite(neu.v[:]/b.mV).all() and np.isfinite(neu.g[:]/b.mV).all()
    import pyarrow.parquet as pq
    assert len(syn) == pq.read_metadata(path_con).num_rows
    assert np.isfinite(syn.w[:]/b.mV).all()
    df.to_parquet(RESULTS/f'{label}.parquet',index=False)
    timing['total_wall'] = perf_counter()-start
    meta = dict(label=label, seed=SEED, duration_s=DURATION, dt_ms=DT_MS, neurons=len(comp), connections=len(syn), openmp_threads=0, initial_v_mV=-52, initial_g_mV=0, input='upstream sugar GRNs, 200 Hz, N=1 PoissonInput per target', target_flywire_ids=[str(x) for x in exp['neu_exc']], perturbation='zero all outgoing weights of the 21 sugar GRNs' if label=='B' else None, model_parameters={k:str(v) for k,v in params.items()}, timing=timing, peak_python_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, peak_child_rss_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss, final_state_finite=True, parquet_bytes=(RESULTS/f'{label}.parquet').stat().st_size, **summary(df))
    save_json(f'{label}_summary.json',meta)
    print(json.dumps(meta,indent=2),flush=True)

def ticks(df):
    result=df[['neuron_index','time_ms']].copy()
    result['tick']=np.rint(result.time_ms/DT_MS).astype(np.int64)
    assert np.allclose(result.time_ms, result.tick*DT_MS,rtol=0,atol=1e-9)
    return result.sort_values(['tick','neuron_index']).reset_index(drop=True)

def compare(a, c, n):
    ca=np.bincount(a.neuron_index,minlength=n)
    cc=np.bincount(c.neuron_index,minlength=n)
    union=(ca>0)|(cc>0)
    intersection=(ca>0)&(cc>0)
    ta,tc=ticks(a),ticks(c)
    exact=ta[['neuron_index','tick']].equals(tc[['neuron_index','tick']])
    # Compare event multisets, preserving duplicate events if ever present.
    sa=ta.groupby(['tick','neuron_index']).size()
    sc=tc.groupby(['tick','neuron_index']).size()
    delta=sa.subtract(sc,fill_value=0)
    changed=delta[delta!=0]
    return dict(baseline_spikes=len(a),other_spikes=len(c),spike_count_difference=len(c)-len(a),baseline_active=int((ca>0).sum()),other_active=int((cc>0).sum()),active_neuron_jaccard=float(intersection.sum()/union.sum()),firing_rate_correlation_all_neurons=float(np.corrcoef(ca,cc)[0,1]),firing_rate_correlation_active_union=float(np.corrcoef(ca[union],cc[union])[0,1]),per_neuron_count_equality=bool(np.array_equal(ca,cc)),exact_spike_train_equality=exact,spike_time_tolerance_ms=1e-9,raw_timestamp_equality=bool(exact and np.array_equal(ta.time_ms,tc.time_ms)),first_difference_ms=None if changed.empty else float(changed.index.get_level_values('tick').min()*DT_MS),count_affected_neurons=int(np.count_nonzero(cc-ca)),spike_train_affected_neurons=int(changed.index.get_level_values('neuron_index').nunique()))

def analyze():
    # Known counterexample checks timestamp comparison independently of count equality.
    toy = pd.DataFrame({'neuron_index':[0,1], 'time_ms':[0.1,0.2]})
    moved = pd.DataFrame({'neuron_index':[0,1], 'time_ms':[0.1,0.3]})
    check = compare(toy,moved,3)
    assert check['per_neuron_count_equality'] and not check['exact_spike_train_equality']
    assert check['first_difference_ms'] == 0.2
    n=len(pd.read_csv(path_comp,index_col=0))
    dfs={label:pd.read_parquet(RESULTS/f'{label}.parquet') for label in ['A1','A2','B']}
    for df in dfs.values(): validate(df,n,DURATION)
    a=compare(dfs['A1'],dfs['A2'],n)
    perturb=compare(dfs['A1'],dfs['B'],n)
    comp=pd.read_csv(path_comp,index_col=0)
    counts={label:np.bincount(df.neuron_index,minlength=n) for label,df in dfs.items()}
    diff=counts['B']-counts['A1']
    target_ids=set(get_experiment('sugar')['neu_exc'])
    target_mask=comp.index.isin(target_ids)
    perturb['stimulated_target_spike_trains_identical'] = compare(dfs['A1'][dfs['A1'].flywire_id.isin(target_ids)], dfs['B'][dfs['B'].flywire_id.isin(target_ids)], n)['exact_spike_train_equality']
    assert perturb['stimulated_target_spike_trains_identical']
    perturb['downstream_count_affected_excluding_targets']=int(np.count_nonzero(diff[~target_mask]))
    table=pd.DataFrame(dict(neuron_index=np.arange(n),flywire_id=comp.index,A1_spikes=counts['A1'],A2_spikes=counts['A2'],B_spikes=counts['B'],B_minus_A1=diff,is_stimulated_target=target_mask))
    table.to_csv(RESULTS/'per_neuron_comparison.csv',index=False)
    top=table.iloc[np.argsort(-abs(diff),kind='stable')[:10]].copy()
    top['flywire_id']=top.flywire_id.astype(str)
    perturb['largest_count_differences']=top.to_dict('records')
    edges=np.arange(0, DURATION*1000+10,10)
    rows=[]
    for left,right in zip(edges[:-1],edges[1:]):
        vectors={label:np.bincount(df.loc[(np.rint(df.time_ms/DT_MS)>=round(left/DT_MS))&(np.rint(df.time_ms/DT_MS)<round(right/DT_MS)),'neuron_index'],minlength=n) for label,df in dfs.items()}
        x,y=vectors['A1'],vectors['B']
        rows.append(dict(start_ms=left,end_ms=right,baseline_spikes=int(x.sum()),perturbed_spikes=int(y.sum()),baseline_active=int((x>0).sum()),perturbed_active=int((y>0).sum()),l1_spike_count_divergence=int(abs(x-y).sum()),affected_neurons=int(np.count_nonzero(x-y))))
    timeline=pd.DataFrame(rows)
    timeline.to_csv(RESULTS/'divergence_over_time.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x=(timeline.start_ms+timeline.end_ms)/2
    fig,axes=plt.subplots(2,1,figsize=(8,6),sharex=True)
    for label,prefix in [('Baseline','baseline'),('GRN output blocked','perturbed')]:
        axes[0].plot(x,timeline[prefix+'_spikes'],marker='o',label=label)
        axes[1].plot(x,timeline[prefix+'_active'],marker='o',label=label)
    axes[0].set(ylabel='Spikes / 10 ms',title='FlyWire v783 LIF · same seed 783')
    axes[0].legend()
    axes[1].set(xlabel='Simulation time (ms)',ylabel='Active neurons / 10 ms')
    fig.tight_layout(); fig.savefig(RESULTS/'activity_comparison.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    ax.plot(x,timeline.l1_spike_count_divergence,marker='o')
    ax.set(xlabel='Simulation time (ms)',ylabel='Sum of absolute per-neuron count differences',title='Activity divergence · 10 ms windows')
    fig.tight_layout(); fig.savefig(RESULTS/'divergence.png',dpi=160); plt.close(fig)
    source_a = ROOT/'experiments/build_A1'
    source_b = ROOT/'experiments/build_B'
    source_a2 = ROOT/'experiments/build_A2'
    main_a = (source_a/'main.cpp').read_bytes()
    assert main_a == (source_a2/'main.cpp').read_bytes()
    assert b'.seed(783L + _i)' in main_a
    poisson_files = sorted((source_a/'code_objects').glob('poissoninput*_codeobject.cpp'))
    assert len(poisson_files) == 21
    assert all(p.read_bytes() == (source_b/'code_objects'/p.name).read_bytes() for p in poisson_files)
    save_json('seed_audit.json', dict(python_seed=SEED,numpy_seed=SEED,brian2_seed=SEED,seed_set_after_device_activation=True,cpp_seed_statement='brian::_random_generators[_i].seed(783L + _i)',A1_A2_main_cpp_identical=True,A1_main_sha256=hashlib.sha256(main_a).hexdigest(),A1_B_poisson_code_identical=True,poisson_inputs=len(poisson_files),stimulated_spike_trains_identical=perturb['stimulated_target_spike_trains_identical'],openmp_threads=0,notes='std::random_device initialization is overwritten by the explicit seed before any Poisson draw. Upstream CPU runner and paper model contain no seed() calls or separate custom RNG. No NumPy default_rng is used.'))
    save_json('experiment_comparison.json',dict(A=a,B=perturb,duration_s=DURATION,seed=SEED,divergence_definition='sum_i abs(count_baseline_i - count_perturbed_i) in non-overlapping 10 ms windows'))
    assert a['exact_spike_train_equality'], 'Determinism failed: inspect generated RNG seeding and schedules'
    assert perturb['count_affected_neurons']>0
    print(json.dumps(dict(A=a,B=perturb),indent=2))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--condition',choices=['A1','A2','B'])
    parser.add_argument('--analyze-only',action='store_true')
    args=parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if args.condition:
        run_condition(args.condition)
    else:
        if not args.analyze_only:
            for label in ['A1','A2','B']:
                log=ROOT/'experiments/logs'/f'{label}.log'
                print(f'Running {label}; log: {log}',flush=True)
                with log.open('w') as out:
                    subprocess.run([sys.executable,__file__,'--condition',label],check=True,stdout=out,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONHASHSEED':str(SEED),'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','CXX':'/usr/bin/clang++'})
        analyze()
if __name__=='__main__': main()
