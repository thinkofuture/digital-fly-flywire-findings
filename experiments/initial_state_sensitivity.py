"""100 ms full-state checkpoint, 30 x 10 voltage perturbations, 500 ms continuation.
Run with the existing fly-brain-mac Python. No installation or model edits.
Uses Brian2 Cython CPU because standalone has no store/restore implementation.
"""
import os
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MPLBACKEND='Agg', CXX='/usr/bin/clang++', CC='/usr/bin/clang')
import argparse
import ctypes
import hashlib
import json
import pickle
import platform
import random
import sys
from pathlib import Path
from time import perf_counter
import resource
import numpy as np
import pandas as pd
import brian2 as b

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'experiments/results/exp2'
sys.path.insert(0,str(ROOT/'code'))
from benchmark import get_experiment, path_comp, path_con
from run_brian2_cuda import default_params, create_network, add_poisson_inputs

SEED=783
BURN_MS=100
FOLLOW_MS=500
DT_MS=0.1
BIN_MS=10
DELTAS=[-1.,1.,-0.1,0.1,-0.01,0.01,-0.001,0.001,-0.0001,0.0001]

def dump(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2,allow_nan=False))

def digest(value):
    return hashlib.sha256(pickle.dumps(value,protocol=5)).hexdigest()

def event_keys(events,n):
    return np.sort(events[:,0]*n+events[:,1])

def event_comparison(a,c,n,target=-1):
    # Brian2 produces at most one spike per neuron/tick. Validate before set diff.
    ka,kc=event_keys(a,n),event_keys(c,n)
    assert len(np.unique(ka))==len(ka) and len(np.unique(kc))==len(kc)
    mismatches=np.setxor1d(ka,kc,assume_unique=True)
    ca=np.bincount(a[:,1],minlength=n)
    cc=np.bincount(c[:,1],minlength=n)
    union=(ca>0)|(cc>0)
    affected=np.unique(mismatches%n)
    own=mismatches[mismatches%n==target]
    downstream=mismatches[mismatches%n!=target]
    corr=lambda x,y: float(np.corrcoef(x,y)[0,1]) if np.std(x)>0 and np.std(y)>0 else None
    first=lambda keys:float((keys.min()//n)*DT_MS) if len(keys) else None
    row=dict(baseline_total_spikes=len(a),perturbed_total_spikes=len(c),total_spike_difference=int(len(c)-len(a)),baseline_active_neurons=int((ca>0).sum()),perturbed_active_neurons=int((cc>0).sum()),active_neuron_jaccard=float(((ca>0)&(cc>0)).sum()/union.sum()) if union.any() else 1.,firing_rate_correlation=corr(ca,cc),firing_rate_correlation_active_union=corr(ca[union],cc[union]),first_divergence_ms=first(mismatches),target_first_spike_divergence_ms=first(own),downstream_first_divergence_ms=first(downstream),event_mismatch_count=len(mismatches),affected_neurons=len(affected),affected_non_target_neurons=int(np.count_nonzero(affected!=target)),per_neuron_count_l1=int(abs(cc-ca).sum()),exact_spike_equality=bool(np.array_equal(ka,kc)))
    rows=[]
    for left in range(0,FOLLOW_MS,BIN_MS):
        lo,hi=round(left/DT_MS),round((left+BIN_MS)/DT_MS)
        av=np.bincount(a[(a[:,0]>=lo)&(a[:,0]<hi),1],minlength=n)
        cv=np.bincount(c[(c[:,0]>=lo)&(c[:,0]<hi),1],minlength=n)
        rows.append(dict(start_ms=left,end_ms=left+BIN_MS,baseline_spikes=int(av.sum()),perturbed_spikes=int(cv.sum()),baseline_active=int((av>0).sum()),perturbed_active=int((cv>0).sum()),spike_count_l1=int(abs(av-cv).sum()),event_mismatches=int(np.count_nonzero((mismatches//n>=lo)&(mismatches//n<hi))),cumulative_event_mismatches=int(np.count_nonzero(mismatches//n<hi))))
    row['last_100ms_event_mismatches']=sum(x['event_mismatches'] for x in rows[-10:])
    row['last_10ms_spike_count_l1']=rows[-1]['spike_count_l1']
    return row,rows

def install_complete_rng_snapshot():
    """Brian2 2.8 runtime snapshots otherwise save raw Cython buffer pointers.

    Save buffer CONTENTS instead; restore into a live allocation, never an old
    pointer. No change to RNG algorithm, seed, generated draws or model code.
    This patch is process-local; installed Brian2 files remain unchanged.
    """
    from brian2.codegen.generators.cython_generator import _BUFFER_SIZE
    assert _BUFFER_SIZE == 20000 and b.__version__ == '2.8.0.4'
    dev=b.get_device()
    original_get=dev.get_random_state
    original_set=dev.set_random_state
    libc=ctypes.CDLL(None)
    libc.malloc.argtypes=[ctypes.c_size_t];libc.malloc.restype=ctypes.c_void_p
    def get_state():
        state=original_get()
        for kind in ['rand','randn']:
            ptr=int(state[kind+'_buffer'][0])
            index=int(state[kind+'_buffer_index'][0])
            # At index=0 the next draw refills; old contents are irrelevant.
            state[kind+'_buffer']=(np.ctypeslib.as_array((ctypes.c_double*_BUFFER_SIZE).from_address(ptr)).copy() if ptr and index else np.empty(0,dtype=np.float64))
        return state
    def set_state(state):
        raw=dict(state)
        for kind in ['rand','randn']:
            values=state[kind+'_buffer']
            current=int(getattr(dev,kind+'_buffer')[0])
            if len(values):
                assert len(values)==_BUFFER_SIZE and values.dtype==np.float64
                if not current:
                    current=libc.malloc(values.nbytes)
                    if not current:raise MemoryError('RNG buffer allocation')
                ctypes.memmove(current,values.ctypes.data,values.nbytes)
            raw[kind+'_buffer']=np.array([current],dtype=np.intp)
        original_set(raw)
    dev.get_random_state=get_state
    dev.set_random_state=set_state

def rng_checkpoint_selfcheck():
    # Exercise >20,000 uniform AND normal draws after a mid-buffer checkpoint.
    b.start_scope(); b.defaultclock.dt=DT_MS*b.ms;b.seed(SEED)
    n=b.NeuronGroup(1,'x : 1\ny : 1',name='rng_check_neuron')
    op=n.run_regularly('x = rand(); y = randn()',name='rng_check_draws')
    m=b.StateMonitor(n,['x','y'],record=True,when='end',name='rng_check_monitor')
    net=b.Network(n,op,m)
    net.run(7.3*b.ms,namespace={});net.store('check')
    snap=pickle.loads(pickle.dumps(net._stored_state['check'],protocol=5))
    net.run(3000*b.ms,namespace={});x=m.x[:].copy();y=m.y[:].copy()
    net._stored_state['check']=snap
    net.restore('check',restore_random_state=True)
    net.run(3000*b.ms,namespace={})
    assert np.array_equal(x,m.x[:]) and np.array_equal(y,m.y[:])
    dump('rng_buffer_selfcheck.json',dict(success=True,uniform_draws_after_snapshot=30000,normal_draws_after_snapshot=30000,checkpoint_serialized_roundtrip=True,exact_equality=True))
    print('RNG buffer checkpoint self-test passed (30,000 uniform and normal draws).',flush=True)

class Experiment:
    def __init__(self):
        assert platform.machine()=='arm64'
        b.set_device('runtime')
        b.start_scope()
        b.prefs.codegen.target='cython'
        b.prefs.codegen.cpp.compiler='unix'
        b.prefs.codegen.cpp.extra_compile_args=['-O3','-std=c++11']
        b.defaultclock.dt=DT_MS*b.ms
        install_complete_rng_snapshot()
        rng_checkpoint_selfcheck()
        b.start_scope()
        random.seed(SEED);np.random.seed(SEED);b.seed(SEED)
        self.params=dict(default_params)
        exp=get_experiment('sugar')
        self.params['r_poi']=exp['stim_rate']*b.Hz
        self.neu,self.syn,self.mon,self.comp,self.timing=create_network(path_comp,path_con,self.params)
        self.n=len(self.comp)
        mapping={int(f):i for i,f in enumerate(self.comp.index)}
        self.exc=[mapping[f] for f in exp['neu_exc']]
        self.pois=add_poisson_inputs(self.neu,self.exc,[],self.params)
        self.reference=None
        self.samples=[]
        self.distances=[]
        # 50 whole-population samples, not all 5,000 timesteps; only baseline kept.
        self.probe=b.NetworkOperation(self.sample,dt=BIN_MS*b.ms,when='start',name='population_probe')
        self.probe.active=False
        self.net=b.Network(self.neu,self.syn,self.mon,*self.pois,self.probe)
        self.burn_spikes=None
        print(f'Initialized full brain: {self.n} neurons, {len(self.syn)} connections',flush=True)

    def sample(self):
        time_ms=float(self.net.t/b.ms)-BURN_MS
        v=np.asarray(self.neu.v_[:])*1000
        g=np.asarray(self.neu.g_[:])*1000
        assert np.isfinite(v).all() and np.isfinite(g).all()
        if self.reference is None:
            self.samples.append((time_ms,v.copy(),g.copy()))
        else:
            pos=len(self.distances)
            tv,bv,bg=self.reference[pos]
            assert abs(tv-time_ms)<1e-7,(tv,time_ms,pos)
            dv=v-bv;dg=g-bg
            self.distances.append(dict(time_ms=round(time_ms,6),voltage_rms_mV=float(np.sqrt(np.mean(dv*dv))),voltage_l2_mV=float(np.linalg.norm(dv)),voltage_max_abs_mV=float(abs(dv).max()),conductance_rms_mV=float(np.sqrt(np.mean(dg*dg))),combined_l2_mV=float(np.sqrt(np.sum(dv*dv)+np.sum(dg*dg))),voltage_changed_neurons=int(np.count_nonzero(abs(dv)>1e-9))))

    def burn(self):
        t=perf_counter()
        self.net.run(BURN_MS*b.ms,namespace={})
        self.timing['burn_compile_and_run_seconds']=perf_counter()-t
        self.burn_spikes=int(self.mon.num_spikes)
        counts=np.bincount(self.mon.i[:],minlength=self.n)
        self.initial_v=np.asarray(self.neu.v_[:]).copy()*1000
        self.initial_g=np.asarray(self.neu.g_[:]).copy()*1000
        self.initial_lastspike=np.asarray(self.neu.lastspike_[:]).copy()*1000
        self.initial_not_refractory=np.asarray(self.neu.not_refractory[:]).copy()
        self.probe.active=True
        # Official snapshot serializes neuron/synapse/monitor/clock/queue and RNG.
        self.net.store('burnin',filename=str(OUT/'brain_snapshot.pkl'))
        self.python_rng=random.getstate()
        with (OUT/'python_random_snapshot.pkl').open('wb') as f: pickle.dump(self.python_rng,f)
        pd.DataFrame(dict(neuron_index=np.arange(self.n),flywire_id=self.comp.index,burn_spikes=counts,v_mV=self.initial_v,g_mV=self.initial_g,lastspike_ms=self.initial_lastspike,not_refractory=self.initial_not_refractory)).to_parquet(OUT/'burnin_neurons.parquet',index=False)
        print(f'Burn-in complete: {self.burn_spikes} spikes; full disk snapshot saved',flush=True)
        # Select only non-input, non-refractory cells with >=1 mV threshold margin.
        eligible=np.flatnonzero((counts>0)&self.initial_not_refractory&(self.initial_v<=-46.000001)&~np.isin(np.arange(self.n),self.exc))
        ranked=eligible[np.lexsort((eligible,counts[eligible]))]
        assert len(ranked)>=30,len(ranked)
        thirds=np.array_split(ranked,3)
        selected=[]
        for group,pool in zip(['low','medium','high'],thirds):
            picks=pool[np.linspace(0,len(pool)-1,10,dtype=int)]
            for i in picks:
                selected.append(dict(neuron_index=int(i),flywire_id=str(self.comp.index[i]),activity_group=group,burn_spikes=int(counts[i]),snapshot_voltage_mV=float(self.initial_v[i]),threshold_margin_mV=float(-45-self.initial_v[i]),snapshot_refractory=False))
        pd.DataFrame(selected).to_csv(OUT/'selected_neurons.csv',index=False)
        self.targets=selected
        return counts

    def restore(self,disk=False):
        if disk:
            self.net.restore('burnin',filename=str(OUT/'brain_snapshot.pkl'),restore_random_state=True)
            self.net.store('burnin')
        else:
            self.net.restore('burnin',restore_random_state=True)
        random.setstate(self.python_rng)
        assert self.net.t==BURN_MS*b.ms
        assert self.mon.num_spikes==self.burn_spikes
        assert np.array_equal(np.asarray(self.neu.v_[:])*1000,self.initial_v)
        assert np.array_equal(np.asarray(self.neu.g_[:])*1000,self.initial_g)

    def continue_run(self,label,target=-1,dv=0.,noise_seed=None,restore=True,disk=False):
        if restore: self.restore(disk)
        before=float(self.neu.v_[target])*1000 if target>=0 else None
        crossed=False
        actual_dv=0.
        if target>=0:
            self.neu.v[target]+=dv*b.mV
            after=float(self.neu.v_[target])*1000
            actual_dv=after-before
            crossed=bool(before<=-45 and after>-45)
            assert not crossed,'Selection should exclude direct threshold crossing'
            assert np.isclose(actual_dv,dv,rtol=0,atol=1e-10)
        if noise_seed is not None:
            random.seed(noise_seed);np.random.seed(noise_seed);b.seed(noise_seed)
        self.samples=[];self.distances=[]
        t=perf_counter()
        self.net.run(FOLLOW_MS*b.ms,namespace={})
        elapsed=perf_counter()-t
        self.sample()  # include endpoint at 600 ms; probe itself samples 100..590
        assert self.net.t== (BURN_MS+FOLLOW_MS)*b.ms
        ni=np.asarray(self.mon.i[self.burn_spikes:],dtype=np.int64)
        raw=np.asarray(self.mon.t[self.burn_spikes:]/b.ms)-BURN_MS
        tick=np.rint(raw/DT_MS).astype(np.int64)
        assert np.allclose(tick*DT_MS,raw,atol=1e-8,rtol=0)
        events=np.column_stack((tick,ni))
        assert ((tick>=0)&(tick<round(FOLLOW_MS/DT_MS))).all()
        pd.DataFrame(dict(neuron_index=ni,flywire_id=self.comp.index.to_numpy()[ni],time_ms=tick*DT_MS)).to_parquet(OUT/'spikes'/f'{label}.parquet',index=False)
        meta=dict(trial_id=label,neuron_index=target,flywire_id=str(self.comp.index[target]) if target>=0 else '',delta_v_mV=dv,actual_delta_v_mV=actual_dv,direct_threshold_crossing=crossed,noise_seed=noise_seed,snapshot_voltage_mV=before,simulation_ms=FOLLOW_MS,runtime_seconds=elapsed,final_rng_digest=digest(b.get_device().get_random_state()))
        return events,meta

    def validate_snapshot(self):
        # First continuation is uninterrupted from live burn-in.
        a,meta=self.continue_run('baseline',restore=False)
        self.reference=self.samples
        assert len(self.reference)==51
        self.baseline=a
        self.baseline_meta=meta
        self.reference_final_v=np.asarray(self.neu.v_[:]).copy()
        self.reference_final_g=np.asarray(self.neu.g_[:]).copy()
        np.savez_compressed(OUT/'baseline_population_samples.npz',time_ms=[x[0] for x in self.reference],v_mV=np.stack([x[1] for x in self.reference]),g_mV=np.stack([x[2] for x in self.reference]))
        checks=[]
        for label,disk in [('snapshot_fork_1',True),('snapshot_fork_2',False)]:
            c,other=self.continue_run(label,disk=disk)
            row,timeline=event_comparison(a,c,self.n)
            assert row['exact_spike_equality']
            assert np.array_equal(self.reference_final_v,np.asarray(self.neu.v_[:]))
            assert np.array_equal(self.reference_final_g,np.asarray(self.neu.g_[:]))
            assert all(x['combined_l2_mV']==0 for x in self.distances)
            assert meta['final_rng_digest']==other['final_rng_digest']
            checks.append(dict(label=label,**row,all_51_population_samples_identical=True,final_rng_identical=True,runtime_seconds=other['runtime_seconds']))
        # Inspect official stored state: pending queue exists and is preserved.
        state=self.net._stored_state['burnin']
        queue=state['default_synapses_pre']['_spikequeue']
        dump('snapshot_validation.json',dict(success=True,backend='Brian2 Cython runtime CPU',burn_in_ms=BURN_MS,continuation_ms=FOLLOW_MS,neurons=self.n,connections=len(self.syn),snapshot_bytes=(OUT/'brain_snapshot.pkl').stat().st_size,snapshot_sha256=hashlib.sha256((OUT/'brain_snapshot.pkl').read_bytes()).hexdigest(),stored_objects=list(state),queue_present=queue is not None,queue_digest=digest(queue),python_rng_saved_separately=True,checks=checks))
        assert queue is not None
        print('SNAPSHOT VERIFIED: disk restore and second fork equal uninterrupted baseline, including 51 population states and final RNG.',flush=True)

    def compare_trial(self,events,meta,group='control'):
        row,timeline=event_comparison(self.baseline,events,self.n,meta['neuron_index'])
        distances=self.distances
        assert len(distances)==51
        final=distances[-1]
        initial_norm=abs(meta['actual_delta_v_mV'])
        assert meta['noise_seed'] is not None or meta['final_rng_digest']==self.baseline_meta['final_rng_digest']
        row.update(meta)
        row.update(activity_group=group,final_voltage_rms_mV=final['voltage_rms_mV'],final_voltage_l2_mV=final['voltage_l2_mV'],final_conductance_rms_mV=final['conductance_rms_mV'],final_combined_l2_mV=final['combined_l2_mV'],peak_combined_l2_mV=max(d['combined_l2_mV'] for d in distances),max_state_amplification=max(d['combined_l2_mV'] for d in distances)/initial_norm if initial_norm else None)
        # Predeclared operational labels. These are finite-window measurements.
        row['marked_divergence']=bool(row['event_mismatch_count']>=max(10,0.01*len(self.baseline)) and row['affected_non_target_neurons']>=10)
        row['activity_recovery_last100ms']=bool(row['event_mismatch_count']>0 and row['last_100ms_event_mismatches']==0)
        row['near_state_recovery']=bool(row['activity_recovery_last100ms'] and final['voltage_max_abs_mV']<1e-6 and final['conductance_rms_mV']<1e-6)
        row['delayed_downstream_case']=bool(row['downstream_first_divergence_ms'] is not None and row['downstream_first_divergence_ms']>=20 and (row['target_first_spike_divergence_ms'] is None or row['target_first_spike_divergence_ms']>=10))
        for j,win in enumerate(timeline):
            win.update(trial_id=meta['trial_id'],delta_v_mV=meta['delta_v_mV'],activity_group=group,**{k:v for k,v in distances[j+1].items() if k!='time_ms'})
        return row,timeline

def analyze():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    trials=pd.read_csv(OUT/'trial_summary.csv',dtype={'flywire_id':str})
    noise=pd.read_csv(OUT/'noise_control.csv')
    timeline=pd.read_csv(OUT/'divergence_over_time.csv')
    assert len(trials)==300 and trials.neuron_index.nunique()==30
    assert trials.trial_id.is_unique and len(noise)==3
    assert (trials.groupby('neuron_index').size()==10).all()
    assert set(trials.delta_v_mV)==set(DELTAS)
    assert not trials.direct_threshold_crossing.any()
    assert (trials.simulation_ms==FOLLOW_MS).all() and (noise.simulation_ms==FOLLOW_MS).all()
    assert trials.final_rng_digest.nunique()==1
    assert len(timeline)==303*50 and (timeline.groupby('trial_id').size()==50).all()
    assert set(timeline.trial_id)==set(trials.trial_id)|set(noise.trial_id)
    # A missing first-divergence time is censored (no event difference by 500 ms).
    effective=trials[trials.event_mismatch_count>0]
    marked=trials[trials.marked_divergence]
    no_effect=trials[trials.exact_spike_equality]
    recovery=trials[trials.activity_recovery_last100ms]
    delayed=trials[trials.delayed_downstream_case]
    strongest=trials.nlargest(1,'event_mismatch_count')
    minimal=marked.loc[marked.delta_v_mV.abs()==marked.delta_v_mV.abs().min()].nlargest(1,'event_mismatch_count') if len(marked) else effective.loc[effective.delta_v_mV.abs()==effective.delta_v_mV.abs().min()].nlargest(1,'event_mismatch_count') if len(effective) else trials.iloc[:0]
    any_min=effective.loc[effective.delta_v_mV.abs()==effective.delta_v_mV.abs().min()].nlargest(1,'event_mismatch_count') if len(effective) else effective
    examples=pd.concat([strongest,minimal,any_min,recovery.nlargest(1,'event_mismatch_count'),delayed.nlargest(1,'event_mismatch_count'),no_effect.iloc[:1]]).drop_duplicates('trial_id')
    examples.to_csv(OUT/'typical_cases.csv',index=False)
    records=lambda df: json.loads(df.to_json(orient='records'))
    dump('summary.json',dict(success=True,trials=len(trials),neurons=int(trials.neuron_index.nunique()),noise_controls=len(noise),snapshot_validation_continuations=3,burn_in_ms=BURN_MS,continuation_ms=FOLLOW_MS,min_abs_delta_any_spike_effect_mV=float(effective.delta_v_mV.abs().min()) if len(effective) else None,min_abs_delta_marked_divergence_mV=float(marked.delta_v_mV.abs().min()) if len(marked) else None,marked_divergence_definition='>=1% baseline spike events (minimum 10) in event symmetric difference AND >=10 affected non-target neurons',marked_divergence_trials=len(marked),spike_no_effect_trials=len(no_effect),activity_recovery_trials=len(recovery),near_state_recovery_trials=int(trials.near_state_recovery.sum()),delayed_downstream_trials=len(delayed),direct_threshold_crossing_trials=int(trials.direct_threshold_crossing.sum()),maximum_sampled_state_amplification=float(trials.max_state_amplification.max()),typical_cases=records(examples),noise_controls_summary=records(noise)))
    fig,axes=plt.subplots(2,1,figsize=(9,7),sharex=True)
    for ident in list(examples.trial_id[:4])+list(noise.trial_id[:1]):
        d=timeline[timeline.trial_id==ident]
        axes[0].plot(d.end_ms,d.cumulative_event_mismatches,label=ident)
        axes[1].plot(d.end_ms,d.voltage_rms_mV,label=ident)
    axes[0].set(ylabel='Cumulative unmatched spike events',title='Same full checkpoint · 500 ms continuation')
    axes[0].legend(fontsize=7)
    axes[1].set(xlabel='Time after snapshot (ms)',ylabel='Population voltage RMS distance (mV)')
    fig.tight_layout();fig.savefig(OUT/'divergence_over_time.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    for group,d in trials.groupby('activity_group'):
        ax.scatter(abs(d.delta_v_mV),d.event_mismatch_count,label=group,alpha=.6,s=18)
    ax.set(xscale='log',yscale='symlog',xlabel='Absolute initial voltage perturbation (mV)',ylabel='Unmatched spike events over 500 ms',title='Both perturbation signs; each point is one trial')
    ax.set_ylim(-0.2, trials.event_mismatch_count.max()*2)
    ax.legend();fig.tight_layout();fig.savefig(OUT/'delta_v_vs_final_divergence.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    for group,d in trials.groupby('activity_group'):
        changed=d[d.first_divergence_ms.notna()]
        ax.scatter(abs(changed.delta_v_mV),changed.first_divergence_ms,label=group,alpha=.65,s=18)
    if len(no_effect):ax.scatter(abs(no_effect.delta_v_mV),np.full(len(no_effect),510),marker='x',c='gray',s=16,label='No divergence by 500 ms (censored)')
    ax.set(xscale='log',xlabel='Absolute initial voltage perturbation (mV)',ylabel='First spike divergence after snapshot (ms)')
    ax.legend(fontsize=8);fig.tight_layout();fig.savefig(OUT/'delta_v_vs_first_divergence.png',dpi=160);plt.close(fig)
    ranked=trials.groupby(['activity_group','flywire_id']).event_mismatch_count.max().reset_index().sort_values(['activity_group','event_mismatch_count'])
    fig,ax=plt.subplots(figsize=(11,5))
    colors=ranked.activity_group.map({'low':'#5695bd','medium':'#e4ab45','high':'#c26465'})
    ax.bar(np.arange(len(ranked)),ranked.event_mismatch_count,color=colors)
    ax.set_xticks(np.arange(len(ranked)),[f'{g}:…{f[-5:]}' for g,f in zip(ranked.activity_group,ranked.flywire_id)],rotation=90,fontsize=7)
    ax.set(ylabel='Maximum unmatched spike events across 10 deltas',title='Per-neuron sensitivity (selection from burn-in activity)')
    fig.tight_layout();fig.savefig(OUT/'neuron_sensitivity.png',dpi=160);plt.close(fig)
    print(json.dumps(json.loads((OUT/'summary.json').read_text()),indent=2),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--analyze-only',action='store_true');p.add_argument('--validate-only',action='store_true');args=p.parse_args()
    OUT.mkdir(exist_ok=True);(OUT/'spikes').mkdir(exist_ok=True)
    if args.analyze_only:analyze();return
    (OUT/'summary.json').unlink(missing_ok=True)
    start=perf_counter()
    # Check comparator catches pure timing shifts even with equal counts.
    known,_=event_comparison(np.array([[1,0],[2,1]]),np.array([[1,0],[3,1]]),3)
    assert known['event_mismatch_count']==2 and known['first_divergence_ms']==.2 and known['per_neuron_count_l1']==0
    ex=Experiment();ex.burn();ex.validate_snapshot()
    if args.validate_only:return
    rows=[];all_time=[];noise=[]
    for seed in [784,785,786]:
        ev,meta=ex.continue_run(f'noise_seed_{seed}',noise_seed=seed)
        row,timeline=ex.compare_trial(ev,meta,'noise_control');noise.append(row);all_time.extend(timeline)
    pd.DataFrame(noise).to_csv(OUT/'noise_control.csv',index=False)
    for k,target in enumerate(ex.targets):
        for j,dv in enumerate(DELTAS):
            label=f'n{target["neuron_index"]}_dv{dv:+g}'
            ev,meta=ex.continue_run(label,target=target['neuron_index'],dv=dv)
            row,timeline=ex.compare_trial(ev,meta,target['activity_group'])
            row['burn_spikes']=target['burn_spikes'];rows.append(row);all_time.extend(timeline)
            pd.DataFrame(rows).to_csv(OUT/'trial_summary.csv',index=False)
            pd.DataFrame(all_time).to_csv(OUT/'divergence_over_time.csv',index=False)
            print(f'{len(rows)}/300 {label}: mismatches={row["event_mismatch_count"]}, first={row["first_divergence_ms"]}, runtime={meta["runtime_seconds"]:.2f}s',flush=True)
    assert len(rows)==300
    dump('run_metadata.json',dict(backend='Brian2 Cython runtime CPU',python=sys.version,brian2=b.__version__,architecture=platform.machine(),seed=SEED,dt_ms=DT_MS,burn_ms=BURN_MS,follow_ms=FOLLOW_MS,selection='30 non-input, non-refractory neurons active during burn-in, threshold margin >=1 mV; 10 evenly rank-spaced selections per activity tercile',deltas_mV=DELTAS,model_parameters={k:str(v) for k,v in ex.params.items()},setup=ex.timing,total_wall_seconds=perf_counter()-start,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    analyze()
if __name__=='__main__':main()
