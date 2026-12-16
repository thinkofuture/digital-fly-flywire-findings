"""DNa02 left/right decision proxy, reusing Experiment 2 complete snapshots.
Existing fly-brain-mac environment only. See exp3/protocol.json for frozen rule.
"""
import initial_state_sensitivity as base
import argparse, ast, json, random, hashlib, pickle
from time import perf_counter
from pathlib import Path
import numpy as np
import pandas as pd
b=base.b
ROOT=base.ROOT
OUT=ROOT/'experiments/results/exp3'
from annotation_loader import load_annotations

historical_annotation_version='v2.1.0'
LEFT=720575940629327659
RIGHT=720575940604737708
DELTAS=[-.1,.1,-.01,.01,-.001,.001,-.0001,.0001]

def notebook_groups():
    cells=json.loads((ROOT/'code/paper-phil-drosophila/example.ipynb').read_text())['cells']
    groups={}
    for cell in cells:
        if cell['cell_type']!='code':continue
        try: tree=ast.parse(''.join(cell['source']))
        except SyntaxError:continue
        for node in tree.body:
            if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
                try: groups[node.targets[0].id]=ast.literal_eval(node.value)
                except (ValueError,TypeError):pass
    groups['P9s']=[groups['P9_left'],groups['P9_right']]
    groups['all_JOs']=sum([v for k,v in groups.items() if k.startswith('JO_')],[])
    return groups

def readout(events, mapping):
    lc=int(np.count_nonzero(events[:,1]==mapping[LEFT]));rc=int(np.count_nonzero(events[:,1]==mapping[RIGHT]))
    diff=lc-rc;total=lc+rc
    choice=('LEFT' if diff>0 else 'RIGHT') if abs(diff)>=2 and abs(diff)>=.05*total else 'UNDECIDED'
    return dict(choice=choice,left_spikes=lc,right_spikes=rc,left_minus_right=diff,normalized_difference=diff/total if total else 0.,decision_time_ms=500.)

class DecisionExperiment(base.Experiment):
    def burn(self):
        t=perf_counter()
        self.net.run(100*b.ms,namespace={})
        self.timing['burn_compile_and_run_seconds']=perf_counter()-t
        self.burn_spikes=int(self.mon.num_spikes)
        self.initial_v=np.asarray(self.neu.v_[:]).copy()*1000
        self.initial_g=np.asarray(self.neu.g_[:]).copy()*1000
        self.probe.active=True
        self.net.store('burnin',filename=str(base.OUT/'brain_snapshot.pkl'))
        self.python_rng=random.getstate()
        (base.OUT/'python_random_snapshot.pkl').write_bytes(pickle.dumps(self.python_rng))
        pd.DataFrame(dict(neuron_index=np.arange(self.n),flywire_id=self.comp.index,burn_spikes=np.bincount(self.mon.i[:],minlength=self.n),v_mV=self.initial_v,not_refractory=np.asarray(self.neu.not_refractory[:]))).to_parquet(base.OUT/'burnin_neurons.parquet',index=False)
        print('Burn-in and complete snapshot saved',flush=True)

def setup(candidate):
    folder=OUT/'pilots'/candidate
    folder.mkdir(parents=True,exist_ok=True);(folder/'spikes').mkdir(exist_ok=True)
    base.OUT=folder
    groups=notebook_groups()
    # Same bilateral P9 command drive as upstream notebook; optional sensory bank.
    parts=candidate.split('_');kind=parts[0];rate=float(parts[1])
    p9_rate=rate if kind=='p9' and rate else 100
    original=base.get_experiment
    base.get_experiment=lambda name:dict(neu_exc=groups['P9s'],stim_rate=p9_rate)
    e=DecisionExperiment()
    base.get_experiment=original
    mapping={int(f):i for i,f in enumerate(e.comp.index)}
    if kind!='p9':
        ids=groups[{'jo':'all_JOs','odor':'Or56a','lc4':'LC_4s','sugar':'sugar_GRNs'}[kind]]
        annotations=load_annotations(historical_annotation_version).set_index('root_id')
        left=sorted(i for i in ids if i in annotations.index and annotations.loc[i,'side']=='left')
        right=sorted(i for i in ids if i in annotations.index and annotations.loc[i,'side']=='right')
        count=min(len(left),len(right))
        assert count>0, 'No annotated bilateral sensory input for this group'
        ids=left[:count]+right[:count]
        missing=[i for i in ids if i not in mapping]
        idx=[mapping[i] for i in ids if i in mapping]
        params=dict(e.params,r_poi=rate*b.Hz)
        extra=base.add_poisson_inputs(e.neu,idx,[],params)
        e.pois.extend(extra);e.net.add(*extra);e.exc.extend(idx)
    else: ids=[];missing=[]
    info=dict(candidate=candidate,p9_ids=groups['P9s'],p9_rate_hz=p9_rate,sensory_ids=ids,sensory_rate_hz=rate,missing_ids=missing)
    (folder/'input.json').write_text(json.dumps(info,indent=2))
    return e,mapping,folder

def pilot(candidate):
    e,mapping,folder=setup(candidate)
    e.burn()
    events,meta=e.continue_run('baseline',restore=False)
    result=dict(**readout(events,mapping),**meta,candidate=candidate)
    (folder/'pilot_summary.json').write_text(json.dumps(result,indent=2))
    print('PILOT RESULT',json.dumps(result),flush=True)

def select_targets(e):
    old=pd.read_csv(ROOT/'experiments/results/exp2/trial_summary.csv',dtype={'flywire_id':str})
    ranked=old.groupby(['neuron_index','flywire_id']).agg(exp2_max_event_mismatches=('event_mismatch_count','max')).reset_index()
    forbidden=set(e.exc)|{e.comp.index.get_loc(LEFT),e.comp.index.get_loc(RIGHT)}
    valid=lambda i:i not in forbidden and e.initial_v[i]<-45.100001
    targets=[]
    for r in ranked.to_dict('records'):
        i=int(r['neuron_index'])
        if valid(i):
            r.update(group='exp2_insensitive' if r['exp2_max_event_mismatches']<=14 else 'exp2_sensitive')
            targets.append(r)
    # Additional targets selected only from unperturbed activity in this input regime.
    # This tests active pathways without selecting neurons by observed choice flips.
    counts=np.bincount(e.baseline[:,1],minlength=e.n)
    used={r['neuron_index'] for r in targets}
    candidates=[i for i in np.lexsort((np.arange(e.n),-counts)) if counts[i]>0 and i not in used and valid(i)]
    for i in candidates[:10]:
        targets.append(dict(neuron_index=int(i),flywire_id=str(e.comp.index[i]),exp2_max_event_mismatches=None,group='current_input_active'))
    for r in targets:
        i=r['neuron_index'];r.update(snapshot_voltage_mV=float(e.initial_v[i]),baseline_target_spikes=int(counts[i]))
    assert len(targets)>=30
    pd.DataFrame(targets).to_csv(OUT/'selected_neurons.csv',index=False)
    return targets

def choice_comparison(e,mapping,events,meta,group):
    row,timeline=e.compare_trial(events,meta,group)
    ac=readout(e.baseline,mapping);pc=readout(events,mapping)
    flip=ac['choice'] in ['LEFT','RIGHT'] and pc['choice'] in ['LEFT','RIGHT'] and ac['choice']!=pc['choice']
    opposite=mapping[RIGHT if ac['choice']=='LEFT' else LEFT]
    unmatched=np.setxor1d(base.event_keys(e.baseline,e.n),base.event_keys(events,e.n),assume_unique=True)
    opp=unmatched[unmatched%e.n==opposite]
    first_opposite=float((opp.min()//e.n)*.1) if len(opp) else None
    i=meta['neuron_index']
    target_delta=int(np.count_nonzero(events[:,1]==i)-np.count_nonzero(e.baseline[:,1]==i)) if i>=0 else None
    row.update(baseline_choice=ac['choice'],perturbed_choice=pc['choice'],choice_flip=bool(flip),choice_changed=ac['choice']!=pc['choice'],decision_time_ms=500.,baseline_left_spikes=ac['left_spikes'],baseline_right_spikes=ac['right_spikes'],perturbed_left_spikes=pc['left_spikes'],perturbed_right_spikes=pc['right_spikes'],baseline_left_minus_right=ac['left_minus_right'],perturbed_left_minus_right=pc['left_minus_right'],first_opposite_pathway_divergence_ms=first_opposite,target_spike_count_difference=target_delta)
    row['delayed_subthreshold_choice_flip']=bool(flip and target_delta==0 and (row['target_first_spike_divergence_ms'] is None or row['target_first_spike_divergence_ms']>=10) and first_opposite is not None and first_opposite>=20)
    for win in timeline:
        lo,hi=round(win['start_ms']/.1),round(win['end_ms']/.1)
        for label,ev in [('baseline',e.baseline),('perturbed',events)]:
            inside=ev[(ev[:,0]>=lo)&(ev[:,0]<hi)]
            for side,key in [('left',LEFT),('right',RIGHT)]:
                win[label+'_'+side+'_spikes']=int(np.count_nonzero(inside[:,1]==mapping[key]))
    return row,timeline

def run(candidate):
    e,mapping,pilot_folder=setup(candidate)
    base.OUT=OUT;(OUT/'spikes').mkdir(exist_ok=True)
    e.burn();e.validate_snapshot()
    baseline=readout(e.baseline,mapping)
    assert min(baseline['left_spikes'],baseline['right_spikes'])>=5
    assert .05<=abs(baseline['normalized_difference'])<=.20 and baseline['choice']!='UNDECIDED'
    targets=select_targets(e)
    protocol=json.loads((OUT/'protocol.json').read_text())
    frozen=dict(protocol_sha256=hashlib.sha256((OUT/'protocol.json').read_bytes()).hexdigest(),input=json.loads((pilot_folder/'input.json').read_text()),baseline=baseline,targets=targets,snapshot_sha256=json.loads((OUT/'snapshot_validation.json').read_text())['snapshot_sha256'],total_perturbation_trials=len(targets)*len(DELTAS))
    (OUT/'frozen_design.json').write_text(json.dumps(frozen,indent=2,allow_nan=False))
    rows=[];noise=[];times=[]
    for seed in protocol['noise_seeds']:
        events,meta=e.continue_run(f'noise_seed_{seed}',noise_seed=seed)
        row,tl=choice_comparison(e,mapping,events,meta,'noise_control');noise.append(row);times.extend(tl)
        pd.DataFrame(noise).to_csv(OUT/'noise_control.csv',index=False)
        print(f'Noise {seed}: {row["baseline_choice"]}->{row["perturbed_choice"]}',flush=True)
    for target in targets:
        for dv in DELTAS:
            label=f'n{target["neuron_index"]}_dv{dv:+g}'
            ev,meta=e.continue_run(label,target=target['neuron_index'],dv=dv)
            row,tl=choice_comparison(e,mapping,ev,meta,target['group'])
            row['exp2_max_event_mismatches']=target['exp2_max_event_mismatches']
            rows.append(row);times.extend(tl)
            pd.DataFrame(rows).to_csv(OUT/'trial_summary.csv',index=False)
            pd.DataFrame(times).to_csv(OUT/'divergence_over_time.csv',index=False)
            print(f'{len(rows)}/{len(targets)*8} {label}: {row["baseline_choice"]}->{row["perturbed_choice"]}; events={row["event_mismatch_count"]}',flush=True)
    pd.DataFrame(rows).query('choice_flip').to_csv(OUT/'choice_flip_cases.csv',index=False)
    (OUT/'run_metadata.json').write_text(json.dumps(dict(success=True,backend='Brian2 Cython CPU runtime, Experiment 2 complete RNG snapshot fix',python=base.sys.version,brian2=b.__version__,neurons=e.n,connections=len(e.syn),timings=e.timing),indent=2))
    analyze()

def verify_outputs():
    t=pd.read_csv(OUT/'trial_summary.csv',dtype={'flywire_id':str})
    noise=pd.read_csv(OUT/'noise_control.csv')
    timeline=pd.read_csv(OUT/'divergence_over_time.csv')
    comp=pd.read_csv(ROOT/'data/2025_Completeness_783.csv',index_col=0)
    mapping={int(f):i for i,f in enumerate(comp.index)}
    baseline=pd.read_parquet(OUT/'spikes/baseline.parquet')
    as_events=lambda df:np.column_stack((np.rint(df.time_ms/.1).astype(np.int64),df.neuron_index))
    original=as_events(baseline);keys=base.event_keys(original,len(comp))
    bc=readout(original,mapping)
    for label in ['snapshot_fork_1','snapshot_fork_2']:
        assert baseline.equals(pd.read_parquet(OUT/'spikes'/f'{label}.parquet'))
    for row in pd.concat([t,noise]).to_dict('records'):
        df=pd.read_parquet(OUT/'spikes'/f'{row["trial_id"]}.parquet')
        assert len(df)==row['perturbed_total_spikes']
        assert np.isfinite(df.time_ms).all() and df.time_ms.between(0,500,inclusive='left').all()
        assert np.array_equal(comp.index.to_numpy()[df.neuron_index],df.flywire_id.to_numpy())
        events=as_events(df);pc=readout(events,mapping)
        assert pc['choice']==row['perturbed_choice'] and bc['choice']==row['baseline_choice']
        assert pc['left_spikes']==row['perturbed_left_spikes'] and pc['right_spikes']==row['perturbed_right_spikes']
        flip={bc['choice'],pc['choice']}=={'LEFT','RIGHT'}
        assert flip==row['choice_flip']
        mismatch=np.setxor1d(keys,base.event_keys(events,len(comp)),assume_unique=True)
        assert len(mismatch)==row['event_mismatch_count']
        bins=timeline[timeline.trial_id==row['trial_id']]
        assert len(bins)==50 and bins.event_mismatches.sum()==len(mismatch)
        assert bins.perturbed_left_spikes.sum()==pc['left_spikes'] and bins.perturbed_right_spikes.sum()==pc['right_spikes']
    frozen=json.loads((OUT/'frozen_design.json').read_text())
    assert hashlib.sha256((OUT/'protocol.json').read_bytes()).hexdigest()==frozen['protocol_sha256']
    assert hashlib.sha256((OUT/'brain_snapshot.pkl').read_bytes()).hexdigest()==frozen['snapshot_sha256']
    result=dict(success=True,trial_parquets_checked=len(t)+len(noise),identical_forks_checked=2,timeline_rows=len(timeline),protocol_and_snapshot_hashes_verified=True,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/'output_verification.json').write_text(json.dumps(result,indent=2))

def analyze():
    verify_outputs()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t=pd.read_csv(OUT/'trial_summary.csv',dtype={'flywire_id':str});n=pd.read_csv(OUT/'noise_control.csv');timeline=pd.read_csv(OUT/'divergence_over_time.csv')
    design=json.loads((OUT/'frozen_design.json').read_text())
    assert len(t)==design['total_perturbation_trials'] and (t.groupby('neuron_index').size()==8).all()
    assert len(n)==20 and t.final_rng_digest.nunique()==1 and not t.direct_threshold_crossing.any()
    assert len(timeline)==50*(len(t)+len(n))
    flips=t[t.choice_flip];ins=t[t.activity_group=='exp2_insensitive']
    flips.to_csv(OUT/'choice_flip_cases.csv',index=False)
    rates=t.groupby(['activity_group','neuron_index','flywire_id']).choice_flip.agg(['sum','count','mean']).reset_index().sort_values(['mean','neuron_index'],ascending=[False,True])
    rates.to_csv(OUT/'neuron_flip_rates.csv',index=False)
    examples=pd.concat([flips.assign(abs_dv=flips.delta_v_mV.abs()).sort_values(['abs_dv','first_divergence_ms']).head(3),flips[flips.delayed_subthreshold_choice_flip].head(2)]).drop_duplicates('trial_id').drop(columns='abs_dv',errors='ignore')
    if not len(examples): examples=t.nlargest(3,'event_mismatch_count').copy()
    examples.to_csv(OUT/'typical_cases.csv',index=False)
    summary=dict(success=True,readout='DNa02 left/right decision proxy (official v783 annotation sides)',baseline=design['baseline'],trial_count=len(t),neuron_count=t.neuron_index.nunique(),flip_count=len(flips),flip_rate=len(flips)/len(t),min_abs_delta_flip_mV=float(flips.delta_v_mV.abs().min()) if len(flips) else None,insensitive_trials=len(ins),insensitive_flips=int(ins.choice_flip.sum()),insensitive_flip_rate=float(ins.choice_flip.mean()),noise_trials=len(n),noise_flips=int(n.choice_flip.sum()),noise_flip_rate=float(n.choice_flip.mean()),undecided_perturbation_trials=int((t.perturbed_choice=='UNDECIDED').sum()),noise_undecided_trials=int((n.perturbed_choice=='UNDECIDED').sum()),delayed_subthreshold_choice_flips=int(t.delayed_subthreshold_choice_flip.sum()),most_sensitive=json.loads(rates[rates['mean']>0].head(5).to_json(orient='records')),typical_cases=json.loads(examples.to_json(orient='records')))
    summary['neural_effect_trials']=int((t.event_mismatch_count>0).sum())
    summary['group_rates']=json.loads(t.groupby('activity_group').choice_flip.agg(['sum','count','mean']).reset_index().to_json(orient='records'))
    strict=t[t.exp2_max_event_mismatches==0]
    summary['strict_zero_exp2_control']=dict(trials=len(strict),flips=int(strict.choice_flip.sum()))
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    fig,ax=plt.subplots(figsize=(8,5))
    for group,g in t.groupby('activity_group'):
        d=g.groupby(g.delta_v_mV.abs()).choice_flip.mean();ax.plot(d.index,d.values,'o-',label=group)
    ax.axhline(n.choice_flip.mean(),ls='--',c='gray',label='Changed-seed controls')
    ax.set(xscale='log',ylim=(-.03,1.03),xlabel='Absolute voltage perturbation (mV)',ylabel='Choice-flip fraction',title='DNa02 decision proxy · signs pooled');ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(OUT/'magnitude_vs_flip_probability.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,5));ax.bar(np.arange(len(rates)),rates['mean'],color=rates.activity_group.map({'exp2_sensitive':'#5394b6','exp2_insensitive':'#aaa','current_input_active':'#d08b43'}))
    ax.scatter(np.arange(len(rates)),rates['mean'],s=18,c='#5394b6',zorder=3)
    ax.set_title(f'{len(rates)} neurons · '+('all 0/8 choice flips' if not len(flips) else '8 voltage conditions per neuron'))
    ax.set_xticks(np.arange(len(rates)),rates.neuron_index,rotation=90,fontsize=7);ax.set(ylim=(-.03,1),xlabel='Neuron index (full FlyWire IDs in neuron_flip_rates.csv)',ylabel='Choice-flip fraction across 8 deltas')
    fig.tight_layout();fig.savefig(OUT/'neuron_vs_flip_probability.png',dpi=160);plt.close(fig)
    # Prefer a LEFT->RIGHT case when one exists, otherwise label actual direction.
    lr=flips[flips.baseline_choice=='LEFT'];case=lr.iloc[0] if len(lr) else examples.iloc[0] if len(examples) else t.iloc[0]
    d=timeline[timeline.trial_id==case.trial_id]
    fig,axes=plt.subplots(2,1,figsize=(9,6),sharex=True)
    for label,ax in zip(['baseline','perturbed'],axes):
        ax.step(d.end_ms,d[label+'_left_spikes'].cumsum(),where='post',label='LEFT DNa02')
        ax.step(d.end_ms,d[label+'_right_spikes'].cumsum(),where='post',label='RIGHT DNa02')
        ax.set(ylabel='Cumulative spikes',title=f'{label}: {case[label+"_choice"]}');ax.legend()
    axes[-1].set_xlabel('Time after snapshot (ms)');fig.suptitle(f'{case.trial_id} · '+('choice flip' if case.choice_flip else 'no flip found'))
    fig.tight_layout();fig.savefig(OUT/'typical_choice_activity.png',dpi=160);plt.close(fig)
    print('FINAL SUMMARY',json.dumps(summary),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--pilot');parser.add_argument('--run');parser.add_argument('--analyze-only',action='store_true');args=parser.parse_args()
    if args.pilot:pilot(args.pilot)
    elif args.run:run(args.run)
    elif args.analyze_only:analyze()
    else:parser.error('Use --pilot CANDIDATE, --run CANDIDATE, or --analyze-only')
