"""Read actual official-run parquet, state arrays, timing and resource log."""
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from determinism_test import ROOT, RESULTS, summary, validate

frame = pd.read_parquet(ROOT/'data/results/mac_smoke/round_01/brian2cpp_t0.1s_n1.parquet')
env = json.loads((RESULTS/'environment_and_data.json').read_text())
validate(frame,env['neurons'],0.1)
comp = pd.read_csv(ROOT/'data/2025_Completeness_783.csv', index_col=0)
assert np.array_equal(frame.flywire_id,comp.index.to_numpy()[frame.neuron_index])
rows = pd.read_csv(ROOT/'data/benchmark-results.csv')
row = rows[(rows.run_label=='mac_smoke') & (rows.t_run==0.1)].iloc[-1]
assert row.status == 'success'
log = (ROOT/'experiments/logs/full_brain_smoke.log').read_text()
match = re.search(r'(\d+)\s+maximum resident set size',log)
state_files = {}
for var in ['v','g']:
    files=list((ROOT/'code/output/results').glob(f'_array_default_neurons_{var}_*'))
    assert len(files)==1,files
    arr=np.fromfile(files[0],dtype=np.float64)
    assert len(arr)==env['neurons'] and np.isfinite(arr).all()
    state_files[var]=dict(size=len(arr),finite=True)
path=ROOT/'data/results/mac_smoke/round_01/brian2cpp_t0.1s_n1.parquet'
result=dict(**summary(frame),duration_s=0.1,parquet=str(path.relative_to(ROOT)),parquet_bytes=path.stat().st_size,schema={k:str(v) for k,v in frame.dtypes.items()},model_load_seconds=float(re.search(r'Data loading:\s+([\d.]+)s',log).group(1)),timing={key:float(row[key]) for key in ['setup_time','build_time','sim_time','total_time']},peak_rss_bytes=int(match.group(1)) if match else None,final_neuron_state=state_files)
(RESULTS/'smoke_test_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
frame.head(10).to_csv(RESULTS/'smoke_spike_preview.csv',index=False)
print(frame.head(10).to_string(index=False))
print(json.dumps(result,indent=2))
