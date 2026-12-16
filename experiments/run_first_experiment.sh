#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CXX=/usr/bin/clang++
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=783 MPLBACKEND=Agg
PYTHON="${FLY_BRAIN_PYTHON:-$HOME/miniforge3/envs/fly-brain-mac/bin/python}"
test -x "$PYTHON"
test "$(uname -m)" = arm64
xcrun --find clang++
mkdir -p experiments/results experiments/logs
rm -f experiments/results/reproduction_success.json
shasum -a 256 -c experiments/data.sha256
"$PYTHON" experiments/preflight.py > experiments/logs/preflight.log 2>&1
"$PYTHON" experiments/brian2_smoke.py > experiments/logs/brian2_smoke.log 2>&1
/usr/bin/time -l "$PYTHON" main.py --brian2-cpu --t_run 0.1 --n_run 1 --run-label mac_smoke --no_log_file > experiments/logs/full_brain_smoke.log 2>&1
"$PYTHON" experiments/summarize_smoke.py > experiments/logs/smoke_summary.log 2>&1
"$PYTHON" -u experiments/determinism_test.py
"$PYTHON" - <<'PY'
import json, hashlib
from datetime import datetime, timezone
from pathlib import Path
r=Path('experiments/results')
required=['environment_and_data.json','brian2_smoke.json','smoke_test_summary.json','A1.parquet','A2.parquet','B.parquet','experiment_comparison.json','per_neuron_comparison.csv','divergence_over_time.csv','activity_comparison.png','divergence.png','seed_audit.json','A1_summary.json','A2_summary.json','B_summary.json']
assert all((r/p).stat().st_size > 0 for p in required)
a=json.loads((r/'experiment_comparison.json').read_text())
assert a['A']['exact_spike_train_equality']
(r/'reproduction_success.json').write_text(json.dumps({'success':True,'completed_at':datetime.now(timezone.utc).isoformat(),'validated_files':required,'sha256':{p:hashlib.sha256((r/p).read_bytes()).hexdigest() for p in required}},indent=2))
print('SUCCESS: full-brain smoke, A1/A2, controlled perturbation, comparisons and plots validated.')
PY
