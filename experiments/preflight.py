"""Validate native execution and the full, original v783 data."""
import hashlib
import json
import platform
import shutil
import subprocess
from pathlib import Path
import brian2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
def command(*args):
    return subprocess.check_output(args, text=True).strip()
def main():
    assert platform.machine() == 'arm64', 'Python must run natively on arm64'
    comp = ROOT/'data/2025_Completeness_783.csv'
    con = ROOT/'data/2025_Connectivity_783.parquet'
    n = pd.read_csv(comp, index_col=0)
    c = pd.read_parquet(con)
    assert n.index.is_unique
    for col in ['Presynaptic_Index', 'Postsynaptic_Index']:
        assert c[col].between(0, len(n)-1).all()
        assert np.equal(c[col], c[col].astype('int64')).all()
    assert np.isfinite(c['Excitatory x Connectivity']).all()
    for prefix in ['Presynaptic', 'Postsynaptic']:
        assert np.array_equal(n.index.to_numpy()[c[prefix+'_Index']], c[prefix+'_ID'])
    result = dict(macOS=command('sw_vers'), architecture=platform.machine(), cpu=command('sysctl','-n','machdep.cpu.brand_string'), ram_bytes=int(command('sysctl','-n','hw.memsize')), cores=int(command('sysctl','-n','hw.ncpu')), free_disk_bytes=shutil.disk_usage(ROOT).free, python=platform.python_version(), python_executable=__import__('sys').executable, brian2=brian2.__version__, compiler=command('clang++','--version'), xcode_path=command('xcode-select','-p'), commit=command('git','-C',str(ROOT),'rev-parse','HEAD'), branch=command('git','-C',str(ROOT),'branch','--show-current'), neurons=len(n), connectivity_rows=len(c), parquet_schema=str(pq.read_schema(con)), files={p.name:dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in [comp,con]})
    (ROOT/'experiments/results/environment_and_data.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
if __name__ == '__main__':
    main()
