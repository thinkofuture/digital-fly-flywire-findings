"""Compile and execute a minimal native C++ Brian2 network."""
import json
import platform
from pathlib import Path
import brian2 as b
import numpy as np

ROOT = Path(__file__).resolve().parent
assert platform.machine() == 'arm64', platform.machine()
b.prefs.codegen.cpp.compiler = 'unix'
b.prefs.codegen.cpp.extra_compile_args = ['-O3', '-std=c++11']
b.prefs.devices.cpp_standalone.extra_make_args_unix = ['-j2']
b.prefs.devices.cpp_standalone.openmp_threads = 0
b.set_device('cpp_standalone', directory=str(ROOT / 'build_tiny'), build_on_run=False)
b.seed(783)
n = b.NeuronGroup(2, 'dv/dt = 1/(1*ms) : 1', threshold='v > 1', reset='v = 0', method='euler')
m = b.SpikeMonitor(n)
b.run(5*b.ms)
b.device.build(directory=str(ROOT / 'build_tiny'), compile=True, run=True, with_output=True)
assert len(m.i) > 0 and np.isfinite(m.t[:]/b.ms).all()
result = dict(architecture=platform.machine(), python=platform.python_version(), brian2=b.__version__, total_spikes=len(m.i), time_ms=list(m.t[:]/b.ms), success=True)
(ROOT / 'results' / 'brian2_smoke.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
