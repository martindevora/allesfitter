"""
Run with the python of an environment where alexfitter has been INSTALLED (not from the checkout): it checks what a user gets.

usage: check_installed.py DATA_DIR [EXPECTED_VERSION]      DATA_DIR holds the crash course (params.csv, settings.csv, Leonardo.csv)
"""
import importlib.metadata as metadata
import importlib.resources as resources
import os
import shutil
import sys
import tempfile
import warnings

import numpy as np

warnings.filterwarnings("ignore")
import alexfitter  # noqa: E402
from alexfitter import config  # noqa: E402

data_dir = sys.argv[1]
root = resources.files("alexfitter")
assert "site-packages" in str(root), f"imported from {root}, not from the installation"
if len(sys.argv) > 2:
    assert metadata.version("alexfitter") == sys.argv[2], (metadata.version("alexfitter"), sys.argv[2])
for name in ("GUI.ipynb", "_static/_logos/logo_circ.png"):
    assert (root / name).is_file(), f"{name} is not in the package"
print("alexfitter", metadata.version("alexfitter"), "installed in", root)

work = tempfile.mkdtemp()
try:
    target = os.path.join(work, "allesfit")
    shutil.copytree(data_dir, target)
    config.init(target, quiet=True)
    basement = config.BASEMENT
    assert basement.ndim == 9, basement.ndim
    theta = np.array([basement.params[key] for key in basement.fitkeys], dtype=float)
    params = alexfitter.update_params(theta)
    time = np.linspace(0.0, 8.5, 4000)
    flux = alexfitter.calculate_model(params, "Leonardo", "flux", xx=time)  # ellc, the compiled part
    depth = 1 - flux.min()
    assert abs(depth - 0.013024) < 5e-5, depth
    print(f"model of the crash course computed with ellc: transit depth {depth:.6f} (validated: 0.013024)")
finally:
    shutil.rmtree(work, ignore_errors=True)
