"""执行 AI4S 和具身智能的三个小型机制实验。"""

import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
env = dict(
    os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", HF_HUB_OFFLINE="1"
)
for name in ["ai4s_molecules", "scientific_fields", "embodied"]:
    subprocess.run(
        [sys.executable, str(root / (name + ".py"))], env=env, check=True
    )
print(
    "All three AI4S/embodied mechanism experiments passed; no pretrained models or hardware actions."
)
