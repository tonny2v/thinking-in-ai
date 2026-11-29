"""执行生成、循环深度和具体架构案例的八项 CPU 检查。"""

import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
env = dict(
    os.environ,
    OMP_NUM_THREADS="2",
    MKL_NUM_THREADS="2",
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
)
for name in [
    "unet",
    "diffusion",
    "flow_matching",
    "dit",
    "loop_transformer",
    "llama",
    "qwen",
    "rankmixer",
]:
    subprocess.run(
        [sys.executable, str(root / (name + ".py"))], env=env, check=True
    )
print("All eight architecture experiments passed; no pretrained checkpoints.")
