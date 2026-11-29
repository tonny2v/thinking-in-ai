"""按领域运行经典与现代机制实验；任一子进程失败即停止。"""

import os
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
env = dict(
    os.environ,
    OMP_NUM_THREADS="2",
    MKL_NUM_THREADS="2",
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    TOKENIZERS_PARALLELISM="false",
)
for name in [
    "tabular",
    "timeseries",
    "vision",
    "language",
    "recommendation",
    "multimodal",
]:
    for script in ["classic_" + name, name]:
        subprocess.run(
            [sys.executable, str(root / (script + ".py"))], env=env, check=True
        )
print(
    "All twelve offline experiments passed. No pretrained checkpoints were evaluated."
)
