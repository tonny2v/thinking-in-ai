"""顺序运行基础课程实验，并保留每条命令的失败状态。"""

import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
env = dict(
    os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", HF_HUB_OFFLINE="1"
)
for name in [
    "tensors", "layout", "autograd", "mlp", "training", "convolution",
    "cnn_resnet", "recurrent", "sequences", "autoencoder", "vae", "gan",
    "gan_diagnostics", "attention", "multihead", "transformer", "transformer_tasks",
]:
    subprocess.run(
        [sys.executable, str(root / (name + ".py"))], env=env, check=True
    )
print("All seventeen foundation lessons passed; no external data or checkpoints.")
