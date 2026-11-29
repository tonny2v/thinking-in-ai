"""运行十一类学习目标的 CPU 数值与梯度实验，不训练大型模型。"""

import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
for name in [
    "objectives",
    "classification",
    "regression",
    "structured",
    "ranking",
    "contrastive",
    "sequence",
    "latent_adversarial",
    "diffusion_flow",
    "policy_preference",
    "multiobjective",
]:
    subprocess.run(
        [sys.executable, str(root / (name + ".py"))], env=env, check=True
    )
print(
    "All eleven objective experiments passed; no pretrained models or empirical performance claims."
)
