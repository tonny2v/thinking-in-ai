"""运行第 6 篇（样本与特征）的十个合成数据 CPU 实验，不下载数据或模型。"""

import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
for name in [
    "distribution_shift",
    "label_noise",
    "sample_weighting",
    "augmentation",
    "dedup_contamination",
    "posttrain_samples",
    "feature_encoding",
    "feature_crosses",
    "feature_leakage",
    "feature_attribution",
]:
    subprocess.run([sys.executable, str(root / (name + ".py"))], env=env, check=True)
print("All ten sample and feature experiments passed; synthetic data only, no empirical performance claims.")
