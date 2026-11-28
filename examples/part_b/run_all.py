"""Run offline mechanism checks; exits nonzero on the first failure."""
import os
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
           HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
for name in ['tabular', 'timeseries', 'vision', 'language', 'recommendation', 'multimodal']:
    subprocess.run([sys.executable, str(root / (name + '.py'))], env=env, check=True)
print('All six offline experiments passed. No pretrained checkpoints were evaluated.')
