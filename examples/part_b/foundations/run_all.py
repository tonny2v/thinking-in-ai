"""Run all nine foundation lessons, preserving each command's exit status."""
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', HF_HUB_OFFLINE='1')
for name in ['tensors', 'autograd', 'mlp', 'convolution', 'recurrent', 'autoencoder', 'gan', 'attention', 'transformer']:
    subprocess.run([sys.executable, str(root/(name+'.py'))], env=env, check=True)
print('All nine foundation lessons passed; no external data or checkpoints.')
