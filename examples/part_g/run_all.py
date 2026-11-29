"""从日志到随机实验，依次执行第 7 篇的六个例子。"""

from pathlib import Path
import subprocess
import sys


if __name__ == "__main__":
    directory = Path(__file__).resolve().parent
    for name in ("exposure", "splits", "subgroups", "paired", "generation", "experiment"):
        subprocess.run([sys.executable, str(directory / f"{name}.py")], check=True)
    print("第 7 篇的六个实验均已通过。")
