"""从通用评测方法到随机实验，依次执行第 8 篇的例子。"""

from pathlib import Path
import subprocess
import sys


if __name__ == "__main__":
    directory = Path(__file__).resolve().parent
    for name in (
        "protocol", "split_design", "metrics", "uncertainty",
        "exposure", "splits", "subgroups", "paired", "generation", "experiment",
    ):
        subprocess.run([sys.executable, str(directory / f"{name}.py")], check=True)
    print("第 8 篇的十个示例均已通过。")
