"""图 2.18-4。用原实验直接计算测试集第 1 张图的九个数值矩阵。"""

from pathlib import Path
import sys

import numpy as np
import torch
from matplotlib.image import imsave

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "architectures"))
from unet_ablation import boundary, predict_test_set  # noqa: E402


def plot(results, path):
    x, target, _ = results[0]
    truth = target[0, 0].bool()
    edge = boundary(target)[0, 0]
    # 输入的灰度窗口固定在 [-1.5, 2.5]。阈值判定和误差计数始终用原始张量。
    gray = ((x[0, 0] + 1.5) / 4).clamp(0, 1)
    binary = np.array([[40, 47, 53], [250, 250, 250]], dtype=np.uint8)
    reference = binary[truth.long().numpy()]
    band = reference.copy()
    band[edge.numpy()] = [230, 159, 0]
    inputs = [(gray.numpy()[..., None] * 255).repeat(3, axis=2).astype(np.uint8),
              reference, band]
    predictions, errors = [], []
    for test_x, test_y, prediction in results:
        assert torch.equal(test_x, x) and torch.equal(test_y, target)
        pred = prediction[0, 0].bool()
        fp, fn = pred & ~truth, ~pred & truth
        err = np.full_like(reference, 245)
        err[fp.numpy()] = [213, 94, 0]
        err[fn.numpy()] = [0, 114, 178]
        predictions.append(binary[pred.long().numpy()])
        errors.append(err)
        print(f"FP={fp.sum()} FN={fn.sum()} boundary={((fp | fn) & edge).sum()}")
    cells = np.vstack([np.hstack(row) for row in (inputs, predictions, errors)])
    # 每个像素画成一个方格，网页用 viewBox 取各矩阵，文字与数字留在 HTML。
    imsave(path, cells.repeat(20, axis=0).repeat(20, axis=1))


if __name__ == "__main__":
    torch.set_num_threads(2)
    runs = [predict_test_set(mode, seed=0) for mode in ("full", "no_skip", "no_deep")]
    plot(runs, HERE.parents[2] / "figures/ch45-test-pixels.png")
