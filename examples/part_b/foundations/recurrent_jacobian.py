"""测量 ‖∂h_T/∂h_{T-k}‖₂ 随时间距离 k 的变化：tanh RNN（按谱半径缩放）与 PyTorch RNNCell/GRUCell。

图 2.8-2 的数据来源；给出路径参数时把 k=1..59 的全部点写成 JSON 供绘图。
"""

import json
import sys

import torch
from torch import nn

torch.set_num_threads(2)
H, T = 32, 60


def tanh_rnn_norms(rho, seed=0):
    """h_t = tanh(W h_{t-1} + U x_t)，W 缩放到谱半径 rho；返回 k=1..T-1 的谱范数与 ‖W‖₂。"""
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(H, H, generator=g) / H**0.5
    W = W * rho / torch.linalg.eigvals(W).abs().max()
    U = torch.randn(H, 1, generator=g)
    x = 0.1 * torch.randn(T, 1, generator=g)
    hs, h = [], torch.zeros(H)
    for t in range(T):
        h = torch.tanh(W @ h + U @ x[t])
        hs.append(h)
    J, out = torch.eye(H), []
    for k in range(1, T):
        # hs[T-k] 是 h_{T-k+1}；∂h_{T-k+1}/∂h_{T-k} = diag(1-h²) W，从末端往回连乘。
        J = J @ (torch.diag(1 - hs[T - k] ** 2) @ W)
        out.append(torch.linalg.matrix_norm(J, 2).item())
        if k == 5:
            # 手工连乘与 autograd 对照：从 h_{T-5} 重跑最后 5 步求雅可比。
            def last_steps(start):
                state = start
                for t in range(T - 5, T):
                    state = torch.tanh(W @ state + U @ x[t])
                return state

            auto = torch.autograd.functional.jacobian(last_steps, hs[T - 6])
            torch.testing.assert_close(J, auto)
    return out, torch.linalg.matrix_norm(W, 2).item()


def cell_norms(cellcls, seed=0, zbias=None):
    """PyTorch 单元在初始化处的 ‖∂h_T/∂h_{T-k}‖₂；zbias 设置 GRU 更新门偏置（r|z|n 顺序的中段）。"""
    torch.manual_seed(seed)
    cell = cellcls(1, H)
    if zbias is not None:
        with torch.no_grad():
            cell.bias_ih[H : 2 * H] = zbias
            cell.bias_hh[H : 2 * H] = 0
    x = 0.1 * torch.randn(T, 1, 1)
    out = []
    for k in range(1, T):
        h = torch.zeros(1, H)
        with torch.no_grad():
            for t in range(T - k):
                h = cell(x[t], h)

        def f(start, k=k):
            h = start
            for t in range(T - k, T):
                h = cell(x[t], h)
            return h

        J = torch.autograd.functional.jacobian(f, h).reshape(H, H)
        out.append(torch.linalg.matrix_norm(J, 2).item())
    return out


def main():
    """打印关键距离的范数并断言图 2.8-2 依赖的结论；给出路径参数时写出 JSON。"""
    result = {"k": list(range(1, T)), "tanh": {}, "opnorm": {}}
    for rho in (0.5, 0.9, 1.0, 1.5, 3.0):
        result["tanh"][str(rho)], result["opnorm"][str(rho)] = tanh_rnn_norms(rho)
    result["rnncell"] = cell_norms(nn.RNNCell)
    result["grucell"] = cell_norms(nn.GRUCell)
    result["grucell_z3"] = cell_norms(nn.GRUCell, zbias=3.0)
    for name in ("rnncell", "grucell", "grucell_z3"):
        print(name, {k: f"{result[name][k - 1]:.2e}" for k in (1, 5, 10, 20, 40, 59)})
    for rho, v in result["tanh"].items():
        print(
            "rho", rho, "||W||2", f"{result['opnorm'][rho]:.2f}",
            {k: f"{v[k - 1]:.2e}" for k in (1, 5, 10, 20, 40, 59)},
        )
    tanh, opnorm = result["tanh"], result["opnorm"]
    # 左图：谱半径 0.5 指数消失，3.0 爆炸。
    assert tanh["0.5"][-1] < 1e-12 and tanh["3.0"][-1] > 1e6
    # ρ=0.9 时 ‖W‖₂ > 1 仍然消失：大于 1 只是爆炸的必要条件。
    assert opnorm["0.9"] > 1 and tanh["0.9"][-1] < 1e-2
    # 右图：默认初始化的 RNNCell/GRUCell 在 k=20 都已衰减，偏向保留的 GRU 高出两个数量级以上。
    k20 = 19
    assert result["rnncell"][k20] < 1e-2 and result["grucell"][k20] < 1e-2
    assert result["grucell_z3"][k20] > 100 * result["grucell"][k20]
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as fh:
            json.dump(result, fh)
    print(
        "recurrent_jacobian PASS: manual chain = autograd; rho=0.5 vanishes, "
        "rho=3.0 explodes; GRU update-gate bias +3 keeps k=20 gradient"
    )


if __name__ == "__main__":
    main()
