"""核对扩散与流的误差换算、时间权重和 MeanFlow 训练目标。"""

import torch


def main():
    torch.manual_seed(7)
    clean, noise = torch.randn(4, 3), torch.randn(4, 3)
    time = torch.tensor([0.1, 0.3, 0.6, 0.9])[:, None]
    state = (1 - time) * clean + time * noise
    velocity = noise - clean
    predicted_velocity = velocity + 0.2 * torch.randn_like(velocity)
    predicted_noise = state + (1 - time) * predicted_velocity
    velocity_mse = (predicted_velocity - velocity).square().mean(-1)
    noise_mse = (predicted_noise - noise).square().mean(-1)
    torch.testing.assert_close(
        noise_mse, (1 - time[:, 0]).square() * velocity_mse
    )

    # VP 形式下，用相同预测误差换算 x0 和 epsilon 的平方损失。
    alpha, sigma = 0.8, 0.6
    noisy = alpha * clean + sigma * noise
    estimate = noise + 0.05 * torch.randn_like(noise)
    recovered = (noisy - sigma * estimate) / alpha
    torch.testing.assert_close(
        (recovered - clean).square(),
        (sigma / alpha) ** 2 * (estimate - noise).square(),
        atol=1e-7,
        rtol=1e-4,
    )

    # 同批保留 r=t 和 r<t 两种样本。用一个可手算导数的小函数代替图像网络。
    r = time.clone()
    r[::2] = time[::2] / 2
    w = torch.tensor(0.5, requires_grad=True)

    def u_theta(z, r, t):
        return w * t * z + r

    # 输入按 (z, r, t) 排列。固定 r，让 z 沿条件速度变化，同时推进 t。
    u, du_dt = torch.func.jvp(
        u_theta, (state, r, time),
        (velocity, torch.zeros_like(r), torch.ones_like(time)),
    )
    target = (velocity - (time - r) * du_dt).detach()
    loss = (u - target).square().mean()
    loss.backward()

    # 手算全导数，核对 r=t 时的目标和只经过预测分支的参数梯度。
    torch.testing.assert_close(du_dt, w * (state + time * velocity))
    torch.testing.assert_close(target[1::2], velocity[1::2])
    # 把修正项移到预测侧，残差应保持不变。
    v_pred = u + (time - r) * du_dt.detach()
    torch.testing.assert_close(u - target, v_pred - velocity)
    torch.testing.assert_close(w.grad, (2 * (u - target) * time * state).mean())

    print(
        "diffusion_flow PASS: epsilon/velocity and x0/epsilon error conversions, "
        "MeanFlow JVP, zero interval and stop-gradient"
    )


if __name__ == "__main__":
    main()
