"""参数化转换同时改变误差尺度；不把不同时间加权当同一目标。"""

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
    print(
        "diffusion_flow PASS: epsilon/velocity and x0/epsilon error conversions; time weights matter"
    )


if __name__ == "__main__":
    main()
