"""高斯 KL、ELBO 组成，以及两种 GAN 生成器目标的梯度。"""

import torch
from torch.nn import functional as F
from torch.distributions import Normal, kl_divergence


def main():
    torch.manual_seed(7)
    mean = torch.randn(3, 2, requires_grad=True)
    log_variance = torch.zeros(3, 2, requires_grad=True)
    std = (0.5 * log_variance).exp()
    posterior = Normal(mean, std)
    prior = Normal(torch.zeros_like(mean), torch.ones_like(std))
    analytic_kl = 0.5 * (
        mean.square() + log_variance.exp() - 1 - log_variance
    ).sum(-1)
    torch.testing.assert_close(
        analytic_kl, kl_divergence(posterior, prior).sum(-1)
    )
    sample = mean + std * torch.randn_like(mean)
    # 固定观测高斯方差为 1，忽略与参数无关的常数。
    reconstruction_nll = 0.5 * sample.square().sum(-1)
    negative_elbo = (reconstruction_nll + analytic_kl).mean()
    negative_elbo.backward()
    assert mean.grad is not None and log_variance.grad is not None

    fake_logit = torch.tensor(-10.0, requires_grad=True)
    minimax = F.logsigmoid(-fake_logit)
    non_saturating = F.softplus(-fake_logit)
    a = torch.autograd.grad(minimax, fake_logit, retain_graph=True)[0]
    b = torch.autograd.grad(non_saturating, fake_logit)[0]
    assert a.abs() < 0.001 and b.abs() > 0.9
    print(
        "latent_adversarial PASS: analytic KL; reparameterized ELBO; distinct GAN gradient strengths"
    )


if __name__ == "__main__":
    main()
