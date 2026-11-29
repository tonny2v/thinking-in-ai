"""距离图的能量不变性与力等变性；不训练真实分子势。"""

import torch
from torch import nn


class DistanceEnergy(nn.Module):
    def __init__(self):
        super().__init__()
        self.atom = nn.Embedding(4, 8)
        self.message = nn.Sequential(
            nn.Linear(17, 16), nn.SiLU(), nn.Linear(16, 8)
        )
        self.readout = nn.Linear(8, 1)

    def forward(self, positions, species):
        # 距离不随整体平移/旋转变化；相同规则用于每个原子。
        h = self.atom(species)
        difference = positions[:, :, None] - positions[:, None, :]
        distance = (difference.square().sum(-1, keepdim=True) + 1e-12).sqrt()
        count = positions.size(1)
        left = h[:, :, None].expand(-1, -1, count, -1)
        right = h[:, None, :].expand(-1, count, -1, -1)
        message = self.message(torch.cat([left, right, distance], -1))
        neighbors = ~torch.eye(count, dtype=torch.bool, device=positions.device)
        state = h + (message * neighbors[None, :, :, None]).sum(2)
        return self.readout(state).sum(1).squeeze(-1)


def energy_and_force(model, x, species):
    # 不原地改变调用者的坐标；力是能量对坐标的负梯度。
    positions = x.detach().clone().requires_grad_(True)
    energy = model(positions, species)
    force = -torch.autograd.grad(energy.sum(), positions)[0]
    return energy.detach(), force


def main():
    torch.manual_seed(7)
    model = DistanceEnergy().double().eval()
    x = torch.randn(2, 4, 3, dtype=torch.float64)
    species = torch.tensor([[0, 1, 2, 1], [2, 0, 1, 3]])
    energy, force = energy_and_force(model, x, species)
    rotation = torch.tensor(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=x.dtype
    )
    moved = x @ rotation.T + torch.tensor([2.0, -3.0, 1.0], dtype=x.dtype)
    new_energy, new_force = energy_and_force(model, moved, species)
    torch.testing.assert_close(energy, new_energy)
    torch.testing.assert_close(new_force, force @ rotation.T)
    order = torch.tensor([2, 0, 3, 1])
    permuted_energy, permuted_force = energy_and_force(
        model, x[:, order], species[:, order]
    )
    torch.testing.assert_close(energy, permuted_energy)
    torch.testing.assert_close(permuted_force, force[:, order])
    torch.testing.assert_close(
        force.sum(1), torch.zeros(2, 3, dtype=x.dtype), atol=1e-10, rtol=1e-8
    )
    print(
        "ai4s_molecules PASS: energy rigid-motion/permutation invariance; force equivariance; zero total force (not physical accuracy)"
    )


if __name__ == "__main__":
    main()
