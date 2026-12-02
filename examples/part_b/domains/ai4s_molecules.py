"""检查原子距离图、两条键的夹角与周期晶胞中的能量和力。"""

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


def bond_cosine(first_bond, second_bond):
    # 两个向量都从中心原子指向邻居，且各自长度非零。
    return (first_bond @ second_bond) / (first_bond.norm() * second_bond.norm())


def minimum_image_displacement(displacement, cell_lengths):
    # 正交晶胞：每轴减去最接近的整数倍边长，得到最近周期像。
    return displacement - cell_lengths * torch.round(displacement / cell_lengths)


def periodic_pair_energy(positions, cell_lengths, cutoff=1.5):
    """正交晶胞中每个不同原子对只取最近周期像，只计一次。"""
    if not 0 < cutoff < cell_lengths.min().item() / 2:
        raise ValueError("截断半径必须小于最短晶胞边长的一半，且大于零")
    first, second = torch.triu_indices(
        positions.size(0), positions.size(0), offset=1, device=positions.device
    )
    displacement = minimum_image_displacement(
        positions[second] - positions[first], cell_lengths
    )
    distance = displacement.norm(dim=-1)
    # 在 2/3 截断半径内保留原势，在外侧过渡带将能量与力连续降至零。
    taper_position = (3 * distance / cutoff - 2).clamp(0, 1)
    taper = 1 - taper_position.square() * (3 - 2 * taper_position)
    return ((distance - 0.5).square() * taper).sum()


def check_bond_geometry():
    bond_x = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    bond_y = torch.tensor([0.0, 1.0, 0.0], dtype=bond_x.dtype)
    torch.testing.assert_close(bond_y.norm(), (-bond_x).norm())
    # 两个环境的键长相同，余弦分别对应 90° 和 180°。
    torch.testing.assert_close(bond_cosine(bond_x, bond_y), bond_x.new_tensor(0.0))
    torch.testing.assert_close(bond_cosine(bond_x, -bond_x), bond_x.new_tensor(-1.0))
    # 先把两条单位键相加再取平方长度：|s|² = 2 + 2cosθ，直角得 2，对向得 0。
    pooled_right = bond_x + bond_y
    pooled_straight = bond_x + (-bond_x)
    torch.testing.assert_close(pooled_right @ pooled_right, bond_x.new_tensor(2.0))
    torch.testing.assert_close(pooled_straight @ pooled_straight, bond_x.new_tensor(0.0))


def check_periodic_pair():
    positions = torch.tensor(
        [[0.25, 0.0, 0.0], [3.50, 0.0, 0.0]], dtype=torch.float64, requires_grad=True
    )
    cell_lengths = positions.new_full((3,), 4.0)
    displacement = minimum_image_displacement(positions[1] - positions[0], cell_lengths)
    torch.testing.assert_close(displacement, positions.new_tensor([-0.75, 0.0, 0.0]))

    energy = periodic_pair_energy(positions, cell_lengths)
    force = -torch.autograd.grad(energy, positions)[0]
    torch.testing.assert_close(energy, positions.new_tensor(0.0625))
    torch.testing.assert_close(
        force, positions.new_tensor([[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]])
    )

    # 只换 B 的周期像，能量与对应原子上的力保持相同。
    shifted = positions.detach().clone()
    shifted[1, 0] += cell_lengths[0]
    shifted.requires_grad_(True)
    shifted_energy = periodic_pair_energy(shifted, cell_lengths)
    shifted_force = -torch.autograd.grad(shifted_energy, shifted)[0]
    torch.testing.assert_close(shifted_energy, energy)
    torch.testing.assert_close(shifted_force, force)

    # 分别把 A 向左右挪一小步，用中心差分独立核对 x 分量的符号。
    step = torch.zeros_like(positions)
    step[0, 0] = 1e-5
    energy_right = periodic_pair_energy(positions.detach() + step, cell_lengths)
    energy_left = periodic_pair_energy(positions.detach() - step, cell_lengths)
    torch.testing.assert_close(-(energy_right - energy_left) / (2 * step[0, 0]), force[0, 0])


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
    check_bond_geometry()
    check_periodic_pair()
    print("角度与周期晶胞检查通过。最近像距离 0.75，能量 0.0625，A 的 x 方向力 −0.5。")


if __name__ == "__main__":
    main()
