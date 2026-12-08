import torch
import torch.nn as nn
import torch.nn.functional as F


class TriggerAwareScaleRouting(nn.Module):
    """
    Trigger-Aware Multi-Scale Routing.

    输入:
        branches: List[[T, B, C]]
                  K 个分支，每个分支输出 [T, B, C]

    输出:
        out: [T, B, C]

    与原 EnergyAdaptiveScaleRouting 的区别:
        原版: weights = [B, K, C]
        本版: weights = [T, B, K, C]

    这样每个时间步都能根据局部关键词触发强度选择不同尺度分支。
    """

    def __init__(
        self,
        dim,
        num_branches=3,
        reduction=8,
        window_size=5,
        energy_mode="rms",
        topk=0,
    ):
        super().__init__()
        assert window_size % 2 == 1, "window_size 建议使用奇数，例如 3/5/7/9"

        self.dim = dim
        self.num_branches = num_branches
        self.window_size = window_size
        self.energy_mode = energy_mode
        self.topk = topk

        hidden = max(dim // reduction, 32)

        self.fc1 = nn.Linear(dim, hidden, bias=False)
        self.act = nn.SiLU(inplace=True)
        self.fc2 = nn.Linear(hidden, dim * num_branches, bias=False)

    def _smooth_avg(self, x):
        """
        x: [T, B, K, C]
        return: [T, B, K, C]
        """
        T, B, K, C = x.shape

        # [T, B, K, C] -> [B*K*C, 1, T]
        x = x.permute(1, 2, 3, 0).contiguous().view(B * K * C, 1, T)

        x = F.avg_pool1d(
            x,
            kernel_size=self.window_size,
            stride=1,
            padding=self.window_size // 2,
        )

        # [B*K*C, 1, T] -> [T, B, K, C]
        x = x.view(B, K, C, T).permute(3, 0, 1, 2).contiguous()
        return x

    def _smooth_max(self, x):
        """
        x: [T, B, K, C]
        return: [T, B, K, C]
        """
        T, B, K, C = x.shape
        x = x.permute(1, 2, 3, 0).contiguous().view(B * K * C, 1, T)

        x = F.max_pool1d(
            x,
            kernel_size=self.window_size,
            stride=1,
            padding=self.window_size // 2,
        )

        x = x.view(B, K, C, T).permute(3, 0, 1, 2).contiguous()
        return x

    def _local_energy(self, stack):
        """
        stack: [T, B, K, C]
        return: [T, B, K, C]
        """
        if self.energy_mode == "rms":
            energy = stack.square()
            energy = self._smooth_avg(energy)
            energy = torch.sqrt(energy.clamp_min(1e-8))

        elif self.energy_mode == "mean_abs":
            energy = stack.abs()
            energy = self._smooth_avg(energy)

        elif self.energy_mode == "max_abs":
            energy = stack.abs()
            energy = self._smooth_max(energy)

        else:
            raise ValueError(f"Unsupported energy_mode: {self.energy_mode}")

        return energy

    def _apply_topk(self, weights):
        """
        weights: [T, B, K, C]
        """
        if self.topk is None or self.topk <= 0 or self.topk >= self.num_branches:
            return weights

        _, idx = torch.topk(weights, k=self.topk, dim=2)
        mask = torch.zeros_like(weights)
        mask.scatter_(dim=2, index=idx, value=1.0)

        weights = weights * mask
        weights = weights / weights.sum(dim=2, keepdim=True).clamp_min(1e-8)
        return weights

    def forward(self, branches):
        """
        branches: list of [T, B, C]
        """

        # [T, B, K, C]
        stack = torch.stack(branches, dim=2)
        T, B, K, C = stack.shape

        assert K == self.num_branches
        assert C == self.dim

        # local trigger energy: [T, B, K, C]
        local_energy = self._local_energy(stack)

        # branch summary: [T, B, C]
        summary = local_energy.sum(dim=2)

        # temporal dynamic routing
        z = self.act(self.fc1(summary))              # [T, B, hidden]
        weights = self.fc2(z).view(T, B, K, C)       # [T, B, K, C]
        weights = torch.softmax(weights, dim=2)

        weights = self._apply_topk(weights)

        # weighted sum over branches
        out = (stack * weights).sum(dim=2)           # [T, B, C]
        return out