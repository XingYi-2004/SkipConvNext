import torch
import torch.nn as nn
from spikingjelly.activation_based import layer

from module.neuron_adapter import make_neuron
from module.temporal_layers import TemporalBatchNorm1d


class TFSEE(nn.Module):
    """
    Time-Frequency Spiking Embedding Extractor.

    输入:
        x: [B, T, F]
           B = batch
           T = time steps
           F = mel bins / input feature dim

    输出:
        x: [T, B, C]
           C = config.n_hidden_neurons

    设计思路:
        1. 先把 Mel 序列看成 2D 频谱图 [B, 1, F, T]
        2. 用轻量 2D Conv 捕获局部时频结构
        3. 多尺度 2D depthwise 分支捕获短/中/长音素模式
        4. 频率维 pooling，压回 [T, B, C]
        5. 再接 TemporalBN + LIF，与原主干接口保持一致
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        in_channels = 1
        hidden_dim = int(getattr(config, "tfsee_stem_dim", config.n_hidden_neurons // 4))
        out_dim = config.n_hidden_neurons

        branch_kernels = getattr(
            config,
            "tfsee_branch_kernels",
            [(3, 3), (5, 5), (7, 3)],
        )
        self.num_branches = len(branch_kernels)

        # 1. 2D stem: [B, 1, F, T] -> [B, hidden_dim, F, T]
        self.stem = nn.Sequential(
            nn.Conv2d(
                in_channels,
                hidden_dim,
                kernel_size=(3, 3),
                stride=(1, 1),
                padding=(1, 1),
                bias=False,
            ),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(inplace=True),
        )

        # 2. Multi-scale depthwise time-frequency conv
        branches = []
        for k_f, k_t in branch_kernels:
            branches.append(
                nn.Sequential(
                    nn.Conv2d(
                        hidden_dim,
                        hidden_dim,
                        kernel_size=(k_f, k_t),
                        stride=(1, 1),
                        padding=(k_f // 2, k_t // 2),
                        groups=hidden_dim,
                        bias=False,
                    ),
                    nn.BatchNorm2d(hidden_dim),
                    nn.SiLU(inplace=True),
                )
            )
        self.branches = nn.ModuleList(branches)

        # 3. Fuse branches: [B, hidden_dim * K, F, T] -> [B, C, F, T]
        self.fuse = nn.Sequential(
            nn.Conv2d(
                hidden_dim * self.num_branches,
                out_dim,
                kernel_size=(1, 1),
                stride=(1, 1),
                padding=(0, 0),
                bias=False,
            ),
            nn.BatchNorm2d(out_dim),
            nn.SiLU(inplace=True),
        )

        # 4. 频率维压缩后接入 SNN 主干
        self.bn = TemporalBatchNorm1d(out_dim)
        self.lif = make_neuron(config, out_dim)

        self.use_dp = getattr(config, "use_dp", False)
        if self.use_dp:
            self.dropout = layer.Dropout(config.dropout_l, step_mode="m")

    def forward(self, x):
        """
        x: [B, T, F]
        return: [T, B, C]
        """

        # [B, T, F] -> [B, 1, F, T]
        x = x.transpose(1, 2).unsqueeze(1)

        # 2D local time-frequency feature extraction
        x = self.stem(x)

        branch_outputs = [branch(x) for branch in self.branches]
        x = torch.cat(branch_outputs, dim=1)
        x = self.fuse(x)

        # frequency pooling: [B, C, F, T] -> [B, C, T]
        x = x.mean(dim=2)

        # [B, C, T] -> [T, B, C]
        x = x.permute(2, 0, 1).contiguous()

        x = self.bn(x)
        x = self.lif(x)

        if self.use_dp:
            x = self.dropout(x)

        return x