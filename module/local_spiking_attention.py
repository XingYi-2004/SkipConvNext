import torch
import torch.nn as nn
import torch.nn.functional as F
from spikingjelly.activation_based import layer

from module.neuron_adapter import make_neuron
from module.temporal_layers import TemporalBatchNorm1d


class LightweightLocalSpikingAttention(nn.Module):
    """
    Lightweight Local Spiking Attention Branch.

    输入:
        x: [T, B, C]

    输出:
        x: [T, B, C]

    设计:
        - 只做 local window attention
        - 不做 full attention
        - 作为 multi-scale branch 的一个可选分支
    """

    def __init__(self, config, dim, num_heads=4, window_size=9):
        super().__init__()

        assert dim % num_heads == 0
        assert window_size % 2 == 1

        self.config = config
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size
        self.scale = self.head_dim ** -0.5

        self.q = layer.Linear(dim, dim, bias=False, step_mode="m")
        self.k = layer.Linear(dim, dim, bias=False, step_mode="m")
        self.v = layer.Linear(dim, dim, bias=False, step_mode="m")

        self.bn_q = TemporalBatchNorm1d(dim)
        self.bn_k = TemporalBatchNorm1d(dim)
        self.bn_v = TemporalBatchNorm1d(dim)

        self.lif_q = make_neuron(config, dim)
        self.lif_k = make_neuron(config, dim)
        self.lif_v = make_neuron(config, dim)

        self.proj = layer.Linear(dim, dim, bias=False, step_mode="m")
        self.bn_proj = TemporalBatchNorm1d(dim)
        self.lif_proj = make_neuron(config, dim)

        self.dropout = (
            layer.Dropout(config.dropout_l, step_mode="m")
            if getattr(config, "use_dp", False)
            else nn.Identity()
        )

    def _reshape_heads(self, x):
        """
        [T, B, C] -> [B, H, T, D]
        """
        T, B, C = x.shape
        x = x.permute(1, 0, 2).contiguous()
        x = x.view(B, T, self.num_heads, self.head_dim)
        x = x.permute(0, 2, 1, 3).contiguous()
        return x

    def _local_windows(self, x):
        """
        x: [B, H, T, D]
        return: [B, H, T, W, D]
        """
        B, H, T, D = x.shape
        pad = self.window_size // 2

        # [B, H, T, D] -> [B, H, D, T]
        x = x.permute(0, 1, 3, 2).contiguous()

        # pad time dim
        x = F.pad(x, pad=(pad, pad), mode="constant", value=0.0)

        # unfold time: [B, H, D, T, W]
        x = x.unfold(dimension=-1, size=self.window_size, step=1)

        # [B, H, D, T, W] -> [B, H, T, W, D]
        x = x.permute(0, 1, 3, 4, 2).contiguous()
        return x

    def forward(self, x):
        """
        x: [T, B, C]
        """

        identity = x

        q = self.lif_q(self.bn_q(self.q(x)))
        k = self.lif_k(self.bn_k(self.k(x)))
        v = self.lif_v(self.bn_v(self.v(x)))

        q = self._reshape_heads(q)   # [B, H, T, D]
        k = self._reshape_heads(k)   # [B, H, T, D]
        v = self._reshape_heads(v)   # [B, H, T, D]

        k_win = self._local_windows(k)   # [B, H, T, W, D]
        v_win = self._local_windows(v)   # [B, H, T, W, D]

        # local attention
        attn = (q.unsqueeze(-2) * k_win).sum(dim=-1) * self.scale  # [B, H, T, W]
        attn = torch.softmax(attn, dim=-1)

        out = (attn.unsqueeze(-1) * v_win).sum(dim=-2)  # [B, H, T, D]

        # [B, H, T, D] -> [T, B, C]
        B, H, T, D = out.shape
        out = out.permute(2, 0, 1, 3).contiguous().view(T, B, H * D)

        out = self.proj(out)
        out = self.bn_proj(out)
        out = self.lif_proj(out)
        out = self.dropout(out)

        return out + identity