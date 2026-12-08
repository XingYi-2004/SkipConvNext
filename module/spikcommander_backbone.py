import torch
import torch.nn as nn
from .conv import Transpose,PointwiseConv1d, DepthwiseConv1d, DepthwiseConv2d
from spikingjelly.activation_based.neuron import LIFNode, ParametricLIFNode
from spikingjelly.activation_based import neuron, layer
import math
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from .temporal_layers import TemporalBatchNorm1d

import matplotlib.pyplot as plt
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')


class MSTASA_v_branch(nn.Module):
    """
    MSTASA captures diverse temporal dependencies from multiple perspectives with shared spiking QKV representations.
    NOTE: This is a partial implementation intended for peer review.
    Full code will be released upon paper acceptance.
    """
    def __init__(
        self,
        dim,
        config,
        num_heads: int = 8,
        init_tau: float = 2.0,
        spike_mode: str = "lif",
        attention_window: int = 20,
        layers: int = 0,
    ):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divisible by num_heads {num_heads}."
        self.dim = dim
        self.num_heads = num_heads
        self.config = config
        self.attention_window = attention_window
        self.layers = layers

        # Transpose helpers: [T,B,D] <-> [B,D,T]
        self.trans1 = Transpose(1, 2, 0)
        self.trans2 = Transpose(2, 0, 1)
        self.trans3 = Transpose(2, 0, 1, 3)
        self.local_scale = 1 / math.sqrt((dim // num_heads) * (2 * attention_window + 1))
        if self.config.dataset == "gsc":
            self.global_scale = 1 / math.sqrt((dim // num_heads) * (800 // self.config.hop_length))
        else:
            self.global_scale = 1 / math.sqrt((dim // num_heads) * (1000 // self.config.time_step))
        # Q path
        self.q_conv = nn.Conv1d(config.n_hidden_neurons, config.n_hidden_neurons, kernel_size=1, bias=False)
        self.q_bn = TemporalBatchNorm1d(config.n_hidden_neurons)
        if spike_mode == "lif":
            self.q_lif = LIFNode(
                tau=init_tau, v_threshold=config.v_threshold, v_reset=config.v_reset,
                surrogate_function=config.surrogate_function, detach_reset=config.detach_reset,
                step_mode='m', decay_input=False, store_v_seq=False, backend=config.backend)
        else:
            self.q_lif = ParametricLIFNode(
                init_tau=init_tau, v_threshold=config.v_threshold, v_reset=config.v_reset,
                surrogate_function=config.surrogate_function, detach_reset=config.detach_reset,
                step_mode='m', decay_input=False, store_v_seq=False, backend=config.backend)

        # K path
        self.k_conv = nn.Conv1d(config.n_hidden_neurons, config.n_hidden_neurons, kernel_size=1, bias=False)
        self.k_bn = TemporalBatchNorm1d(config.n_hidden_neurons)
        if spike_mode == "lif":
            self.k_lif = LIFNode(
                tau=init_tau, v_threshold=config.v_threshold, v_reset=config.v_reset,
                surrogate_function=config.surrogate_function, detach_reset=config.detach_reset,
                step_mode='m', decay_input=False, store_v_seq=False, backend=config.backend)
        else:
            self.k_lif = ParametricLIFNode(
                init_tau=init_tau, v_threshold=config.v_threshold, v_reset=config.v_reset,
                surrogate_function=config.surrogate_function, detach_reset=config.detach_reset,
                step_mode='m', decay_input=False, store_v_seq=False, backend=config.backend)

        # V path
        self.v_conv = nn.Conv1d(config.n_hidden_neurons, config.n_hidden_neurons, kernel_size=1, bias=False)
        self.v_bn = TemporalBatchNorm1d(config.n_hidden_neurons)
        if spike_mode == "lif":
            self.v_lif = LIFNode(
                tau=init_tau, v_threshold=config.v_threshold, v_reset=config.v_reset,
                surrogate_function=config.surrogate_function, detach_reset=config.detach_reset,
                step_mode='m', decay_input=False, store_v_seq=False, backend=config.backend)
        else:
            self.v_lif = ParametricLIFNode(
                init_tau=init_tau, v_threshold=config.v_threshold, v_reset=config.v_reset,
                surrogate_function=config.surrogate_function, detach_reset=config.detach_reset,
                step_mode='m', decay_input=False, store_v_seq=False, backend=config.backend)

        # Attention dropout & spiking
        if config.use_dp:
            self.attn_dropout = layer.Dropout(config.dropout_p, step_mode='m')

        if spike_mode == "lif":
            self.attn_lif = LIFNode(
                tau=init_tau, v_threshold=config.v_threshold, v_reset=config.v_reset,
                surrogate_function=config.surrogate_function, detach_reset=config.detach_reset,
                step_mode='m', decay_input=False, store_v_seq=False, backend=config.backend)

            self.global_attn_lif = LIFNode(
                tau=init_tau, v_threshold=config.v_threshold, v_reset=config.v_reset,
                surrogate_function=config.surrogate_function, detach_reset=config.detach_reset,
                step_mode='m', decay_input=False, store_v_seq=False, backend=config.backend)
            self.local_attn_lif = LIFNode(
                tau=init_tau, v_threshold=config.v_threshold, v_reset=config.v_reset,
                surrogate_function=config.surrogate_function, detach_reset=config.detach_reset,
                step_mode='m', decay_input=False, store_v_seq=False, backend=config.backend)

        # Output projection 1
        self.mattn_conv = nn.Conv1d(config.n_hidden_neurons, config.n_hidden_neurons, kernel_size=1, bias=False)
        self.mattn_bn = TemporalBatchNorm1d(dim)
        if config.use_dp:
            self.mattn_dropout = layer.Dropout(config.dropout_p, step_mode='m')
        if spike_mode == "lif":
            self.mattn_lif = LIFNode(
                tau=init_tau, v_threshold=config.v_threshold, v_reset=config.v_reset,
                surrogate_function=config.surrogate_function, detach_reset=config.detach_reset,
                step_mode='m', decay_input=False, store_v_seq=False, backend=config.backend)
        else:
            self.mattn_lif = ParametricLIFNode(
                init_tau=init_tau, v_threshold=config.v_threshold, v_reset=config.v_reset,
                surrogate_function=config.surrogate_function, detach_reset=config.detach_reset,
                step_mode='m', decay_input=False, store_v_seq=False, backend=config.backend)

        # Output projection 2
        self.proj_conv = nn.Conv1d(config.n_hidden_neurons, config.n_hidden_neurons, kernel_size=1, bias=False)
        self.proj_bn = TemporalBatchNorm1d(dim)
        if config.use_dp:
            self.proj_dropout = layer.Dropout(config.dropout_p, step_mode='m')
        if spike_mode == "lif":
            self.proj_lif = LIFNode(
                tau=init_tau, v_threshold=config.v_threshold, v_reset=config.v_reset,
                surrogate_function=config.surrogate_function, detach_reset=config.detach_reset,
                step_mode='m', decay_input=False, store_v_seq=False, backend=config.backend)
        else:
            self.proj_lif = ParametricLIFNode(
                init_tau=init_tau, v_threshold=config.v_threshold, v_reset=config.v_reset,
                surrogate_function=config.surrogate_function, detach_reset=config.detach_reset,
                step_mode='m', decay_input=False, store_v_seq=False, backend=config.backend)

        if self.config.dataset == 'shd':
            self.head_lif = LIFNode(
                tau=init_tau, v_threshold=config.v_threshold, v_reset=config.v_reset,
                surrogate_function=config.surrogate_function, detach_reset=config.detach_reset,
                step_mode='m', decay_input=False, store_v_seq=False, backend=config.backend)

        # V—branch
        if self.config.dataset == 'shd':
            self.dw_kernel = 9  #
        elif self.config.dataset == 'ssc':
            self.dw_kernel = 7  #
        else:
            self.dw_kernel = 9  #
        if self.config.dataset == 'gsc':
            self.v_dw = DepthwiseConv2d(self.num_heads, self.num_heads, kernel_size=(self.dw_kernel, 3),
                                        stride=1,
                                        padding=((self.dw_kernel - 1) // 2, 1),
                                        bias=False)  # config.use_dw_bias
        else:
            self.v_dw = DepthwiseConv2d(self.num_heads, self.num_heads, kernel_size=(self.dw_kernel, 1),
                                        stride=1,
                                        padding=((self.dw_kernel - 1) // 2, 0),
                                        bias=False)  # config.use_dw_bias
        self.v_dw_lif = LIFNode(
            tau=init_tau, v_threshold=config.v_threshold, v_reset=config.v_reset,
            surrogate_function=config.surrogate_function, detach_reset=config.detach_reset,
            step_mode='m', decay_input=False, store_v_seq=False, backend=config.backend)

        self.v_pw = nn.Conv2d(self.num_heads, self.num_heads, kernel_size=(1, 1), stride=1, padding=0,
                              bias=False)


    def forward(self, x, attention_mask=None):
        """
        x: [T, B, N], attention_mask: [B, T] (bool) where True = attend, False = mask
        """

        T, B, N = x.shape
        if self.config.dataset == 'shd':
            x = self.head_lif(x)

        # prepare Q/K/V inputs
        x_qkv = self.trans1(x)  # [B, N, T]

        # Q
        q_out = self.q_conv(x_qkv)
        q_out = self.trans2(q_out)  # [T, B, N]
        q_out = self.q_bn(q_out)
        q = self.q_lif(q_out)  # [T, B, N]

        q = q.reshape(T, B, self.num_heads, N // self.num_heads)
        q = q.permute(1, 2, 0, 3).contiguous()  # [B, H, T, D_h]

        # K
        k_out = self.k_conv(x_qkv)
        k_out = self.trans2(k_out)  # [T, B, N]
        k_out = self.k_bn(k_out)
        k_out = self.k_lif(k_out)
        k = k_out.reshape(T, B, self.num_heads, N // self.num_heads)
        k = k.permute(1, 2, 0, 3).contiguous()  # [B,H,T,D_h]

        # V
        v_out = self.v_conv(x_qkv)
        v_out = self.trans2(v_out)  # [T, B, N]
        v_out = self.v_bn(v_out)
        v_out = self.v_lif(v_out)
        v = v_out.reshape(T, B, self.num_heads, N // self.num_heads)
        # v = v.permute(1, 2, 0, 3).contiguous()  # [B,H,T,D_h]

        if attention_mask is not None:
            mask = attention_mask.unsqueeze(1).unsqueeze(-1)  # (B,1,T,1)
            q = q.masked_fill(~mask, 0.0)  # 把 q 在 mask==False 的位置置 0
            k = k.masked_fill(~mask, 0.0)
            # v = v.masked_fill(~mask, 0.0)

        B, H, T, D = q.shape
        w = self.attention_window

        q_pad = F.pad(q, (0, 0, w, w))  # [B,H,T+2w,D]
        k_pad = F.pad(k, (0, 0, w, w))  # 同上

        #    -> [B, H, num_windows=T, D, window=2w+1]
        q_win = q_pad.unfold(2, 2 * w + 1, 1)
        # [B, H, num_windows=T, D, window=2w+1] => [B, H, num_windows=T, window=2w+1, D
        q_win = q_win.permute(0, 1, 2, 4, 3).contiguous()  # [B, H, T, 2w+1, D]
        k_win = k_pad.unfold(2, 2 * w + 1, 1)
        # [B, H, num_windows=T, D, window=2w+1] => [B, H, num_windows=T, window=2w+1, D]
        k_win = k_win.permute(0, 1, 2, 4, 3).contiguous()  # [B, H, T, 2w+1, D]

        q_sum = q_win.sum(dim=3)
        # permute
        q_sum = q_sum.permute(2, 0, 1, 3).contiguous()  # [T,B,H,D]

        k_sum = k_win.sum(dim=3)
        # permute
        k_sum = k_sum.permute(2, 0, 1, 3).contiguous()  # [T,B,H,D]

        gate = self.local_attn_lif((q_sum + k_sum) * self.local_scale)

        out_local = gate * v  # [B,H,T,D]

        q_sum_all = q.sum(dim=2, keepdim=True)  # (B.H,1,D)
        # permute
        q_sum_all = q_sum_all.permute(2, 0, 1, 3).contiguous()  # [1,B,H,D]

        k_sum_all = k.sum(dim=2, keepdim=True)
        # permute
        k_sum_all = k_sum_all.permute(2, 0, 1, 3).contiguous()
        gate_all = self.global_attn_lif((q_sum_all + k_sum_all) * self.global_scale)  # [B,H,1,D]
        out_global = gate_all * v  # [B,H,T,D]

        v = v.permute(1, 2, 0, 3).contiguous()  # [B,H,T,D_h]
        v = self.v_pw(v)
        v_mask = self.v_dw(v)  # (B,H,T,D) => (T,B,H,D) (2,0,1,3)
        v_mask = v_mask.permute(2, 0, 1, 3).contiguous()  # [T,B,H,D]
        v_mask = self.v_dw_lif(v_mask)

        v_mask = v_mask.reshape(T, B, self.num_heads * N // self.num_heads).contiguous()

        attn = out_local + out_global  # [T,B,H,D]

        attn = attn.reshape(T, B, H * D).contiguous()

        x = self.attn_dropout(attn)

        x = self.trans1(x)
        x = self.mattn_conv(x)
        x = self.trans2(x)
        x = self.mattn_bn(x)
        x = self.mattn_lif(x)
        x = self.mattn_dropout(x)

        x = x + v_mask

        #  projection
        x = self.trans1(x)
        x = self.proj_conv(x)
        x = self.trans2(x)
        x = self.proj_bn(x)
        x = self.proj_lif(x)
        x = self.proj_dropout(x)

        return x


class SCRMLP(nn.Module):
    """
    Spiking Contextual Refinement MLP (SCRMLP) module used for selective channel and temporal refinement.
    NOTE: This is a partial implementation intended for peer review.
    Complete implementation will be released upon paper acceptance.
    """
    def __init__(
        self,
        config,
        in_features,
        hidden_features=None,
        out_features=None,
        kernel_size = 31,
        spike_mode="lif",
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.config = config
        # time, batch, dim => batch, dim, time
        self.trans1 = Transpose(1, 2, 0)
        # batch, dim, time => time, batch, dim
        self.trans2 = Transpose(2, 0, 1)

        """  MLP """
        self.fc1_linear = layer.Linear(in_features, hidden_features, bias=False, step_mode='m')
        self.fc1_bn = TemporalBatchNorm1d(hidden_features)

        if spike_mode == "lif":
            self.fc1_lif = LIFNode(tau=config.init_tau, v_threshold=config.v_threshold, v_reset=config.v_reset,
                                   surrogate_function=config.surrogate_function, detach_reset=config.detach_reset,
                                   step_mode='m', decay_input=False, store_v_seq=False, backend=config.backend)

        elif spike_mode == "plif":
            self.fc1_lif = ParametricLIFNode(init_tau=config.init_tau, v_threshold=config.v_threshold,
                                             surrogate_function=config.surrogate_function,
                                             detach_reset=config.detach_reset,
                                             step_mode='m', decay_input=False, store_v_seq=False,
                                             backend=config.backend)
        if self.config.use_dp:
            self.fc1_dropout = layer.Dropout(config.dropout_p, step_mode='m')

        self.fc2_linear = layer.Linear(hidden_features, out_features, bias=False, step_mode='m')  # hidden_features //2
        self.fc2_bn = TemporalBatchNorm1d(out_features)

        if spike_mode == "lif":
            self.fc2_lif = LIFNode(tau=config.init_tau, v_threshold=config.v_threshold, v_reset=config.v_reset,
                                   surrogate_function=config.surrogate_function, detach_reset=config.detach_reset,
                                   step_mode='m', decay_input=False, store_v_seq=False, backend=config.backend)

        elif spike_mode == "plif":
            self.fc2_lif = ParametricLIFNode(init_tau=config.init_tau, v_threshold=config.v_threshold,
                                             surrogate_function=config.surrogate_function,
                                             detach_reset=config.detach_reset,
                                             step_mode='m', decay_input=False, store_v_seq=False,
                                             backend=config.backend)
        if self.config.use_dp:
            self.fc2_dropout = layer.Dropout(config.dropout_p, step_mode='m')

        """ Convolution Module """
        self.pw1 = PointwiseConv1d(in_features, in_features, stride=1, padding=0, bias=True)
        self.pw2 = PointwiseConv1d(in_features, in_features, stride=1, padding=0, bias=True)
        self.dw = DepthwiseConv1d(hidden_features // 2, hidden_features // 2, kernel_size, stride=1,
                                  padding=(kernel_size - 1) // 2,
                                  bias=config.use_dw_bias)

        self.bn1 = TemporalBatchNorm1d(in_features)
        self.bn2 = TemporalBatchNorm1d(hidden_features // 2)
        self.bn3 = TemporalBatchNorm1d(in_features)

        if spike_mode == "lif":
            self.lif1 = LIFNode(tau=config.init_tau, v_threshold=config.v_threshold, v_reset=config.v_reset,
                                surrogate_function=config.surrogate_function, detach_reset=config.detach_reset,
                                step_mode='m', decay_input=False, store_v_seq=False, backend=config.backend)
            self.lif2 = LIFNode(tau=config.init_tau, v_threshold=config.v_threshold, v_reset=config.v_reset,
                                surrogate_function=config.surrogate_function, detach_reset=config.detach_reset,
                                step_mode='m', decay_input=False, store_v_seq=False, backend=config.backend)
            self.lif3 = LIFNode(tau=config.init_tau, v_threshold=config.v_threshold, v_reset=config.v_reset,
                                surrogate_function=config.surrogate_function, detach_reset=config.detach_reset,
                                step_mode='m', decay_input=False, store_v_seq=False, backend=config.backend)
        elif spike_mode == "plif":
            self.lif1 = ParametricLIFNode(init_tau=config.init_tau, v_threshold=config.v_threshold,
                                          v_reset=config.v_reset,
                                          surrogate_function=config.surrogate_function,
                                          detach_reset=config.detach_reset,
                                          step_mode='m', decay_input=False, store_v_seq=False, backend=config.backend)
            self.lif2 = ParametricLIFNode(init_tau=config.init_tau, v_threshold=config.v_threshold,
                                          v_reset=config.v_reset,
                                          surrogate_function=config.surrogate_function,
                                          detach_reset=config.detach_reset,
                                          step_mode='m', decay_input=False, store_v_seq=False, backend=config.backend)
            self.lif3 = ParametricLIFNode(init_tau=config.init_tau, v_threshold=config.v_threshold,
                                          v_reset=config.v_reset,
                                          surrogate_function=config.surrogate_function,
                                          detach_reset=config.detach_reset,
                                          step_mode='m', decay_input=False, store_v_seq=False, backend=config.backend)

        if self.config.use_dp:
            self.dropout1 = layer.Dropout(config.dropout_p, step_mode='m')
            self.dropout2 = layer.Dropout(config.dropout_p, step_mode='m')
            self.dropout3 = layer.Dropout(config.dropout_p, step_mode='m')


def forward(self, x):
    x = self.trans1(x)
    x = self.pw1(x)
    x = self.trans2(x)
    x = self.bn1(x)
    x = self.lif1(x)
    x = self.dropout1(x)

    x = self.fc1_linear(x)
    x = self.fc1_bn(x).contiguous()
    x = self.fc1_lif(x)
    x = self.fc1_dropout(x)

    # time, batch, dim
    outputs, res = x.chunk(2, dim=-1)

    outputs = self.trans1(outputs)
    outputs = self.dw(outputs)
    outputs = self.trans2(outputs)
    outputs = self.bn2(outputs)
    outputs = self.lif2(outputs)
    outputs = self.dropout2(outputs)

    # concat output and res
    x = torch.cat((res, outputs), dim=-1)

    x = self.fc2_linear(x)
    x = self.fc2_bn(x).contiguous()
    x = self.fc2_lif(x)
    x = self.fc2_dropout(x)

    x = self.trans1(x)
    x = self.pw2(x)
    x = self.trans2(x)
    x = self.bn3(x)
    x = self.lif3(x)
    x = self.dropout3(x)

    return x


SCRMLP.forward = forward


class Efficient_MSTASA(nn.Module):
    """
    Efficient MSTASA variant for SCommander ablation.

    It replaces unfold-based local aggregation with an equivalent fixed moving
    sum and uses PLIF in Q/K/V and V-branch responses.
    """

    def __init__(self, dim, config, num_heads=8, attention_window=20):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divisible by num_heads {num_heads}."
        self.dim = dim
        self.num_heads = num_heads
        self.config = config
        self.w = attention_window

        def build_node(init_tau=2.0, plif=False):
            common_kwargs = {
                "v_threshold": config.v_threshold,
                "v_reset": config.v_reset,
                "surrogate_function": config.surrogate_function,
                "detach_reset": config.detach_reset,
                "step_mode": 'm',
                "decay_input": False,
                "store_v_seq": False,
                "backend": config.backend,
            }
            if plif:
                return ParametricLIFNode(init_tau=init_tau, **common_kwargs)
            return LIFNode(tau=init_tau, **common_kwargs)

        self.trans1 = Transpose(1, 2, 0)
        self.trans2 = Transpose(2, 0, 1)

        self.local_scale = 1 / math.sqrt((dim // num_heads) * (2 * attention_window + 1))
        if config.dataset == "gsc":
            scale_len = 800 // config.hop_length
        else:
            scale_len = 1000 // config.time_step
        self.global_scale = 1 / math.sqrt((dim // num_heads) * scale_len)

        hidden = config.n_hidden_neurons
        self.q_conv = nn.Conv1d(hidden, hidden, 1, bias=False)
        self.k_conv = nn.Conv1d(hidden, hidden, 1, bias=False)
        self.v_conv = nn.Conv1d(hidden, hidden, 1, bias=False)

        self.q_bn = TemporalBatchNorm1d(hidden)
        self.k_bn = TemporalBatchNorm1d(hidden)
        self.v_bn = TemporalBatchNorm1d(hidden)
        self.q_lif = build_node(plif=True)
        self.k_lif = build_node(plif=True)
        self.v_lif = build_node(plif=True)

        self.local_attn_lif = build_node()
        self.global_attn_lif = build_node()

        self.register_buffer('ma_kernel', torch.ones(1, 1, 2 * self.w + 1))

        dw_k = 9
        freq_k = 3 if config.dataset == 'gsc' else 1
        self.v_dw = DepthwiseConv2d(
            num_heads,
            num_heads,
            kernel_size=(dw_k, freq_k),
            stride=1,
            padding=((dw_k - 1) // 2, (freq_k - 1) // 2),
            bias=False,
        )
        self.v_dw_lif = build_node(plif=True)
        self.v_pw = nn.Conv2d(num_heads, num_heads, 1, bias=False)

        self.out_conv = nn.Conv1d(hidden, hidden, 1, bias=False)
        self.out_bn = TemporalBatchNorm1d(dim)
        self.out_lif = build_node()
        self.out_dp = layer.Dropout(config.dropout_p, step_mode='m') if config.use_dp else nn.Identity()

    def forward(self, x, attention_mask=None):
        time_steps, batch_size, channels = x.shape
        x_qkv = self.trans1(x)

        q = self.q_lif(self.q_bn(self.trans2(self.q_conv(x_qkv))))
        k = self.k_lif(self.k_bn(self.trans2(self.k_conv(x_qkv))))
        v = self.v_lif(self.v_bn(self.trans2(self.v_conv(x_qkv))))

        head_dim = channels // self.num_heads
        q = q.reshape(time_steps, batch_size, self.num_heads, head_dim).permute(1, 2, 0, 3).contiguous()
        k = k.reshape(time_steps, batch_size, self.num_heads, head_dim).permute(1, 2, 0, 3).contiguous()
        v_heads = v.reshape(time_steps, batch_size, self.num_heads, head_dim).permute(1, 2, 0, 3).contiguous()

        if attention_mask is not None:
            mask = attention_mask.unsqueeze(1).unsqueeze(-1)
            q = q.masked_fill(~mask, 0.0)
            k = k.masked_fill(~mask, 0.0)

        def moving_average_sum(tensor):
            flat = tensor.permute(0, 1, 3, 2).reshape(batch_size * self.num_heads * head_dim, 1, time_steps)
            out = F.conv1d(flat, self.ma_kernel, padding=self.w)
            return out.view(batch_size, self.num_heads, head_dim, time_steps).permute(0, 1, 3, 2)

        q_sum = moving_average_sum(q).permute(2, 0, 1, 3).contiguous()
        k_sum = moving_average_sum(k).permute(2, 0, 1, 3).contiguous()
        gate_local = self.local_attn_lif((q_sum + k_sum) * self.local_scale)

        v_aligned = v_heads.permute(2, 0, 1, 3).contiguous()
        out_local = gate_local * v_aligned

        q_sum_all = q.sum(dim=2, keepdim=True).permute(2, 0, 1, 3)
        k_sum_all = k.sum(dim=2, keepdim=True).permute(2, 0, 1, 3)
        gate_all = self.global_attn_lif((q_sum_all + k_sum_all) * self.global_scale)
        out_global = gate_all * v_aligned

        v_mask = self.v_pw(v_heads)
        v_mask = self.v_dw(v_mask).permute(2, 0, 1, 3).contiguous()
        v_mask = self.v_dw_lif(v_mask)
        v_mask = v_mask.reshape(time_steps, batch_size, channels).contiguous()

        attn = (out_local + out_global).reshape(time_steps, batch_size, channels).contiguous()

        x_out = self.trans1(attn)
        x_out = self.out_bn(self.trans2(self.out_conv(x_out)))
        x_out = self.out_lif(x_out)
        x_out = self.out_dp(x_out)

        return x_out + v_mask


class Efficient_SCRMLP(nn.Module):
    """
    Efficient SCRMLP variant with fewer spiking stages and partial depthwise refinement.
    """

    def __init__(self, config, in_features, hidden_features=None, kernel_size=31):
        super().__init__()
        self.config = config
        hidden = hidden_features or in_features * 2

        self.trans1 = Transpose(1, 2, 0)
        self.trans2 = Transpose(2, 0, 1)

        neuron_kwargs = {
            "init_tau": config.init_tau,
            "v_threshold": config.v_threshold,
            "v_reset": config.v_reset,
            "surrogate_function": config.surrogate_function,
            "detach_reset": config.detach_reset,
            "step_mode": 'm',
            "decay_input": False,
            "store_v_seq": False,
            "backend": config.backend,
        }

        self.fc1 = layer.Linear(in_features, hidden, bias=False, step_mode='m')
        self.bn1 = TemporalBatchNorm1d(hidden)
        self.lif1 = ParametricLIFNode(**neuron_kwargs)

        self.mid_dim = hidden // 2
        self.dw = DepthwiseConv1d(
            self.mid_dim, self.mid_dim, kernel_size, padding=kernel_size // 2, bias=False
        )
        self.bn2 = TemporalBatchNorm1d(self.mid_dim)
        self.lif2 = ParametricLIFNode(**neuron_kwargs)

        self.fc2 = layer.Linear(hidden, in_features, bias=False, step_mode='m')
        self.bn3 = TemporalBatchNorm1d(in_features)
        self.lif3 = ParametricLIFNode(**neuron_kwargs)
        self.dp = layer.Dropout(config.dropout_p, step_mode='m') if config.use_dp else nn.Identity()

    def forward(self, x):
        identity = x

        x = self.fc1(x)
        x = self.lif1(self.bn1(x))

        residual, branch = x.chunk(2, dim=-1)
        branch = self.trans1(branch)
        branch = self.dw(branch)
        branch = self.trans2(branch)
        branch = self.lif2(self.bn2(branch))

        x = torch.cat((residual, branch), dim=-1)
        x = self.fc2(x)
        x = self.lif3(self.bn3(x))
        x = self.dp(x)

        return x + identity


class Backbone(nn.Module):
    def __init__(
        self,
        config,
        dim,
        num_heads,
        init_tau=2.0,
        spike_mode="lif",
        layers=0,
    ):
        super().__init__()
        self.config = config

        self.variant = getattr(config, "scommander_variant", "original")
        if self.variant == "efficient":
            self.attn = Efficient_MSTASA(
                dim,
                config,
                num_heads=num_heads,
                attention_window=config.attention_window,
            )
        else:
            self.attn = MSTASA_v_branch(
                dim,
                config,
                init_tau=init_tau,
                num_heads=num_heads,
                spike_mode=spike_mode,
                attention_window=config.attention_window,  # 16
                layers=layers,
            )

        mlp_hidden_dim = config.hidden_dims
        if self.variant == "efficient":
            self.scrmlp = Efficient_SCRMLP(
                config,
                in_features=dim,
                hidden_features=mlp_hidden_dim,
                kernel_size=config.kernel_size,
            )
        else:
            self.scrmlp = SCRMLP(
                config,
                in_features=dim,
                hidden_features=mlp_hidden_dim,
                kernel_size=config.kernel_size,
                spike_mode=spike_mode,
            )


    def forward(self, x,attention_mask=None):

        # Attention with residual
        attn_output = self.attn(x, attention_mask=attention_mask)
        x = x + attn_output

        # Second MLP with residual
        mlp2_output = self.scrmlp(x)
        x = x + mlp2_output

        return x
