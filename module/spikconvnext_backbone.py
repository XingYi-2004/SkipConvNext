import matplotlib
import torch
import torch.nn as nn
from spikingjelly.activation_based import functional, layer

from .conv import DepthwiseConv1d, Transpose
from .local_spiking_attention import LightweightLocalSpikingAttention
from .neuron_adapter import make_neuron
from .temporal_layers import TemporalBatchNorm1d
from .trigger_routing import TriggerAwareScaleRouting

matplotlib.use('Agg')


class EnergyAdaptiveScaleRouting(nn.Module):
    def __init__(self, dim, num_branches=3, reduction=8, pooling="max"):
        super().__init__()
        d = max(dim // reduction, 32)
        self.num_branches = num_branches
        self.pooling = pooling
        self.fc1 = nn.Linear(dim, d, bias=False)
        self.act = nn.SiLU(inplace=True)
        self.fc2 = nn.Linear(d, dim * num_branches, bias=False)

    def forward(self, branches):
        stack = torch.stack(branches, dim=2)
        _, batch_size, _, channels = stack.shape

        if self.pooling == "mean":
            energy = stack.mean(dim=0)
        elif self.pooling == "rms":
            energy = torch.sqrt(stack.square().mean(dim=0).clamp_min(1e-8))
        elif self.pooling == "max":
            energy = stack.amax(dim=0)
        else:
            raise ValueError(f"unsupported routing pooling: {self.pooling}")

        summary = energy.sum(dim=1)
        z = self.act(self.fc1(summary))
        weights = self.fc2(z).view(batch_size, self.num_branches, channels)
        weights = torch.softmax(weights, dim=1).unsqueeze(0)

        return (stack * weights).sum(dim=2)


class ResonantBranch(nn.Module):
    """
    共振分支：特定时间尺度的卷积 + 特定动力学的神经元
    """

    def __init__(self, dim, kernel_size, dilation, init_tau, config):
        super().__init__()
        # 计算 padding 以保持时间维度不变 (假设 stride=1)
        padding = (kernel_size - 1) * dilation // 2

        # 注意：这里使用 PyTorch 原生 nn.Conv1d
        # 因为我们要跨时间步(T)进行卷积，而不是在每个时间步内卷积
        self.dw_conv = nn.Conv1d(
            dim,
            dim,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            dilation=dilation,
            groups=dim,
            bias=False,
        )

        self.bn = TemporalBatchNorm1d(dim)

        branch_neuron_type = getattr(config, "branch_neuron_type", "plif")
        self.lif = make_neuron(config, dim, tau=init_tau, neuron_type=branch_neuron_type)

    def forward(self, x):
        # x: [T, B, C]
        T, B, C = x.shape

        # 1. 维度变换以适配 nn.Conv1d
        # 我们需要在 T 维度上卷积，所以将 T 放在最后：[B, C, T]
        x_conv = x.permute(1, 2, 0)

        # 2. 时间维度卷积 (提取时序特征)
        x_conv = self.dw_conv(x_conv)

        # 3. 变换回 SNN 格式 [T, B, C]
        x_conv = x_conv.permute(2, 0, 1)

        # 4. BN + LIF
        x_conv = self.bn(x_conv)
        return self.lif(x_conv)


class SpikingMultiScaleGatedBlock(nn.Module):
    def __init__(self, dim, config, kernel_size=7, dilation_rates=[1, 2, 4]):
        super().__init__()
        self.config = config
        self.gate_residual = getattr(config, "gate_residual", False)
        self.disable_resonant_branch = getattr(config, "disable_resonant_branch", False)
        self.use_lsa_branch = getattr(config, "use_lsa_branch", False)

        # --- 修复 1: 投影层改为 Linear ---
        # 原来是 layer.Conv1d(kernel_size=1)，这要求4D输入。
        # 改为 layer.Linear，完美支持 [T, B, C] 3D输入。
        self.pw_proj = layer.Linear(dim, dim, bias=False, step_mode='m')
        self.bn_proj = TemporalBatchNorm1d(dim)
        self.lif_proj = make_neuron(config, dim)
        self.branches = nn.ModuleList()

        if not self.disable_resonant_branch:
            # --- 核心修改：构建共振分支 ---
            base_tau = config.init_tau

            for idx, d in enumerate(dilation_rates):
                branch_tau = base_tau + idx * getattr(config, "branch_tau_step", 1.5)

                branch = ResonantBranch(
                    dim=dim,
                    kernel_size=kernel_size,
                    dilation=d,
                    init_tau=branch_tau,
                    config=config,
                )
                self.branches.append(branch)

        if self.use_lsa_branch:
            self.lsa_branch = LightweightLocalSpikingAttention(
                config=config,
                dim=dim,
                num_heads=getattr(config, "lsa_num_heads", 4),
                window_size=getattr(config, "lsa_window_size", 9),
            )
        else:
            self.lsa_branch = None

        num_branches = len(self.branches) + (1 if self.lsa_branch is not None else 0)
        if num_branches > 0:
            routing_type = getattr(config, "routing_type", "original")
            if routing_type == "tar":
                self.adaptive_routing = TriggerAwareScaleRouting(
                    dim=dim,
                    num_branches=num_branches,
                    reduction=getattr(config, "reduction", 8),
                    window_size=getattr(config, "tar_window_size", 5),
                    energy_mode=getattr(config, "tar_energy_mode", "rms"),
                    topk=getattr(config, "tar_topk", 0),
                )
            else:
                # Original sample-level ASR routing.
                # "routing_pooling=mean" reproduces the pre-optimization baseline.
                self.adaptive_routing = EnergyAdaptiveScaleRouting(
                    dim=dim,
                    num_branches=num_branches,
                    reduction=config.reduction,
                    pooling=getattr(config, "routing_pooling", "max"),
                )

        self.bn_gate = TemporalBatchNorm1d(dim)
        self.lif_gate = make_neuron(config, dim)
        # --- 修复 2: 输出层改为 Linear ---
        self.pw_out = layer.Linear(dim, dim, bias=False, step_mode='m')
        self.bn_out = TemporalBatchNorm1d(dim)
        self.lif_out = make_neuron(config, dim)

        self.dropout = (
            layer.Dropout(config.dropout_l, step_mode='m') if config.use_dp else nn.Identity()
        )
        if self.gate_residual:
            gate_scale_init = float(getattr(config, "gate_res_scale_init", 0.1))
            self.gate_res_scale = nn.Parameter(torch.full((dim,), gate_scale_init))
        else:
            self.gate_res_scale = None

        layer_scale_init = float(
            getattr(config, "ms_layer_scale_init", getattr(config, "layer_scale_init", 0.0))
        )
        if layer_scale_init > 0:
            self.layer_scale = nn.Parameter(torch.full((dim,), layer_scale_init))
        else:
            self.layer_scale = None

    def forward(self, x):
        # x: [T, B, C]
        identity = x

        # 1. Projection (Linear -> BN -> LIF)
        x_in = self.pw_proj(x)
        x_in = self.bn_proj(x_in)
        x_in = self.lif_proj(x_in)

        if self.disable_resonant_branch:
            branch_outputs = []
        else:
            # 2. Resonant Multi-Scale Extraction
            # 输入 [T, B, C], 输出也是 [T, B, C]
            branch_outputs = [branch(x_in) for branch in self.branches]

        if self.lsa_branch is not None:
            branch_outputs.append(self.lsa_branch(x_in))

        if branch_outputs:
            # 3. Dynamic Routing
            # branch_outputs 是 list of [T, B, C]
            gate_feat = self.adaptive_routing(branch_outputs)  # [T, B, C]
        else:
            gate_feat = x_in

        # 4. Gating Mask
        mask = self.lif_gate(self.bn_gate(gate_feat))

        # 5. Output
        if self.gate_residual:
            gate_scale = self.gate_res_scale.view(1, 1, -1)
            x_gated = x_in * (1.0 + gate_scale * mask)
        else:
            x_gated = x_in * mask  # Context * Mask

        x_out = self.pw_out(x_gated)
        x_out = self.bn_out(x_out)
        x_out = self.lif_out(x_out)
        x_out = self.dropout(x_out)
        if self.layer_scale is not None:
            x_out = x_out * self.layer_scale.view(1, 1, -1)

        return x_out + identity


class SCRMLP(nn.Module):
    """
    Optimized SCRMLP: Lighter, Faster, and Memory Efficient.

    Improvements:
    1. Removed redundant PWConv layers (merged into Linear).
    2. Minimized memory layout permutations (Transpose).
    3. Reduced LIF nodes from 5 to 3 for better gradient flow.
    4. Architecture:
       Input -> Linear(Expand) -> BN -> LIF
             -> [Split -> DWConv || Identity -> Concat]
             -> Linear(Project) -> BN -> LIF
    """

    def __init__(
        self,
        config,
        in_features,
        hidden_features=None,  # 通常保持与 in_features 一致或用于内部维度
        out_features=None,
        kernel_size=31,
        expansion_ratio=2,
        spike_mode="lif",
    ):
        super(SCRMLP, self).__init__()
        self.config = config

        out_features = out_features or in_features
        # 如果没有指定 hidden_features，默认就是 in_features
        hidden_dim = int(in_features * expansion_ratio)

        # 保证 split 后是偶数，方便处理
        if hidden_dim % 2 != 0:
            hidden_dim += 1

        self.mid_dim = hidden_dim // 2

        print(
            f"L-SCRMLP: In={in_features}, Expand={hidden_dim} (Split: {self.mid_dim}), Out={out_features}"
        )

        # --- Layer 1: Expansion (Channel Mixing) ---
        # 直接使用 Linear 处理 (T, B, C)，无需转置
        self.fc_expand = layer.Linear(in_features, hidden_dim, bias=False, step_mode='m')
        if self.config.use_bn:
            self.bn_expand = TemporalBatchNorm1d(hidden_dim)
        self.lif_expand = self._make_neuron(hidden_dim)

        # --- Layer 2: Spatial Mixing (Token Mixing) ---
        # 仅对一半的特征做卷积 (Partial Processing)，大幅减少参数和计算
        self.dw_conv = DepthwiseConv1d(
            self.mid_dim,
            self.mid_dim,
            kernel_size=kernel_size,
            stride=1,
            padding=(kernel_size - 1) // 2,
            bias=getattr(config, 'use_dw_bias', False),
        )
        if self.config.use_bn:
            self.bn_conv = TemporalBatchNorm1d(self.mid_dim)
        self.lif_conv = self._make_neuron(self.mid_dim)

        # Transpose helpers (only for the conv layer)
        self.trans_to_conv = Transpose(1, 2, 0)  # T, B, C -> B, C, T
        self.trans_to_snn = Transpose(2, 0, 1)  # B, C, T -> T, B, C

        # --- Layer 3: Projection (Channel Mixing) ---
        self.fc_project = layer.Linear(hidden_dim, out_features, bias=False, step_mode='m')
        if self.config.use_bn:
            self.bn_project = TemporalBatchNorm1d(out_features)
        self.lif_project = self._make_neuron(out_features)

        if self.config.use_dp:
            self.dropout = layer.Dropout(config.dropout_l, step_mode='m')

        layer_scale_init = float(
            getattr(config, "scrmlp_layer_scale_init", getattr(config, "layer_scale_init", 0.0))
        )
        if layer_scale_init > 0:
            self.layer_scale = nn.Parameter(torch.full((out_features,), layer_scale_init))
        else:
            self.layer_scale = None

    def _make_neuron(self, dim):
        return make_neuron(self.config, dim)

    def forward(self, x):
        # x: [T, B, C]
        identity = x

        # 1. Expansion
        x = self.fc_expand(x)  # [T, B, Hidden]
        if self.config.use_bn:
            x = self.bn_expand(x)
        x = self.lif_expand(x)

        # 2. Split & Partial Refinement
        # 将特征在通道维度一分为二
        x1, x2 = torch.chunk(x, 2, dim=-1)  # x1: [T, B, mid], x2: [T, B, mid]

        # Branch 1: Contextual Refinement (DW Conv)
        x1 = self.trans_to_conv(x1)  # [B, mid, T]
        x1 = self.dw_conv(x1)
        x1 = self.trans_to_snn(x1)  # [T, B, mid]
        if self.config.use_bn:
            x1 = self.bn_conv(x1)
        x1 = self.lif_conv(x1)

        # Branch 2: Identity (Direct Path)
        # x2 保持不变，保留原始特征，这是“特征复用”的思想

        # Concat back
        x = torch.cat((x1, x2), dim=-1)  # [T, B, Hidden]
        x = self._channel_shuffle(x)

        # 3. Projection
        x = self.fc_project(x)  # [T, B, Out]
        if self.config.use_bn:
            x = self.bn_project(x)
        x = self.lif_project(x)

        if self.config.use_dp:
            x = self.dropout(x)
        if self.layer_scale is not None:
            x = x * self.layer_scale.view(1, 1, -1)

        return x + identity

    @staticmethod
    def _channel_shuffle(x):
        time_steps, batch_size, channels = x.shape
        if channels % 2 != 0:
            return x
        return (
            x.view(time_steps, batch_size, 2, channels // 2)
            .transpose(2, 3)
            .reshape(time_steps, batch_size, channels)
        )


# ==============================================================================
# 3. SpikConvNext Backbone (主干网络)
# ==============================================================================
class SpikConvNextBackbone(nn.Module):
    """
    Advanced SpikConvNext Backbone.
    Features:
    1. SpikingMultiScaleGatedBlock (SMS-Block) for long-range dependency.
    2. SCRMLP for local feature refinement.
    """

    def __init__(
        self,
        config,
        dim,
        num_heads=8,  # Unused, kept for API compatibility
        init_tau=2.0,
        spike_mode="lif",
        layers=0,
        layer_id=None,
    ):
        super(SpikConvNextBackbone, self).__init__()
        self.config = config

        # --- Config Parsing ---
        # 默认膨胀率：短(1)、中(2)、长(4)
        dilation_rates = getattr(config, 'dilation_rates')
        # 基础卷积核大小 (建议 7 或 9，配合膨胀率可覆盖很大范围)
        gate_kernel_size = getattr(config, 'gate_kernel_size')

        # MLP 部分的参数
        mlp_kernel_size = getattr(config, 'kernel_size')

        # --- Module 1: Multi-Scale Temporal Gating ---
        # 替代了传统的 Attention
        self.ms_gate_block = SpikingMultiScaleGatedBlock(
            dim=dim, config=config, kernel_size=gate_kernel_size, dilation_rates=dilation_rates
        )

        # --- Module 2: SCRMLP (Refinement) ---
        self.scrmlp = SCRMLP(
            config=config,
            in_features=dim,
            hidden_features=config.n_hidden_neurons,
            out_features=dim,
            kernel_size=mlp_kernel_size,
            expansion_ratio=getattr(config, "scrmlp_expansion_ratio", 2),
            spike_mode=spike_mode,
        )

    def forward(self, x):
        # x: [Time, Batch, Dim]
        # 1. Multi-Scale Gating (Global/Long-range Context)
        x = self.ms_gate_block(x)  # [Time, Batch, Dim]

        # 2. SCRMLP (Local Context & Channel Mixing)
        x = self.scrmlp(x)
        return x


# ==============================================================================
# 测试代码 (用于验证维度)
# ==============================================================================
if __name__ == "__main__":
    # 模拟一个 Config 对象
    class Config:
        hidden_dims = 256
        kernel_size = 31
        large_kernel_size = 51  # 尝试更大的卷积核来替代Attention
        attention_window = 20

    config = Config()
    T, B, D = 100, 4, 64  # Time steps, Batch size, Dimension

    # 初始化模型
    model = SpikConvNextBackbone(config, dim=D)

    # 随机输入
    input_tensor = torch.randn(T, B, D)

    # 前向传播
    output = model(input_tensor)

    print(f"Input shape: {input_tensor.shape}")
    print(f"Output shape: {output.shape}")

    # 检查神经元重置 (SpikingJelly 特性)
    functional.reset_net(model)
