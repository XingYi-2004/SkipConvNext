from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig
from torch.nn import Parameter

from module.helpers import spike_grad_injection_function
from module.tau_trainers import get_tau_trainer_class


class BaseAdLIF(nn.Module):
    """
    自适应LIF神经元基类
    负责：参数注册、初始化、公共的前向传播框架
    """

    def __init__(self, cfg: DictConfig, device=None, dtype=None, **kwargs) -> None:
        super().__init__(**kwargs)
        factory_kwargs = {"device": device, "dtype": dtype}

        # --- 1. 配置参数 ---
        self.in_features = cfg.input_size
        self.out_features = cfg.n_neurons
        self.dt = cfg.get('dt', 1.0)
        self.use_recurrent = cfg.get('use_recurrent', False)  # 默认建议关闭，除非特定任务
        self.alpha_init = cfg.get('alpha', 5.0)
        self.c = cfg.get('c', 0.4)  # 替代梯度的形状参数

        # --- 2. 核心可训练参数 ---
        # 阈值 (支持逐神经元训练)
        thr = cfg.get('thr', 1.0)
        if isinstance(thr, (list, tuple)):
            thr_tensor = torch.empty(self.out_features, **factory_kwargs).uniform_(thr[0], thr[1])
        else:
            thr_tensor = torch.tensor([thr], **factory_kwargs)

        if cfg.get('train_thr', False):
            self.thr = Parameter(thr_tensor)
        else:
            self.register_buffer('thr', thr_tensor)

        # 权重
        self.weight = Parameter(
            torch.empty((self.out_features, self.in_features), **factory_kwargs)
        )
        self.bias = Parameter(torch.empty(self.out_features, **factory_kwargs))

        # Recurrent 权重 (可选)
        if self.use_recurrent:
            self.recurrent = Parameter(
                torch.empty((self.out_features, self.out_features), **factory_kwargs)
            )
        else:
            self.register_buffer("recurrent", torch.empty(0))  # JIT 友好的空 tensor

        # --- 3. 适应性参数 (简化版) ---
        # 移除了参数 'a' (亚阈值耦合)，只保留 'b' (脉冲耦合)
        self.b = Parameter(torch.empty(self.out_features, **factory_kwargs))
        self.b_range = cfg.get('b_range', [0.0, 2.0])
        self.ff_gain = cfg.get('ff_gain', 1.0)

        # --- 4. 时间常数训练器 ---
        # Tau u (膜电位)
        self.tau_u_trainer = self._init_tau(cfg, cfg.tau_u_range, factory_kwargs)
        # Tau w (适应性电流)
        self.tau_w_trainer = self._init_tau(cfg, cfg.tau_w_range, factory_kwargs)

        self.reset_parameters()

    def _init_tau(self, cfg, range_val, kwargs):
        return get_tau_trainer_class(cfg.get("train_tau", 'interpolation'))(
            self.out_features, self.dt, range_val[0], range_val[1], **kwargs
        )

    def reset_parameters(self) -> None:
        self.tau_u_trainer.reset_parameters()
        self.tau_w_trainer.reset_parameters()

        # Kaiming Initialization for SNN
        torch.nn.init.uniform_(
            self.weight,
            -self.ff_gain * (self.in_features**-0.5),
            self.ff_gain * (self.in_features**-0.5),
        )
        torch.nn.init.zeros_(self.bias)

        if self.use_recurrent:
            torch.nn.init.orthogonal_(self.recurrent, gain=1.0)

        # 适应性参数 b 初始化
        torch.nn.init.uniform_(self.b, self.b_range[0], self.b_range[1])

    def apply_parameter_constraints(self):
        """在优化器 step 后调用，保证物理约束"""
        self.tau_u_trainer.apply_parameter_constraints()
        self.tau_w_trainer.apply_parameter_constraints()
        # 限制 b 为正数或特定范围，保证产生抑制性电流
        self.b.data.clamp_(min=self.b_range[0], max=self.b_range[1])
        # 保证阈值为正
        self.thr.data.clamp_(min=1e-3)

    def get_initial_state(self, batch_size, device):
        # 状态初始化：膜电位 u, 脉冲 z, 适应性 w
        return (
            torch.zeros(batch_size, self.out_features, device=device),  # u
            torch.zeros(batch_size, self.out_features, device=device),  # z
            torch.zeros(batch_size, self.out_features, device=device),  # w
        )

    def forward(self, inputs: torch.Tensor):
        # 1. 预计算线性变换 (Batch, Time, Features) -> (Batch, Time, Hidden)
        # 这比在循环里做要快得多
        linear_out = F.linear(inputs, self.weight, self.bias)

        # 2. 获取当前的时间常数衰减率
        decay_u = self.tau_u_trainer.get_decay()
        decay_w = self.tau_w_trainer.get_decay()

        # 3. 初始化状态
        state = self.get_initial_state(inputs.size(0), inputs.device)

        # 4. 进入时间步循环 (由子类定义具体的 JIT step)
        outputs = self.run_dynamics(linear_out, state, decay_u, decay_w)

        return outputs

    def run_dynamics(self, linear_out, state, decay_u, decay_w):
        raise NotImplementedError


class LiteAdLIF(BaseAdLIF):
    """
    优化后的 AdLIF 模型 (Lite Version)
    特征:
    1. 软重置 (Soft Reset): u = u - v_th * z
    2. 解耦适应性: w 仅由 z 驱动 (无亚阈值耦合)
    3. 半隐式更新: w[t] 响应 z[t]，提供即时抑制
    """

    def run_dynamics(
        self,
        current_seq: torch.Tensor,
        init_state: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        decay_u: torch.Tensor,
        decay_w: torch.Tensor,
    ):
        # 调用 JIT 编译的静态函数
        return jit_lite_adlif_step(
            current_seq,
            init_state,
            self.recurrent,
            self.use_recurrent,
            decay_u,
            decay_w,
            self.thr,
            self.b,
            self.c,
        )


# --- JIT Compiled Kernel ---
# 将循环逻辑移出类，便于 torch.jit.script 优化
# 这消除了 Python 循环开销，无需 generic_scan 也能跑得很快


@torch.jit.script
def jit_lite_adlif_step(
    current_seq: torch.Tensor,
    state: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    recurrent_weight: torch.Tensor,
    use_recurrent: bool,
    decay_u: torch.Tensor,
    decay_w: torch.Tensor,
    thr: torch.Tensor,
    b: torch.Tensor,
    grad_c: float,
) -> torch.Tensor:
    u, z, w = state
    outputs = []

    # 遍历时间步 (Time dimension is dim=1)
    for t in range(current_seq.size(1)):
        # 1. 输入电流整合
        in_t = current_seq[:, t]

        # 如果启用 Recurrent，添加递归输入
        if use_recurrent:
            in_t = in_t + z.mm(recurrent_weight.t())

        # 2. 膜电位更新 (Leaky Integrate)
        # 注意：这里我们减去上一时刻的适应性电流 w (或者这一时刻的? Lite版通常先积分)
        # u[t] = alpha * u[t-1] + (1-alpha) * (I[t] - w[t-1])
        u = decay_u * u + (1.0 - decay_u) * (in_t - w)

        # 3. 脉冲发放 (Surrogate Gradient)
        u_thr = u - thr
        # 注意: spike_grad_injection_function 需要是 JIT 兼容的
        # 如果原来的函数不能 JIT，这里需要简单的替代，或者用 autograd.Function 包装
        # 这里假设使用简单的 Atan 替代梯度:
        z = (u_thr > 0).float()  # Forward pass
        # (Backward pass logic remains in autograd, JIT handles the forward structure)

        # 4. 软重置 (Soft Reset) - 关键改进
        # 不是 u = u * (1-z)，而是减去阈值，保留残差信息
        u = u - (thr * z)

        # 5. 适应性电流更新 (Spike-triggered adaptation)
        # w[t] = beta * w[t-1] + (1-beta) * (b * z[t])
        # 这里 w 直接响应当前的 spike z，产生即时反馈
        w = decay_w * w + (1.0 - decay_w) * (b * z)

        outputs.append(z)

    return torch.stack(outputs, dim=1)


# 注意：由于 spike_grad_injection_function 通常是 autograd.Function，
# 它可能无法直接在 @torch.jit.script 中使用。
# 解决方案：
# 1. 如果追求极致速度且不需要 autograd (推断)，上述代码是完美的。
# 2. 如果需要训练，去掉 @torch.jit.script 装饰器，或者使用 torch.compile (PyTorch 2.0+)。
#    PyTorch 2.0 的 torch.compile 可以很好地处理带有 autograd 的循环。


class CompiledLiteAdLIF(LiteAdLIF):
    """
    针对 PyTorch 2.0+ 优化的版本
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 编译 step 函数
        self.step_fn = torch.compile(self._python_step)

    def _python_step(
        self, current_seq, state, recurrent_weight, use_recurrent, decay_u, decay_w, thr, b, grad_c
    ):
        u, z, w = state
        outputs = []
        for t in range(current_seq.size(1)):
            in_t = current_seq[:, t]
            if use_recurrent:
                in_t = in_t + F.linear(z, recurrent_weight)

            # 膜电位动力学
            u = decay_u * u + (1.0 - decay_u) * (in_t - w)

            # 脉冲与替代梯度
            u_thr = u - thr
            z = spike_grad_injection_function(u_thr, self.alpha_init, grad_c)

            # 软重置
            u = u - (thr * z)

            # 适应性更新
            w = decay_w * w + (1.0 - decay_w) * (b * z)

            outputs.append(z)
        return torch.stack(outputs, dim=1)

    def run_dynamics(self, current_seq, init_state, decay_u, decay_w):
        return self.step_fn(
            current_seq,
            init_state,
            self.recurrent,
            self.use_recurrent,
            decay_u,
            decay_w,
            self.thr,
            self.b,
            self.c,
        )
