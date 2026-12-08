"""
Neuron Adapter Module
=====================
Provides a unified factory function `make_neuron` to create different spiking neuron types
(LIF, EFAdLIF, SEAdLIF, LiteAdLIF) with the same interface: [T, B, C] -> [T, B, C].

The AdLIFAdapter wraps AdLIF-family neurons to be drop-in replacements for spikingjelly's LIFNode.

Instead of neutralizing the internal F.linear to identity (which causes NaN),
we subclass each AdLIF variant and override layer_forward/forward to skip F.linear entirely.
"""

import math

import torch
import torch.nn as nn
from omegaconf import OmegaConf
from spikingjelly.activation_based.base import MemoryModule
from spikingjelly.activation_based.neuron import LIFNode

from module.adlif import EFAdLIF, SEAdLIF
from module.lite_adlif import BaseAdLIF, CompiledLiteAdLIF, LiteAdLIF

# =============================================================================
# Subclasses that bypass internal F.linear
# =============================================================================


class _EFAdLIFNoLinear(EFAdLIF):
    """EFAdLIF with layer_forward bypassing F.linear (inputs used directly as current)."""

    def layer_forward(self, inputs):
        # Skip: current = F.linear(inputs, self.weight, self.bias)
        # Pass inputs directly as current to the scan
        current = inputs
        decay_u = self.tau_u_trainer.get_decay()
        decay_w = self.tau_w_trainer.get_decay()
        u, z, w = self.initial_state(int(inputs.shape[0]), inputs.device)
        out_buffer = self.wrapped_scan(
            u, z, w, current, self.recurrent, decay_u, decay_w, self.thr, self.a, self.b
        )
        return out_buffer[:, :, : self.num_out_neuron]


class _SEAdLIFNoLinear(SEAdLIF):
    """SEAdLIF with layer_forward bypassing F.linear (inputs used directly as current)."""

    def layer_forward(self, inputs):
        # Skip: current = F.linear(inputs, self.weight, self.bias)
        current = inputs
        decay_u = self.tau_u_trainer.get_decay()
        decay_w = self.tau_w_trainer.get_decay()
        u, z, w = self.initial_state(int(inputs.shape[0]), inputs.device)
        out_buffer = self.wrapped_scan(
            u, z, w, current, self.recurrent, decay_u, decay_w, self.thr, self.a, self.b
        )
        return out_buffer[:, :, : self.num_out_neuron]


class _LiteAdLIFNoLinear(LiteAdLIF):
    """LiteAdLIF with forward bypassing F.linear."""

    def forward(self, inputs):
        # Skip: linear_out = F.linear(inputs, self.weight, self.bias)
        linear_out = inputs
        decay_u = self.tau_u_trainer.get_decay()
        decay_w = self.tau_w_trainer.get_decay()
        state = self.get_initial_state(inputs.size(0), inputs.device)
        return self.run_dynamics(linear_out, state, decay_u, decay_w)


class _CompiledLiteAdLIFNoLinear(CompiledLiteAdLIF):
    """CompiledLiteAdLIF with forward bypassing F.linear."""

    def forward(self, inputs):
        # Skip: linear_out = F.linear(inputs, self.weight, self.bias)
        linear_out = inputs
        decay_u = self.tau_u_trainer.get_decay()
        decay_w = self.tau_w_trainer.get_decay()
        state = self.get_initial_state(inputs.size(0), inputs.device)
        return self.run_dynamics(linear_out, state, decay_u, decay_w)


# Map original classes to their no-linear counterparts
_NO_LINEAR_MAP = {
    EFAdLIF: _EFAdLIFNoLinear,
    SEAdLIF: _SEAdLIFNoLinear,
    LiteAdLIF: _LiteAdLIFNoLinear,
    CompiledLiteAdLIF: _CompiledLiteAdLIFNoLinear,
}


class ChannelWisePLIFNode(MemoryModule):
    """Channel-wise parametric LIF for [T, B, C] sequence tensors."""

    def __init__(self, dim, config, tau=None):
        super().__init__()
        self.dim = dim
        self.v_threshold = config.v_threshold
        self.v_reset = config.v_reset
        self.surrogate_function = config.surrogate_function
        self.detach_reset = config.detach_reset
        self.register_memory("v", None)

        init_tau = tau if tau is not None else config.init_tau
        init_decay = 1.0 - 1.0 / max(float(init_tau), 1.01)
        init_decay = min(max(init_decay, 1e-4), 1.0 - 1e-4)
        init_logit = math.log(init_decay / (1.0 - init_decay))
        self.decay_logit = nn.Parameter(torch.full((dim,), init_logit))

    def forward(self, x):
        if x.dim() != 3:
            raise ValueError(f"expected [T, B, C], got {tuple(x.shape)}")

        time_steps, batch_size, channels = x.shape
        if channels != self.dim:
            raise ValueError(f"expected {self.dim} channels, got {channels}")

        if self.v is None or self.v.shape != (batch_size, channels):
            v = x.new_zeros(batch_size, channels)
        else:
            v = self.v

        decay = torch.sigmoid(self.decay_logit).view(1, channels)
        spikes = []
        for t in range(time_steps):
            v = decay * v + x[t]
            spike = self.surrogate_function(v - self.v_threshold)
            spike_for_reset = spike.detach() if self.detach_reset else spike

            if self.v_reset is None:
                v = v - spike_for_reset * self.v_threshold
            else:
                v = v * (1.0 - spike_for_reset) + self.v_reset * spike_for_reset
            spikes.append(spike)

        self.v = v.detach()
        return torch.stack(spikes, dim=0)


# =============================================================================
# AdLIF Adapter
# =============================================================================


class AdLIFAdapter(MemoryModule):
    """
    Wraps an AdLIF-family neuron to present the same interface as spikingjelly's LIFNode:
      - Input:  [T, B, C]
      - Output: [T, B, C]
      - No internal linear layer (bypassed via subclass override)
      - Inherits from MemoryModule for functional.reset_net() compatibility
    """

    def __init__(self, adlif_class, dim, config, tau=None):
        """
        Args:
            adlif_class: One of EFAdLIF, SEAdLIF, LiteAdLIF, CompiledLiteAdLIF
            dim: Number of features (channels). Used as both input_size and n_neurons.
            config: The project's Config object (plain Python class).
            tau: Optional float. If provided, centers tau_u_range around this value
                 for ResonantBranch heterogeneous neurons.
        """
        super().__init__()

        # Build omegaconf DictConfig from project Config
        adlif_cfg = self._build_adlif_cfg(config, dim, tau)

        # Use the no-linear subclass instead of the original
        no_linear_class = _NO_LINEAR_MAP[adlif_class]
        self._neuron = no_linear_class(adlif_cfg)

        # Freeze the unused weight/bias parameters (they exist but are never used)
        self._freeze_linear_params()

    def _build_adlif_cfg(self, config, dim, tau):
        """Convert project Config + dim into omegaconf DictConfig for AdLIF."""
        # Base tau_u_range
        tau_u_range = list(getattr(config, 'adlif_tau_u_range', [1.0, 5.0]))

        # If a specific tau is requested (e.g., for ResonantBranch),
        # shift tau_u_range to center around that value
        if tau is not None:
            range_width = tau_u_range[1] - tau_u_range[0]
            half_width = range_width / 2.0
            tau_u_range = [max(0.1, tau - half_width), tau + half_width]

        cfg_dict = {
            'input_size': dim,
            'n_neurons': dim,
            'tau_u_range': tau_u_range,
            'tau_w_range': list(getattr(config, 'adlif_tau_w_range', [5.0, 50.0])),
            'q': getattr(config, 'adlif_q', 1.0),
            'a_range': list(getattr(config, 'adlif_a_range', [0.0, 1.0])),
            'b_range': list(getattr(config, 'adlif_b_range', [0.0, 2.0])),
            'thr': getattr(config, 'adlif_thr', 1.0),
            'train_thr': getattr(config, 'adlif_train_thr', False),
            'train_tau': getattr(config, 'adlif_train_tau', 'interpolation'),
            'alpha': getattr(config, 'adlif_alpha', 5.0),
            'c': getattr(config, 'adlif_c', 0.4),
            'use_recurrent': False,  # Recurrent handled by surrounding architecture
            'compile': getattr(config, 'adlif_compile', False),
            'unroll': getattr(config, 'adlif_unroll', 10),
            'dt': getattr(config, 'adlif_dt', 1.0),
            'ff_gain': 1.0,
            'train_u0': False,
            'use_u_rest': False,
        }

        return OmegaConf.create(cfg_dict)

    def _freeze_linear_params(self):
        """
        Freeze the internal weight/bias parameters since they are bypassed.
        This prevents the optimizer from wasting compute on unused parameters
        and avoids any accidental gradient flow through them.
        """
        neuron = self._neuron
        neuron.weight.requires_grad = False
        neuron.bias.requires_grad = False

        # Freeze recurrent weights if present (should be empty since use_recurrent=False)
        if hasattr(neuron, 'recurrent') and isinstance(neuron.recurrent, nn.Parameter):
            neuron.recurrent.requires_grad = False

    def forward(self, x):
        """
        Args:
            x: Tensor [T, B, C]
        Returns:
            Tensor [T, B, C]
        """
        # Transpose: [T, B, C] -> [B, T, C]
        x_btc = x.permute(1, 0, 2)

        # Dispatch based on neuron family:
        # EFAdLIF/SEAdLIF use layer_forward, BaseAdLIF use forward directly
        if isinstance(self._neuron, BaseAdLIF):
            # LiteAdLIF / CompiledLiteAdLIF: forward expects [B, T, C]
            out_btc = self._neuron(x_btc)
        else:
            # EFAdLIF / SEAdLIF: layer_forward expects [B, T, C]
            out_btc = self._neuron.layer_forward(x_btc)

        # Transpose back: [B, T, C] -> [T, B, C]
        return out_btc.permute(1, 0, 2)

    def apply_parameter_constraints(self):
        """Delegate to the underlying neuron's constraint enforcement."""
        self._neuron.apply_parameter_constraints()


def make_neuron(config, dim, tau=None, neuron_type=None):
    """
    Factory function that creates a neuron based on config.neuron_type.

    Args:
        config: Project Config object with neuron_type and related params.
        dim: Number of channels/features for this neuron.
        tau: Optional tau override. For LIFNode this becomes the tau parameter;
             for AdLIF variants it centers the tau_u_range initialization.

    Returns:
        nn.Module with interface: [T, B, C] -> [T, B, C]
    """
    neuron_type = neuron_type or getattr(config, 'neuron_type', 'lif')

    if neuron_type == 'lif':
        return LIFNode(
            tau=tau if tau is not None else config.init_tau,
            v_threshold=config.v_threshold,
            v_reset=config.v_reset,
            surrogate_function=config.surrogate_function,
            detach_reset=config.detach_reset,
            step_mode='m',
            decay_input=False,
            store_v_seq=False,
            backend=config.backend,
        )
    elif neuron_type == 'plif':
        return ChannelWisePLIFNode(dim, config, tau=tau)
    elif neuron_type == 'adlif':
        return AdLIFAdapter(EFAdLIF, dim, config, tau=tau)
    elif neuron_type == 'seadlif':
        return AdLIFAdapter(SEAdLIF, dim, config, tau=tau)
    elif neuron_type == 'lite_adlif':
        adlif_cls = CompiledLiteAdLIF if getattr(config, 'adlif_compile', False) else LiteAdLIF
        return AdLIFAdapter(adlif_cls, dim, config, tau=tau)
    else:
        raise ValueError(
            f"Unknown neuron_type: '{neuron_type}'. "
            f"Choose from ['lif', 'plif', 'adlif', 'seadlif', 'lite_adlif']"
        )


def apply_all_parameter_constraints(model):
    """
    Walk all modules in the model and enforce physical constraints on
    AdLIF parameters (tau clamping, threshold positivity, etc.).

    When neuron_type='lif', no modules have apply_parameter_constraints(),
    so this is a no-op.
    """
    for m in model.modules():
        if hasattr(m, 'apply_parameter_constraints') and callable(m.apply_parameter_constraints):
            m.apply_parameter_constraints()
