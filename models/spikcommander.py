import torch.nn as nn
from spikingjelly.activation_based import layer
from spikingjelly.activation_based.neuron import LIFNode, ParametricLIFNode
from torch.nn.init import xavier_uniform_

from module.conv import DepthwiseConv1d, PointwiseConv1d, Transpose
from module.spikcommander_backbone import Backbone
from module.temporal_layers import TemporalBatchNorm1d


class SEE(nn.Module):
    def __init__(self, config, kernel_size=7):
        super().__init__()
        self.config = config

        self.pwconv = PointwiseConv1d(
            config.n_inputs, config.n_hidden_neurons, stride=1, padding=0, bias=True
        )
        self.dwconv = DepthwiseConv1d(
            config.n_hidden_neurons,
            config.n_hidden_neurons,
            kernel_size,
            stride=1,
            padding=(kernel_size - 1) // 2,
            bias=config.use_dw_bias,
        )
        self.linear = layer.Linear(
            config.n_hidden_neurons, config.n_hidden_neurons, bias=False, step_mode='m'
        )

        if config.use_bn:
            self.bn1 = TemporalBatchNorm1d(config.n_hidden_neurons)
            self.bn2 = TemporalBatchNorm1d(config.n_hidden_neurons)

        if config.use_dp:
            self.dropout1 = layer.Dropout(config.dropout_l, step_mode='m')
            self.dropout2 = layer.Dropout(config.dropout_l, step_mode='m')

        self.trans1 = Transpose(0, 2, 1)
        self.trans2 = Transpose(2, 0, 1)

        if config.spike_mode == "lif":
            neuron_cls = LIFNode
            neuron_kwargs = {"tau": config.init_tau}
        else:
            neuron_cls = ParametricLIFNode
            neuron_kwargs = {"init_tau": config.init_tau}

        self.lif1 = neuron_cls(
            **neuron_kwargs,
            v_threshold=config.v_threshold,
            v_reset=config.v_reset,
            surrogate_function=config.surrogate_function,
            detach_reset=config.detach_reset,
            step_mode='m',
            decay_input=False,
            store_v_seq=False,
            backend=config.backend,
        )
        self.lif2 = neuron_cls(
            **neuron_kwargs,
            v_threshold=config.v_threshold,
            v_reset=config.v_reset,
            surrogate_function=config.surrogate_function,
            detach_reset=config.detach_reset,
            step_mode='m',
            decay_input=False,
            store_v_seq=False,
            backend=config.backend,
        )

    def forward(self, x):
        x = self.trans1(x)
        x = self.pwconv(x)
        x = self.dwconv(x)
        x = self.trans2(x)
        if self.config.use_bn:
            x = self.bn1(x)
        x = self.lif1(x)
        if self.config.use_dp:
            x = self.dropout1(x)
        x_res = x

        x = self.linear(x)
        if self.config.use_bn:
            x = self.bn2(x)
        x = self.lif2(x)
        if self.config.use_dp:
            x = self.dropout2(x)
        return x + x_res


class SpikCommander(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.see = SEE(config, kernel_size=7)
        self.blocks = nn.ModuleList(
            [
                Backbone(
                    config=config,
                    dim=config.n_hidden_neurons,
                    num_heads=config.num_heads,
                    init_tau=config.init_tau,
                    spike_mode=config.spike_mode,
                    layers=idx,
                )
                for idx in range(config.depths)
            ]
        )

        if config.use_dp:
            self.final_dp = layer.Dropout(config.dropout_l, step_mode='m')

        self.head = layer.Linear(
            config.n_hidden_neurons, config.n_outputs, bias=False, step_mode='m'
        )
        self._reset_parameters()

    def _reset_parameters(self):
        for parameter in self.parameters():
            if parameter.dim() > 1 and parameter.requires_grad:
                xavier_uniform_(parameter)

    def forward(self, x):
        x = self.see(x)
        for block in self.blocks:
            x = block(x)

        if self.config.use_dp:
            x = self.final_dp(x)
        return self.head(x)
