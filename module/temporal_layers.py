import torch.nn as nn


class TemporalBatchNorm1d(nn.BatchNorm1d):
    """BatchNorm1d for sequence tensors shaped [T, B, C]."""

    def forward(self, x):
        if x.dim() == 3:
            time_steps, batch_size, channels = x.shape
            x = x.reshape(time_steps * batch_size, channels)
            x = super().forward(x)
            return x.reshape(time_steps, batch_size, channels)

        return super().forward(x)
