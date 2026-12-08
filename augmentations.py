import random

import torch


class PadOrTruncate:
    def __init__(self, target_length):
        self.target_length = target_length

    def __call__(self, waveform):
        # waveform: [1, T] or [T]
        if waveform.dim() == 2:
            waveform = waveform.squeeze(0)

        T = waveform.size(0)
        if T > self.target_length:
            return waveform[: self.target_length]
        elif T < self.target_length:
            pad = self.target_length - T
            return torch.nn.functional.pad(waveform, (0, pad))
        return waveform


class RandomRoll:
    def __init__(self, dims=(0,)):
        self.dims = dims

    def __call__(self, x):
        shift = random.randint(0, x.size(self.dims[0]) - 1)
        return torch.roll(x, shifts=shift, dims=self.dims)


class SpeedPerturbation:
    def __init__(self, rates=(0.9, 1.1), p=0.5):
        self.rates = rates
        self.p = p

    def __call__(self, waveform):
        if random.random() > self.p:
            return waveform
        rate = random.uniform(*self.rates)
        length = int(waveform.size(0) / rate)
        waveform = torch.nn.functional.interpolate(
            waveform.unsqueeze(0).unsqueeze(0), size=length, mode="linear", align_corners=False
        ).squeeze()
        return waveform
