import torch
from spikingjelly.activation_based import functional
from thop import profile

from best_config_GSC_former import Config as GSCTConfig
from models.spikconvnext import SpikConvNext

# ================================
# Energy model (典型文献参数)
# ================================
ENERGY_MAC = 3.2e-12  # J per MAC (GPU approx)
ENERGY_SOP = 0.9e-12  # J per spike op (neuromorphic approx)


def count_sops(spike_tensor):
    """
    spike_tensor: (T, B, C) or (B, T, C)
    假设 spike 已经是 0/1
    """
    return spike_tensor.sum().item()


def estimate_energy(flops, sops):
    """
    flops: total FLOPs
    sops: total spike ops
    """
    energy_joule = flops * ENERGY_MAC + sops * ENERGY_SOP
    return energy_joule * 1e3  # mJ


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ================================
    # Load config & model
    # ================================
    config = GSCTConfig()
    model = SpikConvNext(config).to(device)
    model.eval()

    # ================================
    # Dummy input (与训练一致)
    # ================================
    B = 1  # FLOPs 通常用 batch=1
    T = 101
    F = config.n_mels

    x = torch.randn(B, T, F).to(device)

    # ================================
    # Params
    # ================================
    params = sum(p.numel() for p in model.parameters())
    params_m = params / 1e6

    # ================================
    # FLOPs (THOP)
    # ================================
    functional.reset_net(model)

    flops, _ = profile(
        model,
        inputs=(x,),  # ❗ 必须是 tuple
        verbose=False,
    )

    functional.reset_net(model)

    # ================================
    # SOPs (Spiking Ops)
    # ================================
    with torch.no_grad():
        out = model(x)
        functional.reset_net(model)

    # 如果输出不是 spike，需要阈值化
    if out.dtype != torch.bool:
        spike_out = (out > 0).float()
    else:
        spike_out = out.float()

    sops = count_sops(spike_out)

    # ================================
    # Energy
    # ================================
    energy_mj = estimate_energy(flops, sops)

    # ================================
    # Print results
    # ================================
    print("\n========== Model Complexity ==========")
    print(f"Params : {params_m:.3f} M")
    print(f"FLOPs  : {flops / 1e9:.3f} G")
    print(f"SOPs   : {sops / 1e9:.3f} G")
    print(f"Energy : {energy_mj:.3f} mJ")
    print("======================================\n")


if __name__ == "__main__":
    main()
