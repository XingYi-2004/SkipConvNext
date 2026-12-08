# SpikConvNext

This repository contains the cleaned SpikConvNext implementation for speech event
classification. The original baseline code was SpikCommander; baseline-specific
models, backbones, old training scripts, caches, logs, and notebook checkpoints
have been removed so the repository focuses on the current method.

## Project Layout

```text
.
├── best_config_GSC_former.py          # GSC training configuration
├── best_config_SHD_former.py          # SHD training configuration
├── best_config_SSC_former.py          # SSC training configuration
├── datasets.py                        # SHD/SSC/GSC dataloaders and augmentations
├── main_former_v2_gsc_spikconvnext.py # GSC training entrypoint
├── main_former_v2_shd_spikconvnext.py # SHD training entrypoint
├── main_former_v2_ssc_spikconvnext.py # SSC training entrypoint
├── models/spikconvnext.py             # SpikConvNext model
├── module/spikconvnext_backbone.py    # SpikConvNext backbone blocks
├── module/neuron_adapter.py           # LIF/AdLIF neuron factory and constraints
└── test_performance.py                # Model complexity / energy estimate
```

Generated files such as datasets, checkpoints, logs, model-structure dumps,
plots, `__pycache__`, and notebook checkpoints are ignored by Git.

## Environment

Python 3.9 or newer is recommended.

Install PyTorch and the project dependencies:

```bash
bash env_install.sh
```

If you prefer manual installation:

```bash
pip install -r requirements.txt
```

SpikingJelly can be installed from PyPI or from source if your environment needs
a specific version. If installing from source, clone it outside this repository
or delete the source checkout after installation; a local `spikingjelly/` folder
in the project root will shadow the installed package.

```bash
git clone https://github.com/fangwei123456/spikingjelly.git
cd spikingjelly
python setup.py install --user
```

## Data

Create dataset directories before training:

```bash
mkdir -p Datasets/SHD Datasets/SSC Datasets/GSC
```

Then set `datasets_path` in the corresponding config file if your data is stored
elsewhere:

```python
# best_config_GSC_former.py
datasets_path = "Datasets/GSC"
```

## Training

Run the dataset-specific entrypoint:

```bash
python main_former_v2_gsc_spikconvnext.py
python main_former_v2_shd_spikconvnext.py
python main_former_v2_ssc_spikconvnext.py
```

For GSC, `wait_train_gsc.sh` waits for a GPU with low memory usage and then
starts training:

```bash
bash wait_train_gsc.sh
```

Training creates:

- `checkpoints/<dataset>/` for best accuracy/loss weights.
- `logs/logging/<dataset>/` for training logs.
- `model_structure/<dataset>/` for text dumps of the model structure.
- `Accuracy_*.png` when `make_plot = True`.

These outputs are runtime artifacts and are intentionally ignored.

## Evaluation Utilities

Estimate model parameters, FLOPs, SOPs, and energy:

```bash
python test_performance.py
```

## Optimization Notes

The current backbone includes KWS-oriented DSP/dynamical-system optimizations:

- `EnergyAdaptiveScaleRouting` replaces temporal global-average routing with
  max-energy pooling by default, preserving short keyword-trigger responses.
- Resonant branches use `branch_neuron_type = "plif"` by default. This maps each
  channel to a learnable membrane decay in `ChannelWisePLIFNode`, acting as a
  lightweight adaptive IIR filter bank.
- Branch time constants are initialized by dilation scale through
  `branch_tau_step`, so longer receptive-field branches start with slower
  dynamics.
- `SCRMLP` uses `scrmlp_expansion_ratio = 2` by default and applies channel
  shuffle after partial temporal convolution to mix processed and identity
  frequency bands before projection.

## Experiment Log

### GSC Architecture Summary From `logs/logging`

本节汇总 `/media/lijin/SkipConvNext/logs/logging/gsc/*.log` 中已经落盘的
GSC 实验。除特别注明外，默认配置为 `seed=312`、`hop_length=80`、
`lr_w=0.002`、`weight_decay=0.005`、`t_max=40`、`n_mels=140`、
`n_hidden_neurons=256`。`Best Test Acc` 是训练日志中持续记录的历史最好
测试集准确率。

| ID | Model / Architecture | Key Settings | Depth | Batch | Params | Epochs Logged | Best Valid Acc | Best Test Acc | Final Valid / Test | Source Log |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| GSC-01 | SpikConvNext ASR2 + lightweight SCRMLP, LIF | `dilation=[1,4,7]`, original ASR2 LIF path | 2 | 1024 | 1.545472M | 300 | 96.24% | 95.94% | 96.12% / 95.75% | `logs/logging/gsc/gsc-Apr-28-2026_17-55-25-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max40-dilation_rates[1, 4, 7].log` |
| GSC-02 | SpikConvNext KWS-PLIF optimized ASR2 | `branch_neuron_type=plif`, `routing_pooling=max`, `scrmlp_expansion_ratio=2` | 2 | 1024 | 1.003776M | 300 | 95.96% | 95.77% | 95.77% / 95.55% | `logs/logging/gsc/gsc-Apr-28-2026_20-03-08-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max40-dilation_rates[1, 4, 7].log` |
| GSC-03 | SpikConvNext no-ResonantBranch ablation | `disable_resonant_branch=True`, `branch_neuron_type=plif`, `routing_pooling=max`, `scrmlp_expansion_ratio=2` | 2 | 1024 | 0.922880M | 300 | 95.79% | 95.46% | 95.64% / 95.32% | `logs/logging/gsc/gsc-Apr-29-2026_00-53-35-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max40-dilation_rates[1, 4, 7].log` |
| GSC-04 | SpikConvNext no-ResonantBranch ablation | same as GSC-03; repeated deterministic run | 2 | 1024 | 0.922880M | 300 | 95.79% | 95.46% | 95.64% / 95.32% | `logs/logging/gsc/gsc-Apr-29-2026_01-31-38-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max40-dilation_rates[1, 4, 7].log` |
| GSC-05 | SpikConvNext no-ResonantBranch deeper ablation | `disable_resonant_branch=True`, depth increased to 4 | 4 | 1024 | 1.732352M | 300 | 96.02% | 95.71% | 95.60% / 95.30% | `logs/logging/gsc/gsc-Apr-29-2026_01-51-43-seed312-depth4-hop_length80-lr0.002-decay0.005-t_max40-dilation_rates[1, 4, 7].log` |
| GSC-06 | SpikCommander original MSTASA/SCRMLP | original SCommander reproduction, `block_type=mstasa` | 2 | 1024 | 2.127968M | 300 | 96.91% | 96.68% | 96.63% / 96.18% | `logs/logging/gsc/gsc-Apr-29-2026_11-32-15-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max40-dilation_ratesmstasa.log` |
| GSC-07 | SpikCommander Efficient MSTASA/SCRMLP | moving-sum local aggregation, PLIF Q/K/V and V-branch, compressed projection | 2 | 256 | 1.730670M | 300 | 96.30% | 96.25% | 95.88% / 95.65% | `logs/logging/gsc/gsc-Apr-29-2026_15-57-05-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max40-dilation_ratesmstasa.log` |
| GSC-08 | SpikCommander Efficient MSTASA/SCRMLP | same as GSC-07, fairer batch-size run | 2 | 1024 | 1.730670M | 300 | 96.32% | 96.24% | 96.13% / 95.84% | `logs/logging/gsc/gsc-Apr-29-2026_23-16-04-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max40-dilation_ratesmstasa.log` |
| GSC-09 | SpikConvNext ASR2 + lightweight SCRMLP, LIF | pre-PLIF LIF depth ablation, `dilation=[1,4,7]`, `scheduler=step` | 3 | 1024 | 2.261504M | 300 | 95.85% | 95.86% | 95.70% / 95.69% | `../SkipConvNext_lif_best/logs/logging/gsc/gsc-Apr-30-2026_19-45-59-seed312-depth3-hop_length80-lr0.002-decay0.005-t_max40-dilation_rates[1, 4, 7].log` |
| GSC-10 | SpikConvNext ASR2 + lightweight SCRMLP, LIF | pre-PLIF LIF best-depth run, `dilation=[1,4,7]`, `scheduler=cosine`, `mlp_ratio=4` | 2 | 1024 | 1.545472M | 300 | 96.55% | 96.42% | 96.08% / 96.10% | `../SkipConvNext_lif_best/logs/logging/gsc/gsc-May-02-2026_22-17-28-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max40-dilation_rates[1, 4, 7].log` |
| GSC-11 | SpikConvNext ASR2 + lightweight SCRMLP, LIF | same as GSC-10, weaker dropout: `dropout_l=0.05`, `dropout_p=0.05` | 2 | 1024 | 1.545472M | 300 | 96.79% | 96.46% | 96.00% / 95.94% | `../SkipConvNext_lif_best/logs/logging/gsc/gsc-May-03-2026_23-42-03-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max40-dilation_rates[1, 4, 7].log` |
| GSC-12 | SpikConvNext ASR2 + lightweight SCRMLP, LIF | same as GSC-11, weaker SpecAugment: `F=8`, `pS=0.15` | 2 | 1024 | 1.545472M | 300 | 96.26% | 95.99% | 95.94% / 95.52% | `../SkipConvNext_lif_best/logs/logging/gsc/gsc-May-04-2026_08-16-09-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max40-dilation_rates[1, 4, 7].log` |
| GSC-13 | SpikConvNext ASR2 + lightweight SCRMLP, LIF | same as GSC-10, intermediate dropout: `dropout_l=0.075`, `dropout_p=0.075` | 2 | 1024 | 1.545472M | 300 | 96.72% | 96.41% | 96.46% / 96.06% | `../SkipConvNext_lif_best/logs/logging/gsc/gsc-May-04-2026_17-05-58-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max40-dilation_rates[1, 4, 7].log` |
| GSC-14 | SpikConvNext ASR2 + lightweight SCRMLP, LIF | asymmetric dropout request: `dropout_l=0.05`, `dropout_p=0.075`; effective path matches GSC-11 | 2 | 1024 | 1.545472M | 300 | 96.79% | 96.46% | 96.00% / 95.94% | `../SkipConvNext_lif_best/logs/logging/gsc/gsc-May-04-2026_22-40-37-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max40-dilation_rates[1, 4, 7].log` |
| GSC-15 | SpikConvNext ASR2 + lightweight SCRMLP, LIF | asymmetric dropout request: `dropout_l=0.075`, `dropout_p=0.05`; effective path matches GSC-13 | 2 | 1024 | 1.545472M | 300 | 96.72% | 96.41% | 96.46% / 96.06% | `../SkipConvNext_lif_best/logs/logging/gsc/gsc-May-04-2026_22-56-05-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max40-dilation_rates[1, 4, 7].log` |
| GSC-16 | SpikConvNext ASR2 + lightweight SCRMLP, LIF | long cosine tail: `T_max=300`, `eta_min=2e-5`, `dropout_l=0.05`, original SpecAugment | 2 | 1024 | 1.545472M | 300 | 96.75% | 96.45% | 96.37% / 96.15% | `../SkipConvNext_lif_best/logs/logging/gsc/gsc-May-05-2026_12-57-36-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max300-dilation_rates[1, 4, 7].log` |
| GSC-17 | SpikConvNext ASR2 + lightweight SCRMLP, LIF | long cosine to zero: `T_max=300`, `eta_min=0`, `dropout_l=0.05`, original SpecAugment | 2 | 1024 | 1.545472M | 300 | 96.65% | 96.56% | 96.49% / 96.38% | `../SkipConvNext_lif_best/logs/logging/gsc/gsc-May-05-2026_13-01-46-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max300-dilation_rates[1, 4, 7].log` |
| GSC-18 | SpikConvNext ASR2 + lightweight SCRMLP, LIF | GSC-17 seed repeat: `seed=313`, `T_max=300`, `eta_min=0`, `dropout_l=0.05`, original SpecAugment | 2 | 1024 | 1.545472M | 300 | 96.68% | 96.45% | 96.68% / 96.26% | `../SkipConvNext_lif_best/logs/logging/gsc/gsc-May-05-2026_18-40-40-seed313-depth2-hop_length80-lr0.002-decay0.005-t_max300-dilation_rates[1, 4, 7].log` |
| GSC-19 | SpikConvNext ASR2 + lightweight SCRMLP, LIF | cosine neighborhood: `T_max=240`, `eta_min=0`, `dropout_l=0.05`, original SpecAugment | 2 | 1024 | 1.545472M | 300 | 96.72% | 96.53% | 96.51% / 96.01% | `../SkipConvNext_lif_best/logs/logging/gsc/gsc-May-05-2026_22-22-20-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max240-dilation_rates[1, 4, 7].log` |
| GSC-20 | SpikConvNext ASR2 + lightweight SCRMLP, LIF | cosine neighborhood: `T_max=360`, `eta_min=0`, `dropout_l=0.05`, original SpecAugment | 2 | 1024 | 1.545472M | 300 | 96.61% | 96.50% | 96.44% / 96.37% | `../SkipConvNext_lif_best/logs/logging/gsc/gsc-May-05-2026_22-22-20-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max360-dilation_rates[1, 4, 7].log` |
| GSC-21 | SpikConvNext ASR2 + lightweight SCRMLP, LIF | best-test sweep: `T_max=270`, `eta_min=0`, `dropout_l=0.05`, original SpecAugment | 2 | 1024 | 1.545472M | 300 | 96.70% | 96.43% | 96.47% / 96.40% | `../SkipConvNext_lif_best/logs/logging/gsc/gsc-May-06-2026_10-57-14-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max270-dilation_rates[1, 4, 7].log` |
| GSC-22 | SpikConvNext ASR2 + lightweight SCRMLP, LIF | best-test sweep: `T_max=285`, `eta_min=0`, `dropout_l=0.05`, original SpecAugment | 2 | 1024 | 1.545472M | 300 | 96.60% | 96.42% | 96.40% / 96.23% | `../SkipConvNext_lif_best/logs/logging/gsc/gsc-May-06-2026_10-57-14-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max285-dilation_rates[1, 4, 7].log` |
| GSC-23 | SpikConvNext ASR2 + lightweight SCRMLP, LIF | architecture ablation: residual gate plus LayerScale, `T_max=300`, `eta_min=0`, `scrmlp_expansion_ratio=4` | 2 | 1024 | 1.548544M | 300 | 96.56% | 96.34% | 96.47% / 96.12% | `logs/runs/gsc_lif_preplif_arch_gate_res_ls_mlp4_t300_eta0__depth2_gpu1_20260506_184056.log` |
| GSC-24 | SpikConvNext ASR2 + lightweight SCRMLP, LIF | architecture ablation: residual gate only, LayerScale disabled, `T_max=300`, `eta_min=0`, `scrmlp_expansion_ratio=4` | 2 | 1024 | 1.547520M | 300 | 96.61% | 96.37% | 96.51% / 96.29% | `logs/runs/gsc_lif_preplif_arch_gate_res_only_mlp4_t300_eta0__depth2_gpu1_20260507_005926.log` |

Smoke / failed-start logs kept for traceability but not used as final results:

- `logs/logging/gsc/gsc-Apr-29-2026_10-19-12-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max40-dilation_ratesmstasa.log`:
  SpikCommander smoke failed before an epoch metric was logged.
- `logs/logging/gsc/gsc-Apr-29-2026_10-20-09-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max40-dilation_ratesmstasa.log`:
  SpikCommander 1-batch smoke; model size `2.127968M`.
- `logs/logging/gsc/gsc-Apr-29-2026_12-06-21-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max40-dilation_ratesmstasa.log`:
  Efficient SpikCommander 1-batch smoke; model size `1.730670M`.

### Observations

- 当前日志中 **最好的 GSC 结果** 仍是原版 SpikCommander:
  `Best Valid Acc = 96.91%`, `Best Test Acc = 96.68%`。
- SpikConvNext/ASR2 LIF 路线在 1.545472M 参数下达到
  `96.24% / 95.94%`，明显小于 SpikCommander，但测试精度仍低约
  `0.74%`。
- 在相同参数量下，将 scheduler 从 `step` 改为 `cosine` 后，
  SpikConvNext/ASR2 LIF 提升到 `96.55% / 96.42%`，Best Test 比 step
  baseline 高 `0.48%`。这说明当前瓶颈更偏训练策略，而不是继续加深模型。
- 在 cosine 基线上降低 dropout 到 `0.05/0.05` 后，Best Valid 提升到
  `96.79%`，Best Test 小幅提升到 `96.46%`。这说明较弱 dropout 有正向信号，
  但 Test 仍比 SpikCommander 原版低 `0.22%`，且最后一轮回落到
  `95.94%`，后期稳定性仍需要继续优化。
- 在 GSC-11 基础上弱化 SpecAugment 到 `F=8`, `pS=0.15` 后，Best Test
  下降到 `95.99%`，Final Test 下降到 `95.52%`。同时 Train Acc 后期达到
  `98%+`，说明增强减弱过多会导致过拟合；当前不应继续沿弱增强方向推进。
- 中间 dropout `0.075/0.075` 的 Best Test 为 `96.41%`，略低于 GSC-11
  的 `96.46%`，但 Final Test 回到 `96.06%`，后 10 轮 Test 均值为
  `96.137%`，比 GSC-11 的 `96.113%` 稍稳。它是稳定性折中点，但不是新的
  best-test 配置。
- 非对称 dropout 两组没有产生新结果：GSC-14 与 GSC-11 完全一致，
  GSC-15 与 GSC-13 完全一致。代码检查显示当前 SpikConvNext 路径实际使用
  `config.dropout_l`，而 `config.dropout_p` 没有接入主干模块。因此后续不应继续
  扫 `dropout_p`，除非先修改模型实现使其真正生效。
- Cosine 行为消融给出了新的最好 SpikConvNext LIF 结果。将周期拉长到
  `T_max=300` 且保持 `eta_min=2e-5` 时，GSC-16 的 Best Test 为
  `96.45%`，与 GSC-11 的 `96.46%` 基本持平，但 Final Test 提升到
  `96.15%`，后 10 轮 Test 均值为 `96.199%`，后期稳定性好于 GSC-11。
  继续把 `eta_min` 降到 `0` 后，GSC-17 的 Best Test 达到 `96.56%`，
  Final Test 为 `96.38%`，后 10 轮 Test 均值为 `96.278%`。这是当前
  SpikConvNext LIF 路线的新最好结果。
- GSC-17 相比原版 SpikCommander 仍低 `0.12%` Best Test
  (`96.56%` vs `96.68%`)，但参数量从 `2.127968M` 降到 `1.545472M`，
  约减少 `27.4%`。相比此前最佳 SpikConvNext GSC-11，Best Test 提升
  `0.10%`，Final Test 提升 `0.44%`，说明主要收益来自更合理的后期学习率行为。
- GSC-18 对 GSC-17 做了 seed=313 复跑，Best Test 为 `96.45%`，Final Test
  为 `96.26%`，后 10 轮 Test 均值为 `96.300%`。这说明 GSC-17 的
  `96.56%` 存在 seed 方差，不能只凭单次运行宣称已经稳定超过 `96.5%`；
  但 `T_max=300, eta_min=0` 的后期稳定性仍然成立，seed=313 的 Final Test
  也高于 GSC-11/GSC-13。
- `T_max` 邻域扫描显示，`T_max=240` 的 GSC-19 Best Test 为 `96.53%`，
  接近但没有超过 GSC-17；它的 Final Test 回落到 `96.01%`，说明更短周期
  后期退火过深，best 可以冲高但 final 不稳。`T_max=360` 的 GSC-20 Best
  Test 为 `96.50%`，Final Test 为 `96.37%`，后 10 轮 Test 均值为
  `96.358%`，是目前最后阶段最稳的 scheduler 设置之一。整体看 `T_max`
  取 `300-360` 更合理，`240` 不应作为最终配置。
- 按“只追求 Best Test”的目标继续细扫 `T_max=270/285` 后，GSC-21/GSC-22
  分别只有 `96.43%` 和 `96.42%`，均低于 GSC-19 的 `96.53%` 和 GSC-17
  的 `96.56%`。因此 Best Test 导向下，当前有效区间不是 `270-285`；
  已完成结果中最强仍是 `T_max=300`，次强是 `T_max=240`。
- 新增的 gate 结构消融没有超过 GSC-17。GSC-23 同时打开 residual gate 和
  LayerScale 后 Best Test 只有 `96.34%`，Final Test 为 `96.12%`；GSC-24
  只保留 residual gate、关闭 LayerScale 后恢复到 `96.37%` Best Test 和
  `96.29%` Final Test，但仍低于 GSC-17 的 `96.56%`。因此 LayerScale
  在当前设置下是负收益，hard gate 也不是当前主要瓶颈。
- 将 pre-PLIF LIF 从 depth=2 加深到 depth=3 后，参数量升至
  `2.261504M`，但结果只有 `95.85% / 95.86%`，没有超过 depth=2。
  该消融说明当前 GSC 设置下继续加深不是有效方向。
- KWS-PLIF 优化版进一步降参到 1.003776M，但本轮日志中性能下降到
  `95.96% / 95.77%`，说明该 PLIF/energy-routing 组合没有带来正向收益。
- 去掉 `ResonantBranch` 后 depth=2 的模型进一步降到 0.922880M，但性能降到
  `95.79% / 95.46%`。将 no-ResonantBranch 版本加深到 depth=4 后，
  validation 回到 `96.02%`，但 test 只有 `95.71%`，仍低于原 ASR2 LIF。
- Efficient SpikCommander 将参数从 2.127968M 降到 1.730670M，约减少
  `18.7%`。在 batch=256 和 batch=1024 两次正式日志中，best test 分别为
  `96.25%` 和 `96.24%`，均低于原版 SpikCommander 的 `96.68%`。
- 对当前日志而言，轻量化方向能显著减参，但还没有找到同时超过
  SpikCommander 原版精度的结构。

### Next Experiment Plan

The next tuning round should keep the current best SpikConvNext LIF backbone fixed:
`depth=2`, `ASR2`, `dilation=[1,4,7]`, `reduction=8`, `mlp_ratio=4`,
`batch_size=1024`, `lr_w=0.002`, `weight_decay=0.005`, `scheduler=cosine`,
`eta_min=0`. Since the active goal is Best Test only, use GSC-17 (`T_max=300`,
Best Test `96.56%`) as the target to beat and GSC-19 (`T_max=240`, Best Test
`96.53%`) as the lower-period reference. Final accuracy and last-epoch stability
are secondary.

Priority experiments:

| Priority | Experiment | Goal | Success Criterion |
| ---: | --- | --- | --- |
| 1 | ASR routing `mean -> max` | Preserve local keyword energy peaks in branch routing while keeping GSC-17 unchanged elsewhere | Best Test > 96.56% |
| 2 | ASR routing `mean -> rms` | Test smoother short-time energy routing after max pooling result is known | Best Test > 96.56% |
| 3 | `T_max=255/315, eta_min=0` | Resume scheduler neighborhood only if routing does not improve the peak | Best Test > 96.56% |
| 4 | Minimal PLIF ablation only inside SCRMLP | Re-test adaptive neuron dynamics without reintroducing ResonantBranch | Improve over GSC-17 without parameter blow-up |

Do not prioritize deeper `depth=3/4` runs or full PLIF/ResonantBranch rewrites until
the scheduler, dropout, and augmentation axes are exhausted. GSC-09 already shows that
depth alone is not an efficient path. The scheduler axis is still the most productive
direction, but the search should now optimize peak Best Test rather than final
stability.
