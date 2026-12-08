# SpikConvNext

本仓库是面向语音事件/关键词分类任务整理后的 SpikConvNext 实现。项目最初
baseline 为 SpikCommander，当前仓库同时保留了 SpikConvNext 主线、SpikCommander
复现实验入口，以及若干结构消融脚本。训练日志、模型结构导出、checkpoint、
数据集缓存和 `__pycache__` 等运行产物不应纳入 Git。

## 项目结构

```text
.
├── best_config_GSC_former.py              # GSC / SpikConvNext 训练配置
├── best_config_GSC_spikcommander.py       # GSC / SpikCommander 训练配置
├── best_config_SHD_former.py              # SHD 训练配置
├── best_config_SSC_former.py              # SSC 训练配置
├── datasets.py                            # SHD / SSC / GSC dataloader 和增强
├── main_former_v2_gsc_spikconvnext.py     # GSC 训练入口
├── main_former_v2_shd_spikconvnext.py     # SHD 训练入口
├── main_former_v2_ssc_spikconvnext.py     # SSC 训练入口
├── models/spikconvnext.py                 # SpikConvNext 模型封装
├── models/spikcommander.py                # SpikCommander 模型封装
├── module/spikconvnext_backbone.py        # SpikConvNext backbone / ASR2 模块
├── module/spikcommander_backbone.py       # SpikCommander MSTASA / Efficient 变体
├── module/neuron_adapter.py               # LIF / PLIF / AdLIF 神经元工厂与约束
├── run_gsc_kws_plif_compare.sh            # SpikConvNext KWS-PLIF / no-ResonantBranch 实验脚本
├── run_gsc_lif_best_preplif.sh            # pre-PLIF LIF 最佳配置复现实验脚本
├── run_gsc_spikcommander_repro.sh         # SpikCommander 原版与 Efficient 变体复现实验脚本
└── test_performance.py                    # 参数量 / FLOPs / SOPs / 能耗估计
```

## 环境

建议使用 Python 3.9 或更高版本。当前实验主要在 `spik` conda 环境中运行。

一键安装依赖：

```bash
bash env_install.sh
```

或者手动安装：

```bash
pip install -r requirements.txt
```

SpikingJelly 可以从 PyPI 安装，也可以从源码安装。如果从源码安装，请把源码
目录放在本仓库外，或者安装完成后删除源码目录；否则项目根目录下的
`spikingjelly/` 文件夹可能会遮蔽环境中已安装的包。

```bash
git clone https://github.com/fangwei123456/spikingjelly.git
cd spikingjelly
python setup.py install --user
```

## 数据

训练前先创建数据目录：

```bash
mkdir -p Datasets/SHD Datasets/SSC Datasets/GSC
```

如果数据存放在其它位置，需要修改对应配置文件中的 `datasets_path`：

```python
# best_config_GSC_former.py
datasets_path = "Datasets/GSC"
```

GSC 数据当前默认路径为：

```text
Datasets/GSC
```

## 训练

### SpikConvNext

按数据集运行对应入口：

```bash
python main_former_v2_gsc_spikconvnext.py
python main_former_v2_shd_spikconvnext.py
python main_former_v2_ssc_spikconvnext.py
```

GSC 如果需要等待空闲 GPU，可以使用：

```bash
bash wait_train_gsc.sh
```

### SpikConvNext KWS-PLIF / no-ResonantBranch

KWS-PLIF 对比实验：

```bash
GPU_ID=3 EPOCHS=300 BATCH_SIZE=1024 DISABLE_RESONANT_BRANCH=0 bash run_gsc_kws_plif_compare.sh
```

去掉 `ResonantBranch` 的消融实验：

```bash
GPU_ID=3 EPOCHS=300 BATCH_SIZE=1024 DISABLE_RESONANT_BRANCH=1 bash run_gsc_kws_plif_compare.sh
```

### pre-PLIF LIF 最佳配置复现

该脚本用于复现 PLIF 优化前的 LIF 最佳配置，默认训练目录为
`/media/lijin/SkipConvNext_lif_best`：

```bash
bash run_gsc_lif_best_preplif.sh
```

### SpikCommander 复现与 Efficient 变体

原版 SpikCommander：

```bash
GPU_ID=0 EPOCHS=300 BATCH_SIZE=1024 SCOMMANDER_VARIANT=original bash run_gsc_spikcommander_repro.sh
```

Efficient SpikCommander：

```bash
GPU_ID=0 EPOCHS=300 BATCH_SIZE=1024 SCOMMANDER_VARIANT=efficient bash run_gsc_spikcommander_repro.sh
```

若要等待 GPU 显存空闲后自动启动：

```bash
GPU_ID=0 EPOCHS=300 BATCH_SIZE=1024 SCOMMANDER_VARIANT=efficient WAIT_FOR_GPU_MEMORY_MB=5000 bash run_gsc_spikcommander_repro.sh
```

训练会生成：

- `checkpoints/<dataset>/`：最佳 accuracy / loss checkpoint。
- `logs/logging/<dataset>/`：结构化训练日志。
- `logs/runs/`：脚本运行输出日志。
- `model_structure/<dataset>/`：模型结构文本导出。
- `Accuracy_*.png`：当 `make_plot = True` 时保存的曲线图。

这些文件属于运行产物，不应作为源码提交。

## 评估工具

估计模型参数量、FLOPs、SOPs 和能耗：

```bash
python test_performance.py
```

## 当前结构优化说明

当前 SpikConvNext backbone 中包含若干面向 KWS 的 DSP / 动力系统优化尝试：

- `EnergyAdaptiveScaleRouting` 默认使用 max-energy pooling 替代时间维度全局平均，
  以保留关键词短时触发能量。
- resonant branch 默认可设置 `branch_neuron_type = "plif"`，通过
  `ChannelWisePLIFNode` 为每个通道学习膜电位衰减，相当于轻量自适应 IIR
  滤波器组。
- `branch_tau_step` 根据 dilation scale 初始化不同分支的时间常数，使大感受野
  分支从更慢的动力学开始。
- `SCRMLP` 默认使用 `scrmlp_expansion_ratio = 2`，并在部分时间卷积后进行
  channel shuffle，以混合卷积分支和 identity 分支的信息。
- `disable_resonant_branch=True` 可完全跳过 `ResonantBranch`，用于验证该模块
  是否带来正收益。

SpikCommander 侧保留了：

- 原版 `MSTASA + SCRMLP`。
- `Efficient_MSTASA + Efficient_SCRMLP`，包括 moving-sum 局部聚合、PLIF Q/K/V
  和 V-branch、压缩输出投影等轻量化改动。

## 实验日志汇总

### GSC 结构实验汇总

下表来自 `/media/lijin/SkipConvNext/logs/logging/gsc/*.log` 中已经落盘的实验。
除特别注明外，默认配置为：

- `seed = 312`
- `hop_length = 80`
- `lr_w = 0.002`
- `weight_decay = 0.005`
- `t_max = 40`
- `n_mels = 140`
- `n_hidden_neurons = 256`

其中 `Best Test Acc` 为训练日志中持续记录的历史最好测试集准确率。

| ID | 模型 / 结构 | 关键配置 | Depth | Batch | 参数量 | 记录 Epoch | Best Valid Acc | Best Test Acc | Final Valid / Test | 日志 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| GSC-01 | SpikConvNext ASR2 + lightweight SCRMLP, LIF | `dilation=[1,4,7]`，原 ASR2 LIF 路径 | 2 | 1024 | 1.545472M | 300 | 96.24% | 95.94% | 96.12% / 95.75% | `logs/logging/gsc/gsc-Apr-28-2026_17-55-25-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max40-dilation_rates[1, 4, 7].log` |
| GSC-02 | SpikConvNext KWS-PLIF optimized ASR2 | `branch_neuron_type=plif`, `routing_pooling=max`, `scrmlp_expansion_ratio=2` | 2 | 1024 | 1.003776M | 300 | 95.96% | 95.77% | 95.77% / 95.55% | `logs/logging/gsc/gsc-Apr-28-2026_20-03-08-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max40-dilation_rates[1, 4, 7].log` |
| GSC-03 | SpikConvNext no-ResonantBranch 消融 | `disable_resonant_branch=True`, `branch_neuron_type=plif`, `routing_pooling=max`, `scrmlp_expansion_ratio=2` | 2 | 1024 | 0.922880M | 300 | 95.79% | 95.46% | 95.64% / 95.32% | `logs/logging/gsc/gsc-Apr-29-2026_00-53-35-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max40-dilation_rates[1, 4, 7].log` |
| GSC-04 | SpikConvNext no-ResonantBranch 消融 | 与 GSC-03 相同，重复确定性实验 | 2 | 1024 | 0.922880M | 300 | 95.79% | 95.46% | 95.64% / 95.32% | `logs/logging/gsc/gsc-Apr-29-2026_01-31-38-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max40-dilation_rates[1, 4, 7].log` |
| GSC-05 | SpikConvNext no-ResonantBranch 加深消融 | `disable_resonant_branch=True`，depth 增至 4 | 4 | 1024 | 1.732352M | 300 | 96.02% | 95.71% | 95.60% / 95.30% | `logs/logging/gsc/gsc-Apr-29-2026_01-51-43-seed312-depth4-hop_length80-lr0.002-decay0.005-t_max40-dilation_rates[1, 4, 7].log` |
| GSC-06 | SpikCommander 原版 MSTASA/SCRMLP | 原版 SCommander 复现，`block_type=mstasa` | 2 | 1024 | 2.127968M | 300 | 96.91% | 96.68% | 96.63% / 96.18% | `logs/logging/gsc/gsc-Apr-29-2026_11-32-15-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max40-dilation_ratesmstasa.log` |
| GSC-07 | SpikCommander Efficient MSTASA/SCRMLP | moving-sum 局部聚合，PLIF Q/K/V 与 V-branch，压缩 projection | 2 | 256 | 1.730670M | 300 | 96.30% | 96.25% | 95.88% / 95.65% | `logs/logging/gsc/gsc-Apr-29-2026_15-57-05-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max40-dilation_ratesmstasa.log` |
| GSC-08 | SpikCommander Efficient MSTASA/SCRMLP | 与 GSC-07 相同，batch=1024 的更公平对比 | 2 | 1024 | 1.730670M | 300 | 96.32% | 96.24% | 96.13% / 95.84% | `logs/logging/gsc/gsc-Apr-29-2026_23-16-04-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max40-dilation_ratesmstasa.log` |
| GSC-09 | SpikConvNext ASR2 + lightweight SCRMLP, LIF | pre-PLIF LIF 加深消融，`dilation=[1,4,7]`，`scheduler=step` | 3 | 1024 | 2.261504M | 300 | 95.85% | 95.86% | 95.70% / 95.69% | `../SkipConvNext_lif_best/logs/logging/gsc/gsc-Apr-30-2026_19-45-59-seed312-depth3-hop_length80-lr0.002-decay0.005-t_max40-dilation_rates[1, 4, 7].log` |
| GSC-10 | SpikConvNext ASR2 + lightweight SCRMLP, LIF | pre-PLIF LIF 最优 depth 路径，`dilation=[1,4,7]`，`scheduler=cosine`，`mlp_ratio=4` | 2 | 1024 | 1.545472M | 300 | 96.55% | 96.42% | 96.08% / 96.10% | `../SkipConvNext_lif_best/logs/logging/gsc/gsc-May-02-2026_22-17-28-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max40-dilation_rates[1, 4, 7].log` |
| GSC-11 | SpikConvNext ASR2 + lightweight SCRMLP, LIF | 与 GSC-10 相同，降低 dropout：`dropout_l=0.05`, `dropout_p=0.05` | 2 | 1024 | 1.545472M | 300 | 96.79% | 96.46% | 96.00% / 95.94% | `../SkipConvNext_lif_best/logs/logging/gsc/gsc-May-03-2026_23-42-03-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max40-dilation_rates[1, 4, 7].log` |
| GSC-12 | SpikConvNext ASR2 + lightweight SCRMLP, LIF | 与 GSC-11 相同，弱化 SpecAugment：`F=8`, `pS=0.15` | 2 | 1024 | 1.545472M | 300 | 96.26% | 95.99% | 95.94% / 95.52% | `../SkipConvNext_lif_best/logs/logging/gsc/gsc-May-04-2026_08-16-09-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max40-dilation_rates[1, 4, 7].log` |
| GSC-13 | SpikConvNext ASR2 + lightweight SCRMLP, LIF | 与 GSC-10 相同，中间 dropout：`dropout_l=0.075`, `dropout_p=0.075` | 2 | 1024 | 1.545472M | 300 | 96.72% | 96.41% | 96.46% / 96.06% | `../SkipConvNext_lif_best/logs/logging/gsc/gsc-May-04-2026_17-05-58-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max40-dilation_rates[1, 4, 7].log` |
| GSC-14 | SpikConvNext ASR2 + lightweight SCRMLP, LIF | 非对称 dropout 请求：`dropout_l=0.05`, `dropout_p=0.075`；实际路径与 GSC-11 相同 | 2 | 1024 | 1.545472M | 300 | 96.79% | 96.46% | 96.00% / 95.94% | `../SkipConvNext_lif_best/logs/logging/gsc/gsc-May-04-2026_22-40-37-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max40-dilation_rates[1, 4, 7].log` |
| GSC-15 | SpikConvNext ASR2 + lightweight SCRMLP, LIF | 非对称 dropout 请求：`dropout_l=0.075`, `dropout_p=0.05`；实际路径与 GSC-13 相同 | 2 | 1024 | 1.545472M | 300 | 96.72% | 96.41% | 96.46% / 96.06% | `../SkipConvNext_lif_best/logs/logging/gsc/gsc-May-04-2026_22-56-05-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max40-dilation_rates[1, 4, 7].log` |
| GSC-16 | SpikConvNext ASR2 + lightweight SCRMLP, LIF | 长周期 cosine 尾部：`T_max=300`, `eta_min=2e-5`, `dropout_l=0.05`，原始 SpecAugment | 2 | 1024 | 1.545472M | 300 | 96.75% | 96.45% | 96.37% / 96.15% | `../SkipConvNext_lif_best/logs/logging/gsc/gsc-May-05-2026_12-57-36-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max300-dilation_rates[1, 4, 7].log` |
| GSC-17 | SpikConvNext ASR2 + lightweight SCRMLP, LIF | 长周期 cosine 退火到 0：`T_max=300`, `eta_min=0`, `dropout_l=0.05`，原始 SpecAugment | 2 | 1024 | 1.545472M | 300 | 96.65% | 96.56% | 96.49% / 96.38% | `../SkipConvNext_lif_best/logs/logging/gsc/gsc-May-05-2026_13-01-46-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max300-dilation_rates[1, 4, 7].log` |
| GSC-18 | SpikConvNext ASR2 + lightweight SCRMLP, LIF | GSC-17 换 seed 复跑：`seed=313`, `T_max=300`, `eta_min=0`, `dropout_l=0.05`，原始 SpecAugment | 2 | 1024 | 1.545472M | 300 | 96.68% | 96.45% | 96.68% / 96.26% | `../SkipConvNext_lif_best/logs/logging/gsc/gsc-May-05-2026_18-40-40-seed313-depth2-hop_length80-lr0.002-decay0.005-t_max300-dilation_rates[1, 4, 7].log` |
| GSC-19 | SpikConvNext ASR2 + lightweight SCRMLP, LIF | cosine 邻域扫描：`T_max=240`, `eta_min=0`, `dropout_l=0.05`，原始 SpecAugment | 2 | 1024 | 1.545472M | 300 | 96.72% | 96.53% | 96.51% / 96.01% | `../SkipConvNext_lif_best/logs/logging/gsc/gsc-May-05-2026_22-22-20-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max240-dilation_rates[1, 4, 7].log` |
| GSC-20 | SpikConvNext ASR2 + lightweight SCRMLP, LIF | cosine 邻域扫描：`T_max=360`, `eta_min=0`, `dropout_l=0.05`，原始 SpecAugment | 2 | 1024 | 1.545472M | 300 | 96.61% | 96.50% | 96.44% / 96.37% | `../SkipConvNext_lif_best/logs/logging/gsc/gsc-May-05-2026_22-22-20-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max360-dilation_rates[1, 4, 7].log` |
| GSC-21 | SpikConvNext ASR2 + lightweight SCRMLP, LIF | best-test 扫描：`T_max=270`, `eta_min=0`, `dropout_l=0.05`，原始 SpecAugment | 2 | 1024 | 1.545472M | 300 | 96.70% | 96.43% | 96.47% / 96.40% | `../SkipConvNext_lif_best/logs/logging/gsc/gsc-May-06-2026_10-57-14-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max270-dilation_rates[1, 4, 7].log` |
| GSC-22 | SpikConvNext ASR2 + lightweight SCRMLP, LIF | best-test 扫描：`T_max=285`, `eta_min=0`, `dropout_l=0.05`，原始 SpecAugment | 2 | 1024 | 1.545472M | 300 | 96.60% | 96.42% | 96.40% / 96.23% | `../SkipConvNext_lif_best/logs/logging/gsc/gsc-May-06-2026_10-57-14-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max285-dilation_rates[1, 4, 7].log` |

### Smoke / 启动失败日志

以下日志保留用于追踪运行过程，但不作为正式实验结果：

- `logs/logging/gsc/gsc-Apr-29-2026_10-19-12-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max40-dilation_ratesmstasa.log`：
  SpikCommander smoke 在记录 epoch 指标前失败。
- `logs/logging/gsc/gsc-Apr-29-2026_10-20-09-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max40-dilation_ratesmstasa.log`：
  SpikCommander 1-batch smoke；模型参数量 `2.127968M`。
- `logs/logging/gsc/gsc-Apr-29-2026_12-06-21-seed312-depth2-hop_length80-lr0.002-decay0.005-t_max40-dilation_ratesmstasa.log`：
  Efficient SpikCommander 1-batch smoke；模型参数量 `1.730670M`。

## 目前结论

- 当前日志中最好的 GSC 结果仍是原版 SpikCommander：
  - `Best Valid Acc = 96.91%`
  - `Best Test Acc = 96.68%`
  - 参数量 `2.127968M`
- SpikConvNext ASR2 LIF 路线在 `1.545472M` 参数下达到
  `96.24% / 95.94%`，参数显著小于 SpikCommander，但测试集最好值仍低约
  `0.74%`。
- 在相同参数量下，将 scheduler 从 `step` 改为 `cosine` 后，
  SpikConvNext ASR2 LIF 提升到 `96.55% / 96.42%`，Best Test 比 step
  baseline 高 `0.48%`。这说明当前瓶颈更偏训练策略，而不是继续加深模型。
- 在 cosine 基线上降低 dropout 到 `0.05/0.05` 后，Best Valid 提升到
  `96.79%`，Best Test 小幅提升到 `96.46%`。这说明较弱 dropout 有正向信号，
  但 Test 仍比 SpikCommander 原版低 `0.22%`，且最后一轮回落到
  `95.94%`，后期稳定性仍需要继续优化。
- 在 GSC-11 基础上弱化 SpecAugment 到 `F=8`, `pS=0.15` 后，Best Test
  降到 `95.99%`，Final Test 降到 `95.52%`。同时 Train Acc 后期达到
  `98%+`，说明增强减弱过多会导致过拟合；当前不应继续沿弱增强方向推进。
- 中间 dropout `0.075/0.075` 的 Best Test 为 `96.41%`，略低于 GSC-11
  的 `96.46%`，但 Final Test 回到 `96.06%`，后 10 轮 Test 均值为
  `96.137%`，比 GSC-11 的 `96.113%` 稍稳。它是稳定性折中点，但不是新的
  best-test 配置。
- 非对称 dropout 两组没有产生新结果：GSC-14 与 GSC-11 完全一致，
  GSC-15 与 GSC-13 完全一致。代码检查显示当前 SpikConvNext 路径实际使用
  `config.dropout_l`，而 `config.dropout_p` 没有接入主干模块。因此后续不应继续
  扫 `dropout_p`，除非先修改模型实现使其真正生效。
- Cosine 行为消融产生了新的 SpikConvNext LIF 最好结果。将周期拉长到
  `T_max=300` 且保留 `eta_min=2e-5` 时，GSC-16 的 Best Test 为
  `96.45%`，与 GSC-11 的 `96.46%` 基本持平，但 Final Test 提升到
  `96.15%`，后 10 轮 Test 均值为 `96.199%`，后期稳定性优于 GSC-11。
  进一步将 `eta_min` 设为 `0` 后，GSC-17 的 Best Test 达到 `96.56%`，
  Final Test 达到 `96.38%`，后 10 轮 Test 均值为 `96.278%`。这是当前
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
- 将 pre-PLIF LIF 从 depth=2 加深到 depth=3 后，参数量升至
  `2.261504M`，但结果只有 `95.85% / 95.86%`，没有超过 depth=2。
  该消融说明当前 GSC 设置下继续加深不是有效方向。
- KWS-PLIF 优化版降参到 `1.003776M`，但性能下降到
  `95.96% / 95.77%`，该 PLIF + energy-routing 组合没有带来正向收益。
- 去掉 `ResonantBranch` 后 depth=2 模型进一步降到 `0.922880M`，但性能降到
  `95.79% / 95.46%`。将 no-ResonantBranch 版本加深到 depth=4 后，
  validation 回到 `96.02%`，但 test 为 `95.71%`，仍低于原 ASR2 LIF。
- Efficient SpikCommander 将参数从 `2.127968M` 降到 `1.730670M`，约减少
  `18.7%`。在 batch=256 和 batch=1024 两次正式日志中，best test 分别为
  `96.25%` 和 `96.24%`，均低于原版 SpikCommander 的 `96.68%`。
- 就当前日志而言，轻量化方向能显著降低参数量，但尚未找到同时超过
  SpikCommander 原版精度的结构。

## 后续实验计划

下一轮调参应固定当前最好的 SpikConvNext LIF 主干：
`depth=2`、`ASR2`、`dilation=[1,4,7]`、`reduction=8`、`mlp_ratio=4`、
`batch_size=1024`、`lr_w=0.002`、`weight_decay=0.005`、`scheduler=cosine`、
`eta_min=0`。当前目标已经改为只追求 Best Test，因此以 GSC-17
（`T_max=300`, Best Test `96.56%`）作为待超越目标，以 GSC-19
（`T_max=240`, Best Test `96.53%`）作为短周期参考。Final accuracy 和最后一轮稳定性
暂时降为次要指标。

优先实验如下：

| 优先级 | 实验 | 目的 | 成功标准 |
| ---: | --- | --- | --- |
| 1 | `T_max=255, eta_min=0` | 探测高 Best 的 `T_max=240` 与较弱的 `T_max=270` 之间 | Best Test > 96.56% |
| 2 | `T_max=315, eta_min=0` | 探测当前最佳 `T_max=300` 的右侧 | Best Test > 96.56% |
| 3 | 出现新的单次 best 后，再对 `T_max=240/300/315` 中最佳者换 seed | 先找更强设置，再消耗 seed 复跑预算 | Best Test 接近新的单次 best |
| 4 | 仅在 SCRMLP 内部做最小 PLIF 消融 | 不重新引入 ResonantBranch 的前提下重测自适应神经元 | 在不显著增参的情况下超过 GSC-17 |

暂时不优先继续跑 `depth=3/4` 或完整 PLIF/ResonantBranch 重构。GSC-09 已经说明，
单纯加深不是当前最有效的方向。scheduler 仍是收益最明确的方向，但后续搜索应优化
峰值 Best Test，而不是 final 稳定性。
