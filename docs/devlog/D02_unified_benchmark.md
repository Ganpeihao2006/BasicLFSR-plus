# D02 统一 benchmark

- 日期：2026-08-19 ~ 2026-08-20
- 状态：基本完成（EPIT 真实指标待 AutoDL checkpoint）

## 任务

建立统一 benchmark，支持 PSNR/SSIM/LPIPS/参数量/单张推理时间，自动 experiment_id，落盘 registry 与可视化。

## 交付物

- `scripts/benchmark.py`：合成 smoke 模式 + 真实 H5 测试模式，支持 `EPIT_SSR`/`EPIT_LIIF`/`Bicubic`。
- `scripts/sisr_baseline.py`：单图 EDSR-LIIF 基线（真实 23 场景）。
- `scripts/train_SSR_LIIF_3x3_scale2.py`：固定倍率 LIIF 训练入口。
- `scripts/autodl_train.sh`：AutoDL 训练包装。
- `docs/benchmark_protocol.md`、`docs/training_configs.md`、`docs/autodl_runbook.md`。
- `experiments/registry.csv` 已追加真实记录。

## 环境修复

- `numpy` 2.4.2 -> 1.26.4（修复 skimage/h5py/matplotlib ABI）。
- 安装 `einops`、`lpips 0.1.4`，下载 alex LPIPS 权重（233 MB）。

## 实际运行记录

| model_name | angRes | scale | 数据 | PSNR | SSIM | LPIPS |
|---|---|---|---|---|---|---|
| EPIT_SSR | 3 | 2 | synthetic smoke（随机权重） | 18.64 | 0.413 | NA |
| EPIT_LIIF | 3 | 1.5 | synthetic smoke（随机权重） | 43.39 | 0.999 | NA |
| Bicubic | 5 | 2 | 真实 23 场景 | 31.24 | 0.908 | 0.192 |
| SingleViewLIIF | 1 | 2 | 真实 23 场景（中心视角） | 34.83 | 0.946 | 0.072 |

注：smoke 两行为随机权重流水线验证，不是真实性能。

## 已知缺口

- EPIT 5x5 / 3x3 / LIIF 的真实 PSNR/SSIM/LPIPS 需要训练后的 checkpoint（已转 AutoDL）。
- `train_SSR.py` 曾缺 `data_list_for_train_single` 与 CLI scale 支持，已修复。
- 本地训练在 batch 2 时遇到内存分配失败，改用 batch 1 后稳定；最终训练转 AutoDL 大显存实例。
