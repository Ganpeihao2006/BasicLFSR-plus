# FlatLight 训练配置

统一协议：`scale_factor = 2`，退化 `iso_gaussian sig=0`，bicubic 下采样，23 场景测试。

## 1. Original EPIT 5x5（进行中）

```bash
python train_SSR.py --angRes 5 --scale_factor 2 --batch_size 1 --epoch 10 --device cuda:0 --num_workers 0
```

- 状态：已启动，PID 88036。
- checkpoint：`log/SSR_2x/EPIT_SSR/checkpoints/`。

## 2. Sparse EPIT 3x3（待 5x5 结束后跑）

```bash
python train_SSR.py --angRes 3 --scale_factor 2 --batch_size 1 --epoch 10 --device cuda:0 --num_workers 0
```

- 复用 5x5 训练 H5，loader 会随机裁中心 3x3。
- checkpoint：`log/SSR_3x3_2.0x/EPIT_SSR/checkpoints/`。

## 3. Sparse EPIT+LIIF 3x3（待跑）

```bash
python scripts/train_SSR_LIIF_3x3_scale2.py --angRes 3 --scale_factor 2 --batch_size 1 --epoch 10 --device cuda:0 --num_workers 0
```

- 入口脚本：`scripts/train_SSR_LIIF_3x3_scale2.py`（固定倍率，非 variable_scale）。
- checkpoint：`log/SSR_3x3_2.0x/EPIT_LIIF/checkpoints/`。

## 4. Single-view baseline（已验证，无需训练）

```bash
python scripts/sisr_baseline.py --scale 2 --device cuda
```

- 使用 `liif/weights/edsr-baseline-liif.pth`。
- 已完成最小验证：64x64 -> 128x128 正常。

## 5. Multi-to-One EPIT 3x3（D03）

```bash
python train_SSR_M2O.py --angRes 3 --scale_factor 2 --batch_size 2 --epoch 80 --device cuda:0 --num_workers 0
```

- 入口：`train_SSR_M2O.py`（独立训练循环，输出仅中心视角 HR）。
- checkpoint：`log/SSR_3x3_2x/SparseEPIT_M2O/checkpoints/`。
- AutoDL：`bash scripts/autodl_train.sh SparseEPIT_M2O 3 2 80 8`。

## 训练加速优化（2026-08-20）

- LPIPS 模型缓存：`utils/utils.py` 的 `calculate_lpips` 改为复用同一模型，避免验证时每个视角都重新加载 VGG（原逻辑会让验证非常慢）。
- 退化搬到 GPU：`common.py` / `train_SSR_M2O.py` 先把 LF 移到 device 再做 blur + bicubic，减轻 CPU 瓶颈。
- Mixed precision：新增 `--use_amp`，训练用 autocast + GradScaler。EPIT_SSR / EPIT_LIIF / SparseEPIT_M2O 都支持。
- 默认 batch 调为 2：EPIT 注意力矩阵显存随 `batch x (angRes x patch)^2` 增长，batch 8 在 24G 卡上会 OOM。

推荐 AutoDL 命令（EPIT_SSR 5x5 scale2 + AMP）：

```bash
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
bash scripts/autodl_train.sh EPIT_SSR 5 2 80 4 amp
```

`amp` 是第 6 个可选参数；不传则保持 float32。
