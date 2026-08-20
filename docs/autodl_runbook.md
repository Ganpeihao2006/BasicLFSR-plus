# AutoDL 复现与训练手册（FlatLight / BasicLFSR-plus）

目标：在 AutoDL 大显存 GPU 上完成 5x5 基线训练，并方便后续继续 3x3、LIIF 和评测。

## 0. 实例选择

- GPU：显存 24 GB 以上（RTX 4090 / 3090 / A100）。
- 镜像：选 AutoDL 预装的 PyTorch 2.x + CUDA 镜像。
- 数据盘：建议 100 GB 以上（原始 .mat 约 38 GB + 生成 H5 约 56 GB + checkpoint）。

## 1. 上传内容（本地准备）

只上传两类，不要上传已经生成的 H5：

1. 代码：整个 `E:\BasicLFSR-plus`，排除下面这些大/无关目录：
   - `datasets/`（单独传）
   - `data_for_training/`、`data_for_test/`（到 AutoDL 重新生成）
   - `log/`、`pth/`、`.git/`、`__pycache__/`、`*.zip`、`*.pdf`
2. 原始数据：`datasets/`（约 38 GB，.mat）。

本地可用 AutoDL 网页文件管理上传，或 `scp -r` 到实例公网地址。代码里已经包含本地修好的 `train_SSR.py`、`scripts/benchmark.py`、`scripts/train_SSR_LIIF_3x3_scale2.py` 等。

## 2. 环境安装（AutoDL 终端）

```bash
cd /root/autodl-tmp/  # 或你放置项目的目录
cd BasicLFSR-plus      # 你的项目目录名

pip install einops h5py scipy scikit-image openpyxl lpips imageio tqdm matplotlib \
  -i https://pypi.tuna.tsinghua.edu.cn/simple
```

注意：不要直接 `pip install -r requirements.txt`，因为里面 `mamba-ssm` 是 LFMamba 用的，EPIT 用不到，还可能编译失败。

## 3. 生成 H5（在 AutoDL 上）

```bash
python Generate_Data_for_SSR_Training.py \
  --max_angRes 5 --data_for training \
  --src_data_path ./datasets/ --save_data_path ./

python Generate_Data_for_SSR_Test.py \
  --max_angRes 9 --data_for test \
  --src_data_path ./datasets/ --save_data_path ./

mv data_for_training/SSR_5x5 data_for_training/SSR
mv data_for_test/SSR_9x9 data_for_test/SSR
```

生成后目录结构：

```text
data_for_training/SSR/<dataset>/*.h5   # 5x5 patch
data_for_test/SSR/<dataset>/*.h5       # 9x9 整图
```

## 4. 训练（用脚本，便于后续复用）

```bash
# 5x5 baseline, scale 2
bash scripts/autodl_train.sh EPIT_SSR 5 2 80 8

# Sparse 3x3, scale 2
bash scripts/autodl_train.sh EPIT_SSR 3 2 80 8

# Sparse 3x3 + LIIF, scale 2
bash scripts/autodl_train.sh EPIT_LIIF 3 2 80 8
```

参数顺序：`模型 角分辨率 倍率 epoch batch_size`。

checkpoint 位置：

- 5x5：`log/SSR_2x/EPIT_SSR/checkpoints/`
- 3x3：`log/SSR_3x3_2.0x/EPIT_SSR/checkpoints/`
- LIIF：`log/SSR_3x3_2.0x/EPIT_LIIF/checkpoints/`

## 5. 评测（AutoDL 或本地）

拿到 checkpoint 后，用统一 benchmark：

```bash
python scripts/benchmark.py \
  --model_name EPIT_SSR --angRes 5 --scale_factor 2 \
  --checkpoint log/SSR_2x/EPIT_SSR/checkpoints/EPIT_SSR_2.00x_SSR_epoch_XX_model.pth \
  --test_dir data_for_test/SSR --device cuda:0
```

Bicubic 基线无需权重：

```bash
python scripts/benchmark.py \
  --model_name Bicubic --angRes 5 --scale_factor 2 \
  --test_dir data_for_test/SSR --device cuda:0
```

单图 LIIF 基线：

```bash
python scripts/sisr_baseline.py --scale 2 --device cuda
```

## 6. 下载 checkpoint 回本地

用 AutoDL 文件管理下载，或从本地执行：

```bash
scp -r -P <端口> root@<实例地址>:/root/autodl-tmp/BasicLFSR-plus/log/ <本地目录>
```

回到本地后，把 checkpoint 放到 `E:\BasicLFSR-plus\log\...`，再在本地跑 `benchmark.py` 即可。
