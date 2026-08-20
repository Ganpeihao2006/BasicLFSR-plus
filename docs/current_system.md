# FlatLight / BasicLFSR-plus 当前系统技术审计

> 任务 D01，只读审计。结论口径：VERIFIED = 源码直接确认；INFERENCE = 由代码形状推理；HYPOTHESIS = 未实验。
> 未修改任何模型行为。

## 1. 项目当前状态

项目以 BasicLFSR-plus / EPIT 为上游基础，当前已完成两项工程改造：

1. EPIT 对 3x3 稀疏角分辨率输入适配（Sparse-EPIT）。
2. EPIT/BasicLFSR 与 LIIF 结合，支持连续/浮点倍率空间超分（EPIT_LIIF）。

核心配置通过 `option.py` 的 `--angRes` 控制，`--angRes 5` 保留原始 baseline，`--angRes 3` 走 3x3 Sparse-EPIT。

## 2. 数据加载入口

- 训练：`common.py:main()` -> `utils/utils_datasets.py:TrainSetDataLoader`。
- 测试/验证：`common.py:main()` / `main_test()` -> `utils/utils_datasets.py:MultiTestSetDataLoader` -> `TestSetDataLoader`。
- 每个 H5 样本的 key 为 `LF`，形状 `[C=3, U, V, H, W]`。

数据生成脚本：

- `Generate_Data_for_SSR_Training.py`：`--max_angRes` 默认 5，中心裁 5x5，切 patch 保存 H5。
- `Generate_Data_for_SSR_Test.py`：`--max_angRes` 默认 9，中心裁 9x9，整图保存 H5。
- 生成时把 `[U,V,H,W,C]` 转置为 `[C,U,V,H,W]`（`transpose((4,0,1,2,3))`）。

数据加载行为：

- 训练 loader `TrainSetDataLoader.__getitem__` 调 `random_crop(LF, angRes_in, patch_for_train*scale)`，从大 LF 随机裁 `angRes_in x angRes_in` 子窗口 + 空间 patch。
- 测试 loader `TestSetDataLoader.__getitem__` 取中心 `angRes_out_for_test x angRes_out_for_test` 视角，不切空间 patch。

## 3. EPIT 主干

`model/SSR/EPIT_SSR.py`：

- `get_model`：
  - `conv_init0`：`Conv3d(1,64,k=(1,3,3))`。
  - `conv_init`：3 层 `Conv3d(64,64,k=(1,3,3))` + LeakyReLU。
  - `altblock`：5 个 `AltFilter(angRes,64)`。
  - `upsampling`：`Conv2d(64,64*scale^2)` + `PixelShuffle(scale)` + `LeakyReLU` + `Conv2d(64,1)`。
- `AltFilter`：水平/垂直 EPI 各一次 `rearrange` + `BasicTrans` + `conv`，残差连接。
- `BasicTrans`：`Linear` + `LayerNorm` + `nn.MultiheadAttention(8 heads)` + feed-forward，带局部窗口 mask。
- `mask_field = [angRes*2, 11]`，注意 `angRes=3` 时窗口为 `[6,11]`，`angRes=5` 时窗口为 `[10,11]`。

关键：EPIT-SSR 的 `AltFilter`/`BasicTrans` 参数形状与 `angRes` 无关，`angRes` 只影响运行时的 `rearrange` 维度和 attention mask 窗口。因此 5x5 checkpoint 理论上可加载到 3x3（形状兼容），但感受野/注意力 pattern 会变化，需实验验证（INFERENCE）。

## 4. 当前 3x3 改动位置

| 文件 | 改动 |
|---|---|
| `option.py` | 增加 `--angRes`(默认 5)、`--angRes_in/out`、`--start_epoch`、`--scale_factor`、`--variable_scale` 等；增加 `apply_ssr_angular_resolution()`。 |
| `train_SSR.py` | 调 `apply_ssr_angular_resolution(args)`，统一 `angRes_in/out/_for_test`。 |
| `test_SSR.py` | 同上。 |
| `model/SSR/EPIT_SSR.py` | `get_model` 增加 `angRes_in` 正整数校验、输入 `u==v==angRes` 校验、整数 scale 校验。 |
| `utils/utils_datasets.py` | 训练/测试 loader 增加正角分辨率校验与裁剪边界校验。 |
| `utils/utils.py` | `create_dir` 用 `angRes` 区分输出目录（`angRes==5` 走 `SSR_<scale>x`，其他走 `SSR_<angRes>x<angRes>_<scale>x`）。 |
| `tests/test_sparse_epit_shapes.py` | 3x3/5x5 SAI 排列、水平/垂直 EPI roundtrip、输出 shape、错误 shape 拒绝。 |
| `tests/test_sparse_epit_inference_smoke.py` | 3x3/5x5 最小前向 smoke test。 |

未改：EPIT-SSR 的 `AltFilter`/`BasicTrans` 主体、LIIF decoder、退化模块 `MultiDegradation.py`、指标计算核心。

## 5. LIIF decoder 接入位置

`model/SSR/EPIT_LIIF.py`：

- `LIIFDecoder`：MLP 隐式函数，`local_ensemble=True`、`feat_unfold=True`、`cell_decode=True`，`hidden_list=(256,256,256,256)`，输出 Y 单通道。
- `get_model`：`conv_init0` + `conv_init` + 5 个 `AltFilter` + `LIIFDecoder(feat_dim=64)`。
- forward：先 bicubic 上采样到目标尺寸作为 baseline，EPIT 特征展平所有视角 `(b u v) c h w`，一次性 LIIF 查询，再 reshape 回 `b c u v h w` 做残差。

另外存在独立脚本 `test_LF_LIIF.py`，它走 `liif/models`（`edsr-baseline-liif.pth`）的 per-view LIIF 推理，与 `EPIT_LIIF` 不是同一模型，注意区分。

## 6. 训练 / 测试 / 指标入口

- 训练主循环：`common.py:main()`。
- 单 epoch 训练：`common.py:train()`。
- 测试：`common.py:test()` 与 `common.py:main_test()`。
- 指标：`utils/utils.py:cal_metrics()`，Y 通道上按视角计算 PSNR / SSIM / LPIPS，SSR 边界 `bd=0`，ASR 边界 `bd=22`。
- 退化：`utils/MultiDegradation.py` 的 `LF_Blur`（iso/aniso Gaussian）、`LF_Bicubic`（matlab 风格 bicubic 下采样）。
- 测试 patch 划分/拼接：`utils/utils.py:LF_divide_integrate`。

训练入口脚本：

- `train_SSR.py` -> EPIT_SSR，`scale_factor=4`。
- `train_SSR_LIIF.py` -> EPIT_LIIF，`variable_scale=True`，`scale_min=1.5`、`scale_max=4.0`。
- 测试：`test_SSR.py`、`test_SSR_LIIF.py`、`test_multi_scale_LIIF.py`。

## 7. 完整 tensor flow

约定 `A = angRes`，`B` 为 batch。

### EPIT-SSR（整数倍，PixelShuffle）

```text
输入 lr                [B,3,A,A,H,W]
rgb2ycbcr              [B,3,A,A,H,W]
bicubic baseline       [B,3,A,A,sH,sW]   s=scale(整数)
取 Y 通道并展平视角      [B,1,A*A,H,W]
conv_init0             [B,64,A*A,H,W]
conv_init + residual   [B,64,A*A,H,W]
5 x AltFilter:
  水平 EPI  [B,64,A*A,H,W] -> [B,64,(A*W),A,H] -> BasicTrans -> 还原 -> conv
  垂直 EPI  [B,64,A*A,H,W] -> [B,64,(A*H),A,W] -> BasicTrans -> 还原 -> conv
+ residual             [B,64,A*A,H,W]
空间重排               [B,64,A*H,A*W]
upsampling             [B,1,A*sH,A*sW]
还原视图               [B,1,A,A,sH,sW]
ycbcr2rgb              [B,3,A,A,sH,sW]   = out['SR']
```

### EPIT-LIIF（浮点倍率，LIIF decoder）

```text
输入 lr                [B,3,A,A,H,W]
h_out=round(H*s), w_out=round(W*s)   s=float
bicubic baseline       [B,3,A,A,h_out,w_out]
EPIT 特征              [B,64,A*A,H,W]
展平视角               [B*A*A,64,H,W]
LIIF decoder           [B*A*A,1,h_out,w_out]
还原视图               [B,1,A,A,h_out,w_out]
+ residual + ycbcr2rgb [B,3,A,A,h_out,w_out]
```

## 8. 已有功能与无法确认功能

### 已有功能（源码静态确认）

- EPIT-SSR 整数倍 SSR（PixelShuffle）。
- Sparse-EPIT 配置层 3x3 支持：`--angRes 3` 经 `apply_ssr_angular_resolution` 传播。
- 3x3/5x5 的 SAI row-major、水平/垂直 EPI roundtrip、输出 shape 测试（`tests/` 中存在）。
- 数据 loader 的中心视角裁剪（测试）与随机视角裁剪（训练）。
- EPIT_LIIF 的连续倍率 forward 路径（静态）。
- PSNR/SSIM/LPIPS 指标计算入口。

### 无法确认功能（无实验证据 / 本次未运行）

- 3x3 相对 5x5 / 单图 SR 的定量收益：无实验记录，属 HYPOTHESIS。
- EPIT_LIIF 训练收敛与重建质量：无可用 checkpoint，属 HYPOTHESIS。
- 真实 3x3 相机阵列、标定、同步：仓库内无对应数据/代码路径。
- 5x5 checkpoint 加载到 3x3 的实际效果：形状上兼容（INFERENCE），未验证。
- 本环境未能执行 `tests/`：`scikit-image`/`numpy` ABI 不匹配，导入 `skimage._shared.geometry` 报 `ValueError: numpy.dtype size changed`。这是依赖问题，不是测试代码失败。

## 9. 硬编码参数清单

### angRes / 角分辨率

- `option.py:21` `--angRes` 默认 5。
- `train_SSR_LIIF.py:5`、`test_SSR_LIIF.py:6`、`test_multi_scale_LIIF.py:12` 硬编码 `angRes=5`。
- `Generate_Data_for_SSR_Training.py:12` `--max_angRes` 默认 5。
- `Generate_Data_for_SSR_Test.py:13` `--max_angRes` 默认 9。
- `Generate_Data_for_ASR_Training.py:12` / `Test.py:12` 默认 7。
- `model/SSR/EPIT_SSR.py` 与 `EPIT_LIIF.py` 使用 `args.angRes_in`（参数化），各 5 个 `AltFilter`。
- 其他 SSR 模型写死 5：`DistgSSR.py`、`LFSSR_ATO.py`、`MLFSR.py`（`self.angRes=5`）。
- `model/SSR/resLF.py` 按 3/5/7/9 显式分支。

### scale_factor / 倍率

- `option.py:25` `--scale_factor` 默认 4.0；`scale_min=1.5`、`scale_max=4.0`。
- `train_SSR.py:15`、`test_SSR.py:14` 硬编码 `scale_factor=4`。
- `train_SSR_LIIF.py:23` `scale_factor=scale_max=4.0`，`variable_scale=True`。
- `test_SSR_LIIF.py:19` `scale_factor=1.5`。
- `test_multi_scale_LIIF.py:34` `SCALES=[1.5,2.5,3.5]`。
- EPIT-SSR 要求整数 scale（PixelShuffle），EPIT-LIIF 支持浮点 scale。

### view index / 中心视角

- `common.py:361,368` 用 `args.angRes_out_for_test // 2` 取中心视角。
- `utils/utils_datasets.py:125` 中心裁剪 `(U-angRes)//2:(U+angRes)//2`。
- `test_LF_LIIF.py:171,185` 用 `(U*V)//2` / `U//2,V//2` 取中心视角（独立 LIIF 管线）。
- ASR 角度采样因子：`common.py:261,315` `angFactor=(out-1)//(in-1)`。

## 10. 测试状态

- 已有：`tests/test_sparse_epit_shapes.py`、`tests/test_sparse_epit_inference_smoke.py`。
- 本次审计尝试运行 smoke test，但环境缺少 `einops` 后补充安装，随后因 `scikit-image`/`numpy` ABI 不匹配失败。测试未通过，也未判定代码错误。
