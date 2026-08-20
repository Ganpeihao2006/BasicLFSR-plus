# FlatLight / BasicLFSR-plus 架构说明

> 静态架构图，只描述代码结构。未修改模型行为。

## 1. 顶层模块地图

```text
E:\BasicLFSR-plus
├── option.py                 # 命令行参数 + apply_ssr_angular_resolution
├── common.py                 # 训练/测试主循环、退化、指标调用
├── train_SSR.py              # EPIT_SSR 训练入口 (angRes 可配)
├── test_SSR.py               # EPIT_SSR 测试入口
├── train_SSR_LIIF.py         # EPIT_LIIF 可变倍率训练入口
├── test_SSR_LIIF.py          # EPIT_LIIF 固定浮点倍率测试
├── test_multi_scale_LIIF.py  # 多倍率 LIIF 测试
├── test_LF_LIIF.py           # 独立 per-view LIIF 推理（非 EPIT_LIIF）
├── Generate_Data_for_SSR_*.py# 生成 H5 训练/测试数据
├── model/
│   ├── SSR/EPIT_SSR.py       # EPIT-SSR 主干
│   ├── SSR/EPIT_LIIF.py      # EPIT + LIIF decoder
│   ├── SSR/cal_Params.py     # 参数/显存统计脚本
│   └── SSR/*.py              # 其他 SSR 基线模型
│   └── ASR/*.py              # 角超分模型
├── utils/
│   ├── utils_datasets.py     # 数据加载器
│   ├── utils.py              # 指标、颜色转换、patch 划分、日志
│   └── MultiDegradation.py   # 模糊/下采样/噪声退化
├── liif/                     # LIIF 参考实现与独立推理
├── tests/                    # Sparse-EPIT shape / smoke 测试
├── research/technical_notes/epit_3x3_code_audit.md
└── experiments/registry.csv  # 实验登记模板
```

## 2. 数据流

### 训练

```text
Generate_Data_for_SSR_Training.py
  -> data_for_training/SSR_5x5/<dataset>/*.h5  (LF: [3,5,5,H,W])

train_SSR.py / train_SSR_LIIF.py
  -> common.main()
     -> TrainSetDataLoader: 随机角/空间裁剪 + 增广 -> [3,angRes,angRes,Hp,Wp]
     -> LF_Blur + LF_Bicubic 生成退化输入
     -> get_model.forward -> out['SR']
     -> L1 loss（Y/Cb/Cr 全通道或仅 Y 视模型 loss 而定）
```

### 测试

```text
Generate_Data_for_SSR_Test.py
  -> data_for_test/SSR_9x9/<dataset>/*.h5  (LF: [3,9,9,H,W])

test_SSR.py / test_SSR_LIIF.py
  -> common.main_test()
     -> TestSetDataLoader: 中心裁 angRes_out_for_test 视角 -> [3,A,A,H,W]
     -> LF_Blur + LF_Bicubic
     -> LF_divide_integrate 切 patch -> 模型 -> 拼接
     -> cal_metrics: Y 通道 PSNR/SSIM/LPIPS
```

## 3. EPIT-SSR 结构

```text
lr [B,3,A,A,H,W]
  -> LF_rgb2ycbcr
  -> 取 Y 通道 [B,1,A,A,H,W]
  -> flatten views [B,1,A*A,H,W]
  -> Conv3d(1->64, (1,3,3)) conv_init0
  -> conv_init (3x Conv3d + LeakyReLU) + residual
  -> 5 x AltFilter + residual
  -> 空间重排 [B,64,A*H,A*W]
  -> Conv2d(64->64*s^2) -> PixelShuffle(s) -> Conv2d(64->1)
  -> [B,1,A,A,sH,sW]
  -> 加 bicubic baseline -> ycbcr2rgb
```

AltFilter 内的 EPI 排列：

- 水平 EPI：`b c (u v) h w -> b c (v w) u h`
- 垂直 EPI：`b c (u v) h w -> b c (u h) v w`

BasicTrans 在 EPI 序列上做带局部 mask 的多头自注意力，mask 窗口 `[angRes*2, 11]`。

## 4. EPIT-LIIF 结构

与 EPIT-SSR 共享 `conv_init0`、`conv_init`、5 个 `AltFilter` 特征提取部分，差别在解码器：

```text
EPIT 特征 [B,64,A*A,H,W]
  -> flatten views [B*A*A,64,H,W]
  -> LIIFDecoder(feat_dim=64):
        local_ensemble + feat_unfold(3x3) + cell_decode
        MLP hidden=(256,256,256,256), 输出 1 通道
  -> [B*A*A,1,h_out,w_out]
  -> 还原 [B,1,A,A,h_out,w_out]
```

`h_out=round(H*scale)`、`w_out=round(W*scale)`，支持 1.5/2.5/3.5 等浮点倍率。

## 5. 3x3 适配机制

1. `option.py` 的 `apply_ssr_angular_resolution(args)` 把 `angRes` 同步到 `angRes_in/out/_for_test`。
2. EPIT-SSR/EPIT-LIIF 只用 `args.angRes_in`，不写死 5。
3. 数据 loader 按 `angRes_in` / `angRes_out_for_test` 裁剪。
4. `create_dir` 按 `angRes` 隔离输出目录，避免 3x3 与 5x5 checkpoint/结果互相覆盖（`angRes==5` 保持原始目录命名以兼容 baseline）。

## 6. SAI / EPI 排列约定

- LF 张量：`[C, U, V, H, W]`。
- 视角展平顺序：row-major，`view_index = u*V + v`。
- H5 生成时由 `[U,V,H,W,C]` 转置为 `[C,U,V,H,W]`，与 loader 读取约定一致。
- 中心视角索引：`A//2`（方形 `A x A`）。

## 7. 依赖关系

- `common.py` 依赖 `option.args`、`utils.utils`、`utils.utils_datasets`、`utils.MultiDegradation`。
- 模型 `EPIT_SSR`/`EPIT_LIIF` 依赖 `utils.utils` 的颜色转换与插值、`einops.rearrange`。
- 指标依赖 `skimage`、`lpips`、`openpyxl`。
- 数据生成依赖 `h5py`、`scipy.io`。
