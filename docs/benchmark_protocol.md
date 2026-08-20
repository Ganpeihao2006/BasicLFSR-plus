# FlatLight Benchmark 比较协议

统一所有模型在同一协议下评估，避免各跑各的无法比较。

## 固定设置

- 空间倍率：`scale_factor = 2`
- 退化：`blur_type = iso_gaussian`，`sig = 0.0`（无额外模糊），bicubic 下采样 `1/scale`
- 测试数据：`data_for_test/SSR/`，23 个场景，来自 EPFL / HCI_new / HCI_old / INRIA_Lytro / Stanford_Gantry
- 视角选取：从 9x9 测试 LF 中取中心 `angRes x angRes` 子块

## 四行模型的定义

| 行 | 模型 | angRes | 视角数 |
|---|---|---|---|
| Bicubic | bicubic 插值 | 5 | 5x5 |
| Original EPIT | EPIT_SSR | 5 | 5x5 |
| Sparse EPIT 3x3 | EPIT_SSR | 3 | 3x3 |
| Sparse EPIT+LIIF | EPIT_LIIF | 3 | 3x3 |
| Single-view baseline（补充） | EDSR-LIIF 单图 | 1 | 中心 1 视角 |

## 指标

- 只在 Y 通道计算，按所有视角平均。
- PSNR：`data_range = 1.0`。
- SSIM：`data_range = 1.0`，`gaussian_weights=True`。
- LPIPS：可选；使用 `alex` backbone，仅在权重可用时计算。
- 参数量：`sum(p.numel())`。
- 运行时：推理单次前向耗时（毫秒），记录设备和输入尺寸。

## 当前状态

- Bicubic：已用真实 23 场景测出（scale 2，5x5）。
- Original EPIT 5x5：scale 2 正在本地训练。
- Sparse EPIT 3x3：待训练。
- Sparse EPIT+LIIF：待训练。
- Single-view EDSR-LIIF：待验证。
