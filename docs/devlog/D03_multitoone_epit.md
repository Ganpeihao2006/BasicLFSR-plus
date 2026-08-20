# D03 Multi-to-One EPIT baseline (SparseEPIT_M2O)

- 日期：2026-08-20
- 状态：代码完成 + shape/backward smoke 通过；真实训练待 AutoDL

## 目标

输入 3x3 共 9 个 LR views，只重建中心视角 HR 图像。

约束遵守：复用 Sparse EPIT encoder；不加 camera geometry / confidence；固定倍率 decoder；GT 为中心视角 HR；原 LFSSR 模型未改动。

## A. 当前 9-view 输出在哪产生

`model/SSR/EPIT_SSR.py` 中，encoder 输出 `[B,64,(u*v),H,W]` 后先做 space-to-depth 重排：

```python
buffer = rearrange(buffer, 'b c (u v) h w -> b c (u h) (v w)')
y = self.upsampling(buffer)
y = rearrange(y, 'b c (u h) (v w) -> b c u v h w')
```

最后一个 `rearrange` 把叠加的大图拆回 `u x v` 个视角，就是 9-view 输出产生的地方。M2O 在进入这一步之前做多视角融合，只解码中心视角。

## B/C. 模型设计

新增 `model/SSR/SparseEPIT_M2O.py`：

- 复用 EPIT encoder：`conv_init0` + `conv_init` + 5 个 `AltFilter`（直接 import `EPIT_SSR.AltFilter`）。
- 融合：中心视角 feature `[B,64,H,W]` + 其余 8 视角的 mean context `[B,64,H,W]`，cat 成 `[B,128,H,W]`，1x1 conv 回到 `[B,64,H,W]`。
- 固定倍率 decoder：`Conv2d(64->64*s^2)` + `PixelShuffle(s)` + `Conv2d(64->1)`，只输出中心 Y 残差。
- 输出 `[B,3,1,1,sH,sW]`。

## D. dataset / loss

- 数据集复用现有 `TrainSetDataLoader`（HR LF patch 为 3x3 整 LF），GT 中心视角在 loss 里切片。
- `get_loss`：`L1Loss(out['SR'], HR[:, :, cu:cu+1, cv:cv+1])`，只比较中心视角。
- 独立训练入口 `train_SSR_M2O.py`，避免共用 `common.py` 的验证逻辑（它按整 LF 算指标，与 1x1 输出不兼容）。

## E/F. 测试

新增 `tests/test_sparse_epit_m2o_shapes.py`，4 项全过：

- 3x3 scale 2 输出 shape `(1,3,1,1,16,16)`。
- 中心视角索引 `1*3+1=4`。
- loss 只比较中心视角。
- forward/backward smoke：极小数据 5 步，loss 有限、参数梯度正常。

运行：`python -m unittest tests.test_sparse_epit_m2o_shapes -v`

## G. 训练命令

本地：

```bash
python train_SSR_M2O.py --angRes 3 --scale_factor 2 --batch_size 2 --epoch 80 --device cuda:0 --num_workers 0
```

AutoDL：

```bash
bash scripts/autodl_train.sh SparseEPIT_M2O 3 2 80 8
```

checkpoint：`log/SSR_3x3_2x/SparseEPIT_M2O/checkpoints/`

## H. Tensor flow（N=9，B=1 示例）

约定 `[B,N,C,H,W]`，其中 N=u*v=9（3x3）。

```text
输入 LF [B,3,3,3,H,W]
  -> 取 Y 通道并展平视角        [B,1,9,H,W]
  -> conv_init0                 [B,64,9,H,W]
  -> conv_init (+residual)      [B,64,9,H,W]
  -> 5 x AltFilter (+residual)  [B,64,9,H,W]
  -> rearrange 视角到前维        [B,9,64,H,W]
  -> 取中心视角 feature          [B,64,H,W]
  -> 其余 8 视角 mean context    [B,64,H,W]
  -> cat([center, context])     [B,128,H,W]
  -> fusion conv                [B,64,H,W]
  -> decoder(conv+pixelshuffle) [B,1,sH,sW]   (Y 残差)
  -> + 中心 bicubic baseline     [B,3,1,1,sH,sW]
```

关键点：encoder 全程保持 `[B,C,N,H,W]` 视角维度（N=9），只有进入融合后才丢掉 N，变成纯空间 `[B,C,H,W]`；解码输出只含中心视角。
