# EPIT-SSR 3x3 改造静态代码审计

审计对象：`E:\BasicLFSR-plus`

结论口径：

- `VERIFIED`：由仓库源码/静态结构直接确认。
- `INFERENCE`：由代码形状和参数结构推理，尚未运行实验。
- 本文只做审计，不修改原始代码。

## 总体结论

`EPIT_SSR` 的核心模型对 3x3 方形角分辨率基本是参数化的；真正会阻止 3x3 运行的主要风险在入口脚本和数据集路径配置，而不是 `AltFilter`、`BasicTrans` 或 PixelShuffle 本身。

具体来说：

- `model/SSR/EPIT_SSR.py` 只从 `args.angRes_in` 取角分辨率，没有写死 5 或 9。
- `model/SSR/cal_Params.py` 已经以 `args.angRes_in = 3` 做参数/显存测试，说明作者已经用 3x3 做过静态 shape 构造。
- 当前 `train_SSR.py` 和 `test_SSR.py` 只设置 `args.angRes = 5`，但没有设置模型和训练 dataloader 需要的 `args.angRes_in` / `args.angRes_out`。
- 这是当前 EPIT-SSR 标准入口最直接的风险点；如果原始复现时用了命令行或外部 patch，需要把该处视为基线配置修复项。

## 1. 所有 angRes / angular resolution 相关参数

| 文件 | 位置/符号 | 作用 | 备注 |
|---|---|---|---|
| `option.py` | 无 `--angRes`, `--angRes_in`, `--angRes_out`, `--start_epoch` | 命令行配置入口 | `VERIFIED`；README 中的 `--angRes 5` 与当前 `option.py` 不一致 |
| `train_SSR.py` | `args.angRes = 5`，`args.angRes_in_for_test`，`args.angRes_out_for_test` | 训练入口设置角分辨率 | `VERIFIED`；缺少 `args.angRes_in` / `args.angRes_out` |
| `test_SSR.py` | `args.angRes = 5`，`args.angRes_in_for_test`，`args.angRes_out_for_test` | 测试入口设置角分辨率 | `VERIFIED`；缺少模型需要的 `args.angRes_in` / `args.angRes_out` |
| `train_SSR_LIIF.py` | `args.angRes`, `args.angRes_in`, `args.angRes_out`, `*_for_test` | LIIF 变体训练入口 | `VERIFIED`；配置较完整 |
| `test_SSR_LIIF.py` | 同上 | LIIF 变体测试入口 | `VERIFIED`；配置较完整 |
| `test_multi_scale_LIIF.py` | 同上 | 多倍率 LIIF 测试入口 | `VERIFIED` |
| `model/SSR/EPIT_SSR.py` | `self.angRes = args.angRes_in` | 模型角分辨率 | `VERIFIED`；核心入口唯一来源 |
| `model/SSR/EPIT_SSR.py` | `AltFilter(self.angRes, channels)` | 传入 5 个 AltFilter | `VERIFIED` |
| `model/SSR/EPIT_SSR.py` | `self.epi_trans.mask_field = [self.angRes * 2, 11]` | EPI attention 局部 mask | `VERIFIED` |
| `model/SSR/EPIT_LIIF.py` | `self.angRes = args.angRes_in` | LIIF 变体同样使用 | `VERIFIED` |
| `utils/utils_datasets.py` | `TrainSetDataLoader.self.angRes_in`, `self.angRes_out` | 训练集角度裁剪 | `VERIFIED` |
| `utils/utils_datasets.py` | `TestSetDataLoader.self.angRes_in_for_test`, `self.angRes_out_for_test` | 测试集中心裁剪 | `VERIFIED` |
| `common.py` | `args.angRes_in/out` | ASR 采样与 checkpoint 文件名 | `VERIFIED`；SSR 主流程未使用 `angRes_in/out` 做采样 |
| `common.py` | `args.angRes_out_for_test // 2` | 保存中心视图/误差图 | `VERIFIED`；3x3 时中心索引为 1 |
| `utils/utils.py` | `args.angRes_out` 等 | ASR 指标中排除输入视图 | `VERIFIED`；SSR 不进入该分支 |
| `Generate_Data_for_SSR_Training.py` | `--max_angRes`, default=5 | 离线训练 H5 角分辨率 | `VERIFIED` |
| `Generate_Data_for_SSR_Test.py` | `--max_angRes`, default=9 | 离线测试 H5 角分辨率 | `VERIFIED` |
| `Generate_Data_for_ASR_*` | `--max_angRes`, default=7 | ASR 离线生成 | `VERIFIED` |

## 2. 默认假设 5x5、9x9 或固定 view number 的代码

EPIT-SSR 本身没有写死 5x5/9x9；固定数字主要出现在入口脚本、数据生成脚本和其他模型。

| 位置 | 默认值 | 说明 |
|---|---|---|
| `train_SSR.py:5` | `args.angRes = 5` | 标准 SSR 训练入口默认 5x5 |
| `test_SSR.py:6` | `args.angRes = 5` | 标准 SSR 测试入口默认 5x5 |
| `train_SSR_LIIF.py:5` | `args.angRes = 5` | LIIF 训练默认 5x5 |
| `test_SSR_LIIF.py:6` | `args.angRes = 5` | LIIF 测试默认 5x5 |
| `test_multi_scale_LIIF.py:11` | `args.angRes = 5` | 多倍率测试默认 5x5 |
| `Generate_Data_for_SSR_Training.py:12` | `--max_angRes` default 5 | 训练 H5 默认生成 5x5 |
| `Generate_Data_for_SSR_Test.py:13` | `--max_angRes` default 9 | 测试 H5 默认生成 9x9 |
| `Generate_Data_for_ASR_Training.py:12` / `Test.py:12` | default 7 | ASR 数据默认 7x7 |
| `train_ASR.py:5-6`, `test_ASR.py:6-7` | `2` -> `7` | ASR 角超分默认配置 |
| `model/SSR/cal_Params.py:10` | `args.angRes_in = 3` | EPIT-SSR 参数统计脚本已用 3x3 |
| `model/SSR/DistgSSR.py:21`, `LFSSR_ATO.py:23`, `MLFSR.py:35` | `self.angRes = 5` | 其他 SSR 模型内部写死 5x5 |
| `model/SSR/resLF.py:25-28` | `net_3x3`, `net_5x5`, `net_7x7`, `net_9x9` | `resLF` 按 3/5/7/9 显式分支 |

影响判断：

- 对 EPIT-SSR 3x3 来说，只需改变入口 `args.angRes` 并补齐传播字段；EPIT-SSR 模型内部无需改数字。
- `DistgSSR`、`LFSSR_ATO`、`MLFSR`、`resLF` 的写死值不属于 EPIT-SSR，但若未来要把它们纳入 3x3 baseline，需要单独处理。

## 3. SAI 的排列方式

仓库内部统一使用 6D tensor：

```text
[B, C, U, V, H, W]
```

其中：

- `B`：batch
- `C`：颜色通道
- `U, V`：角分辨率网格
- `H, W`：每个 SAI 的空间尺寸

SAI 在 `EPIT_SSR.forward` 中的展开：

```python
x = rearrange(lr_ycbcr[:, 0:1], "b c u v h w -> b c (u v) h w")
```

这表示：

- `U * V` 个 SAI 被拼接成类似 channel 的维度。
- 排列顺序是 row-major：`u` 是外循环，`v` 是内循环。
- 每个 SAI 仍保留原来的 `H, W`。

上采样时使用的 SAI mosaic：

```python
buffer = rearrange(buffer, "b c (u v) h w -> b c (u h) (v w)", u=u, v=v)
y = self.upsampling(buffer)
y = rearrange(y, "b c (u h) (v w) -> b c u v h w", u=u, v=v)
```

这会先形成一个 `U*H x V*W` 的宏像素图像，再还原成 `[B, C, U, V, H_out, W_out]`。

数据文件的离线存储顺序也与之一致：

- `Generate_Data_for_SSR_Training.py:83`：保存时 `HR_LF.transpose((4, 0, 1, 2, 3))`。
- 因此 H5 内 `LF` 为 `[C, U, V, H, W]`。
- `utils_datasets.py` 读取后直接 `torch.from_numpy(LF)`，训练/测试都默认这个顺序。

## 4. horizontal EPI / vertical EPI 的 reshape 和 permutation

`EPIT_SSR.py` 中真正的 EPI 分支在 `AltFilter.forward`。

### 初始形状

```text
buffer: [B, C, U*V, H, W]
```

### Horizontal branch

```python
buffer = rearrange(buffer, "b c (u v) h w -> b c (v w) u h", u=self.angRes, v=self.angRes)
buffer = self.epi_trans(buffer)
buffer = rearrange(buffer, "b c (v w) u h -> b c (u v) h w", u=self.angRes, v=self.angRes, h=h, w=w)
```

结果：

```text
[B, C, V*W, U, H]
```

`BasicTrans` 会将其解释为：

```text
n = V*W
v = U
w = H
```

attention token 展平为：

```text
epi_token: (v w) x (b n) c
        = (U*H) x (B*V*W) x C
```

所以该分支在每个 `(V, W)` 组合上，对 `(U, H)` 网格做局部注意力。代码注释写成 horizontal，但按 `u/h` 维度组合看，它对应的是 `U` 方向上的 EPI；具体命名取决于 `u/v` 坐标定义，不能仅凭注释判断方向。

### Vertical branch

```python
buffer = rearrange(buffer, "b c (u v) h w -> b c (u h) v w", u=self.angRes, v=self.angRes)
buffer = self.epi_trans(buffer)
buffer = rearrange(buffer, "b c (u h) v w -> b c (u v) h w", u=self.angRes, v=self.angRes, h=h, w=w)
```

结果：

```text
[B, C, U*H, V, W]
```

`BasicTrans` 解释为：

```text
n = U*H
v = V
w = W
```

attention token 展平为：

```text
(V*W) x (B*U*H) x C
```

该分支在每个 `(U, H)` 组合上，对 `(V, W)` 网格做局部注意力。

### 关键点

- 两个分支共用同一个 `BasicTrans`，`mask_field = [self.angRes * 2, 11]`。
- 3x3 时 `self.angRes * 2 = 6`，而 EPI 中角维度只有 3 个位置，因此角方向局部窗口不会截断；`11` 是空间方向窗口。
- `BasicTrans` 的线性层和 MHA 参数不依赖 `angRes`，所以 3x3 不会产生权重 shape 不匹配。

## 5. dataset 如何从 9x9 LF 截取中心 5x5

存在两层裁剪：

### 离线生成阶段

`Generate_Data_for_SSR_Training.py:66` 和 `Generate_Data_for_SSR_Test.py:65`：

```python
LF = LF[(U - angRes)//2:(U + angRes)//2,
        (V - angRes)//2:(V + angRes)//2, ...]
```

对于训练：

- 默认 `--max_angRes 5`。
- 如果原始 `U=V=9`，则取 `2:7`，即中心 5x5。

对于测试：

- 默认 `--max_angRes 9`。
- 如果原始 `U=V=9`，则直接保留 9x9。

### 运行时测试加载阶段

`utils/utils_datasets.py:115-116`：

```python
LF = LF[:, (U - self.angRes_out)//2:(U + self.angRes_out)//2,
           (V - self.angRes_out)//2:(V + self.angRes_out)//2, :, :]
```

标准 `test_SSR.py` 设置 `angRes_out_for_test = 5`：

- 如果测试 H5 是 9x9，则取 `2:7`，即中心 5x5。
- 这正是运行时从 9x9 测试光场取中心 5x5 的位置。

### 3x3 情况

同样的公式可以直接得到中心 3x3：

- 从 9x9 取 `3:6`。
- 从 5x5 取 `1:4`。

因此对于方形 3x3，现有裁剪逻辑本身不用改，前提是传入 `angRes_out_for_test = 3`，并且 H5 的 `U,V >= 3`。

## 6. training / testing / dataloader / model 中角分辨率如何传递

### 当前实际链路

训练：

```text
train_SSR.py 设置 args
-> common.main(args)
-> TrainSetDataLoader(args) 读取 args.angRes_in
-> MODEL.get_model(args) 读取 args.angRes_in
```

测试：

```text
test_SSR.py 设置 args
-> common.main_test(args)
-> TestSetDataLoader(args) 读取 args.angRes_out_for_test
-> MODEL.get_model(args) 读取 args.angRes_in
```

### 发现的问题

`train_SSR.py` 当前只设置：

```python
args.angRes = 5
args.angRes_in_for_test = args.angRes
args.angRes_out_for_test = args.angRes
```

没有设置：

```python
args.angRes_in
args.angRes_out
```

`TrainSetDataLoader` 和 `EPIT_SSR.get_model` 都需要 `args.angRes_in`，因此当前文件按静态代码会触发 `AttributeError`。

`test_SSR.py` 也存在同样问题：

- `TestSetDataLoader` 使用 `args.angRes_out_for_test`，能正常工作。
- 但 `EPIT_SSR.get_model` 需要 `args.angRes_in`，而 `test_SSR.py` 没有设置。

`option.py` 也没有提供 `--angRes_in/out/--angRes/--start_epoch`，所以 README 中的命令行覆盖不会真正生效。

### 3x3 需要的传播

```text
args.angRes = 3
args.angRes_in = 3
args.angRes_out = 3
args.angRes_in_for_test = 3
args.angRes_out_for_test = 3
```

## 7. pixel shuffle 与 angular resolution 是否耦合

EPIT-SSR 的 `upsampling`：

```python
nn.Conv2d(channels, channels * self.scale ** 2, kernel_size=1, padding=0, bias=False)
nn.PixelShuffle(self.scale)
```

判断：

- `PixelShuffle` 的因子是 `self.scale`，不是 `angRes`。
- `angRes` 只影响 PixelShuffle 之前的 mosaic 尺寸 `(U*H, V*W)`。
- 对 3x3，`U=V=3`，PixelShuffle 仍然只做空间放大，不需要改。

两个约束：

1. `EPIT_SSR` 的 PixelShuffle 要求 `scale` 是整数；任意浮点倍率会失败。浮点倍率应走 `EPIT_LIIF` 的 LIIF decoder。
2. 当前 `EPIT_SSR` 假设 `U=V`，即单个 `self.angRes`；3x3 满足，但真实非方形阵列需要把 `angRes` 拆成 `angRes_u` / `angRes_v`。

## 8. checkpoint 是否与 angRes 耦合

### 参数形状

`EPIT_SSR` 中依赖 `angRes` 的只有：

- `self.angRes` 整数；
- `mask_field = [self.angRes * 2, 11]`；
- `rearrange` 中的 `u`, `v`。

这些都不是 `nn.Parameter` / buffer，因此 `state_dict` 中没有 angular-resolution-specific 参数形状。

`BasicTrans` 和 `AltFilter` 的 conv/linear/MHA 形状均与 `angRes` 无关。

### 结论

`INFERENCE`：5x5 EPIT-SSR checkpoint 的 `state_dict` 应该能加载到 3x3 模型中，因为 key 和参数 shape 不变；但仍需用 `load_state_dict(strict=True)` 实际验证。

注意：

- checkpoint 文件名在 SSR 路径下只包含 scale，不包含 angRes。
- 同一 `SSR_4x/EPIT_SSR` 目录下，3x3 和 5x5 运行会互相覆盖 checkpoint/results，除非修改输出目录或文件名。
- 当前代码不会把 `angRes` 写入 checkpoint，因此加载 checkpoint 不会自动恢复角分辨率。

## 9. 哪些地方改成 3x3 后可能产生 tensor shape 错误

高优先级：

1. `train_SSR.py` / `test_SSR.py` 缺少 `args.angRes_in`，模型初始化即报错。
2. 如果模型 `self.angRes=3`，但 dataloader 输出仍为 5x5，`AltFilter` 的 `rearrange` 会因 `(u v)` 长度不匹配而报错。
3. 如果 H5 的 `U < 3` 或 `V < 3`，`TestSetDataLoader` 的中心裁剪会得到错误窗口或空张量。
4. 训练 dataloader 从 5x5 H5 随机裁 3x3 时窗口位置随机；这能跑，但不等同于固定的中心 3x3 相机阵列输入。
5. EPIT-SSR 的 `PixelShuffle` 只支持整数 scale；若 3x3 场景要计算浮点 zoom，需换 LIIF 或改造 upsampler。
6. 真实 3x3 相机输入如果直接变成 `[B,C,3,3,H,W]`，模型可以接受；但当前仓库没有真实相机数据读取、颜色校正、rectification 和 view ordering adapter。

低风险：

- `mask_field[0]=6` 对 3x3 足够覆盖全部角位置。
- `patch_size_for_test=32` 下，`mask_field[1]=11` 仍成立。
- `center view` 索引 `3//2=1` 对 3x3 有效。
- `LF_divide_integrate` 的 `(c u v)` 展开/还原使用 tensor 自带的 `u,v`，不依赖写死 5。

## 10. 哪些模块理论上完全不需要修改

以下模块对 3x3 方形输入不需要修改：

- `model/SSR/EPIT_SSR.py`：
  - `get_model`
  - `BasicTrans`
  - `AltFilter`
  - `get_loss`
  - 只要 `args.angRes_in=3` 即可。
- `model/SSR/EPIT_LIIF.py`：
  - LIIF decoder 和 AltFilter 不依赖 5x5。
- `utils/MultiDegradation.py`：
  - blur、bicubic、noise 全部通过 `(c u v)` 展平，不写死角分辨率。
- `utils/utils.py`：
  - `LF_rgb2ycbcr`、`LF_ycbcr2rgb`、`LF_interpolate`、`LF_divide_integrate`。
- `utils/utils_datasets.py` 的裁剪公式：
  - 对方形 3x3 通用。
- 其他 SSR/ASR 模型：
  - 不属于本次 EPIT-SSR 3x3 改造范围，不应为了 3x3 去改它们。

## A. 必改位置

1. `train_SSR.py`：
   - 补充 `args.angRes_in = args.angRes`。
   - 补充 `args.angRes_out = args.angRes`。
   - 补 `args.start_epoch = 0`，避免 `common.py:79` 读不存在的属性。
   - 3x3 时设置 `args.angRes = 3`。

2. `test_SSR.py`：
   - 补充 `args.angRes_in = args.angRes`。
   - 补充 `args.angRes_out = args.angRes`。
   - 3x3 时设置 `args.angRes = 3`。

3. `option.py`：
   - 增加 `--angRes`。
   - 建议同时增加 `--angRes_in`、`--angRes_out`、`--start_epoch`。
   - 否则 README 的 `--angRes 5/3` 命令行无法生效。

4. 数据路径配置：
   - 当前生成脚本输出 `SSR_5x5` / `SSR_9x9`，而 `TrainSetDataLoader` / `TestSetDataLoader` 默认拼 `SSR/`。
   - 3x3 运行前必须对齐 `args.path_for_train` / `args.path_for_test` 和生成目录，或修正 dataloader 的目录拼接。

5. SSR 输出目录隔离：
   - 3x3 和 5x5 baseline 不能共用同一 `log/SSR_4x/EPIT_SSR`，否则 checkpoint/results 互相覆盖。
   - 最小做法是给 3x3 增加单独输出路径，或把 `angRes` 加入 SSR checkpoint/results 目录。

## B. 建议改位置

1. 在入口处做一次集中配置：

   ```text
   args.angRes = 3
   args.angRes_in = args.angRes
   args.angRes_out = args.angRes
   args.angRes_in_for_test = args.angRes
   args.angRes_out_for_test = args.angRes
   ```

2. 在 dataloader 和模型前向加入断言：

   - `lf.shape[2] == lf.shape[3] == self.angRes`。
   - `U >= angRes and V >= angRes`。
   - SSR 训练/测试路径存在。

3. 为 3x3 生成专门的 H5：

   ```text
   Generate_Data_for_SSR_Training.py --max_angRes 3
   Generate_Data_for_SSR_Test.py --max_angRes 3
   ```

   或明确复用现有 5x5/9x9 H5，并在文档中写清使用中心 3x3 还是随机 3x3。

4. 在 checkpoint metadata 或文件名中记录 `angRes`，至少避免 3x3 和 5x5 混淆。

5. 对真实 3x3 相机阵列，新增独立 dataset adapter：

   - 读取 9 张原始 SAI；
   - 统一到 `[C,3,3,H,W]`；
   - 记录 camera ID、view order、内参/外参、rectification 和颜色校正元数据。

6. 若后续要做任意倍率 computational zoom，优先复用 `EPIT_LIIF`，不要强行让 `EPIT_SSR` 的 PixelShuffle 支持浮点 scale。

## C. 不应该修改的位置

1. `model/SSR/EPIT_SSR.py` 的 `AltFilter` / `BasicTrans` / `get_model` 主体：
   - 方形 3x3 无需改模型结构。

2. `model/SSR/EPIT_LIIF.py` 的 LIIF decoder：
   - 角分辨率无关。

3. `utils/MultiDegradation.py`：
   - degradation 是角分辨率无关的。

4. `utils/utils.py` 中的颜色转换、插值、patch divide/integrate、SSR 指标：
   - 不写死 5x5/9x9。

5. 其他 SSR/ASR 模型的写死 `angRes`：
   - `DistgSSR`、`LFSSR_ATO`、`MLFSR`、`resLF` 等不属于 EPIT-SSR 3x3 改造范围，不应顺手修改。

6. 原始数据集、原始 checkpoint、已完成实验目录：
   - 不应覆盖或删除。

## D. 最小修改方案

第一步只做“配置层”最小改造，保持 5x5 原 baseline 可运行：

1. 在 `option.py` 增加：

   ```text
   --angRes default 5
   --angRes_in default None
   --angRes_out default None
   --start_epoch default 0
   ```

2. 在 `train_SSR.py` 统一：

   ```text
   args.angRes_in = args.angRes
   args.angRes_out = args.angRes
   args.angRes_in_for_test = args.angRes
   args.angRes_out_for_test = args.angRes
   args.start_epoch = 0
   ```

3. 在 `test_SSR.py` 统一：

   ```text
   args.angRes_in = args.angRes
   args.angRes_out = args.angRes
   args.angRes_in_for_test = args.angRes
   args.angRes_out_for_test = args.angRes
   ```

4. 用 CLI 跑 3x3：

   ```text
   python train_SSR.py --model_name EPIT_SSR --angRes 3 --scale_factor 4
   python test_SSR.py --model_name EPIT_SSR --angRes 3 --scale_factor 4
   ```

5. 数据：

   - 先用现有 5x5/9x9 H5，令 test loader 按 `angRes_out_for_test=3` 取中心 3x3。
   - 训练 loader 按 `angRes_in=3` 从 5x5 H5 随机裁 3x3。
   - 若要固定中心 3x3 训练，再生成 `SSR_3x3` H5。

6. 输出：

   - 把 3x3 与 5x5 的输出目录分开，避免 checkpoint/results 冲突。

这个方案不修改 EPIT-SSR 模型主体，也不删除任何原始代码。

## E. 风险列表

1. 入口配置缺失：
   - `train_SSR.py` / `test_SSR.py` 当前缺少 `angRes_in/out`，直接 3x3 会先 AttributeError。

2. CLI 与代码不一致：
   - `option.py` 没有 `--angRes`，README 命令无法按预期覆盖 3x3。

3. 数据目录路径不一致：
   - 生成脚本保存 `SSR_5x5/9x9/3x3`，dataloader 默认找 `SSR/`，需在 3x3 配置前修正。

4. 角分辨率 mismatch：
   - 如果 dataloader 未裁剪成 3x3，而模型 `angRes=3`，`rearrange` 会报错。

5. 训练数据随机裁剪：
   - 从 5x5 H5 随机裁 3x3 会训练任意 3x3 子窗口，不是严格真实 3x3 中心相机阵列输入。

6. checkpoint 权重兼容性：
   - 参数 shape 上推断 5x5 checkpoint 可加载到 3x3，但尚未用实验验证。

7. SSR checkpoint 覆盖：
   - `create_dir` 的 SSR 目录只按 scale 划分，3x3 和 5x5 会写在同一目录。

8. PixelShuffle 只支持整数倍：
   - 浮点 computational zoom 不能直接用当前 `EPIT_SSR`，需用 `EPIT_LIIF` 或重构上采样。

9. 3x3 稀疏采样性能：
   - 形状上能跑，但 EPI transformer 的可学习 pattern 和感受野会随角数量变化，需要实验验证是否还有收益。

10. 真实相机阵列数据：
   - 当前代码假设公共 LF 的 `[C,U,V,H,W]` 张量和方形 `U=V`；真实 3x3 相机还需要标定、同步、rectification、view ordering 和颜色一致性，这些不在本次纯模型配置内。
