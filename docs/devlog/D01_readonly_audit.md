# D01 只读技术审计

- 日期：2026-08-19
- 状态：完成

## 任务

对整个仓库做只读静态审计，不改模型行为，产出系统与架构文档。

## 交付物

- `docs/current_system.md`：数据入口、EPIT 主干、3x3 改动、LIIF 接入、tensor flow、硬编码参数、已有/无法确认功能。
- `docs/architecture.md`：模块地图、数据流、EPIT/EPIT-LIIF 结构、SAI/EPI 排列。
- `experiments/registry.csv`：实验登记表头模板。
- `AGENTS.md`：项目规则与工作流。

## 关键结论

- LF 张量为 `[C,U,V,H,W]`，SAI 按 row-major（`u*V+v`）排列。
- EPIT_SSR 的 `AltFilter`/`BasicTrans` 参数与 angRes 无关，angRes 只影响 rearrange 与 attention mask。
- 3x3 改动集中在 `option.py`、`train/test_SSR.py`、`EPIT_SSR.py` 校验、`utils_datasets.py`、`create_dir`。
- 硬编码点：`--angRes` 默认 5、SSR 训练数据默认 5x5、测试数据默认 9x9、`train/test_SSR.py` 写死 scale 4、若干模型内部 `angRes=5`。

## 环境问题

审计当时本机 `numpy 2.4.2` 与 `scikit-image/h5py/matplotlib` 的 numpy-1.x ABI 冲突，`tests/` 无法运行；已在 D02 修复。
