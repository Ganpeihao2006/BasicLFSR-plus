# FlatLight / BasicLFSR-plus 项目规则

## 项目背景

FlatLight 以 BasicLFSR-plus / EPIT 为上游基础，目标是低成本 3x3 相机阵列光场计算成像。当前阶段重点是把 EPIT 适配到 3x3 稀疏角输入，并保留原始 5x5 作为 baseline。计算变焦不等于光学变焦，输出像素数不等于原生/有效分辨率。

## 关键文档

- `docs/current_system.md`：当前系统、入口、tensor flow、硬编码参数、已有/未确认功能。
- `docs/architecture.md`：模块地图、数据流、EPIT/EPIT-LIIF 结构、3x3 适配。
- `research/technical_notes/epit_3x3_code_audit.md`：3x3 改造静态审计。
- `experiments/registry.csv`：实验登记模板，每个可复现实验必须登记。
- `research/project_state.md`：里程碑与已核验状态。

## 工作流

先阅读上述文档和当前代码，不要立即修改代码。

第一步：分析本任务需要修改的文件、tensor shape、训练/测试入口，以及可能破坏的现有功能。
第二步：给出最小实现方案。
第三步：实施代码修改。
第四步：执行至少一个 smoke test / unit test。
第五步：检查 git diff，并总结修改内容。
第六步：把本次任务记录到 `docs/devlog/`，实验配置保存到 `experiments/`。

## 硬性规则

1. 不虚构实验结果、指标、论文、引用、价格或硬件参数。
2. 未经要求不重写整个项目。
3. 不删除当前可工作的 baseline。
4. 不顺手引入新的大型网络。
5. 不修改与当前任务无关的模块。
6. 技术结论标 VERIFIED / INFERENCE / HYPOTHESIS，不得把 HYPOTHESIS 写成已验证。
7. 3x3 性能必须由后续实验决定，不得声称有效。
