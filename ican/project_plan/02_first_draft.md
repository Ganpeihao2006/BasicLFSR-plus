# FlatLight——基于平面阵列光场计算成像的轻薄移动影像系统

> 项目计划书初稿（依据 iCAN 项目计划书参考模板章节顺序）
> 状态：算法原型阶段。所有“已完成”仅限代码/复现/静态测试；性能结论尚未验证。

设计者：[待补充：姓名1，姓名2，姓名3，姓名4]

指导老师：[待补充：姓名1，姓名2]

湖南 长沙

2026年【待补充：具体月份】


# 1. 作品概述

FlatLight 是一款面向移动终端与便携成像设备的轻薄计算成像原型。系统采用低成本 3×3 微型摄像头阵列，把多视角光场超分辨、任意倍率重建和计算摄影组合起来，尝试以“横向阵列面积 + 计算能力”换取传统大底主摄、多摄和潜望式长焦所依赖的光学堆叠与模组厚度。当前项目定位是算法与工程原型，而不是已经可量产或可替代旗舰手机主摄/潜望长焦的产品。

当前已完成或已具备的真实进展：在 AutoDL 上复现上游 BasicLFSR-plus / EPIT-SSR；将 BasicLFSR 光场超分辨框架与 LIIF 类隐式图像表示结合，得到可变倍率光场超分辨版本；对原始 EPIT-SSR 入口做可配置角分辨率改造，支持 angRes=5 作为 baseline，同时支持 angRes=3 的 Sparse-EPIT 静态形状与前向推理。上述内容主要来自代码与静态验证，3×3 相对单图/5×5 的定量性能尚未验证。

项目下一阶段不是宣称性能，而是先完成 3×3 vs 5×5 vs 单图 SR 的控制实验，再逐步进入真实 3×3 相机阵列、标定/同步和 real-world degradation。


# 2. 研究背景与意义


## 2.1 目标群体

首选场景：手机/移动终端影像。面向对轻薄机身、中长焦拍摄和计算摄影功能有需求，但难以接受旗舰大底/潜望长焦模组厚度与成本上升的用户。当前阶段先以算法 Demo 和可展示原型为主，不宣称达到旗舰手机影像能力。

可扩展场景：便携相机、机器人视觉、无人机视觉、智能终端以及教学/科研计算成像模组。为避免“所有场景都适合”的泛化叙述，计划书只在主场景给出强主张，其余场景作为后续探索。

[待补充：目标用户的访谈或问卷证据；建议在后续用一组真实拍摄任务验证 3×3 相对单图的可见差异。]


## 2.2 技术背景

高端手机影像常通过大尺寸传感器、多摄、光学防抖和潜望式长焦提升画质与变焦能力，但代价包括模组厚度、重量、成本、结构复杂度和功耗。计算摄影的发展表明，多视角信息、图像先验和神经网络重建可以在一定条件下补足硬件限制；光场成像则把多视角采样系统化，形成 SAI（sub-aperture image）与 EPI（epipolar plane image）两种可分析表示。

学术基础包括：BasicLFSR-plus / EPIT 使用水平与垂直 EPI 的非局部注意力建模光场超分辨；LIIF 使用连续坐标和隐式函数实现任意尺度图像表示；多相机超分辨与光场重建研究进一步说明，稀疏视角仍可能提供单图不具备的视差与遮挡线索。本项目的创新点不是重新发明这些基础方法，而是在真实低资源 3×3 阵列约束下验证它们能否形成可展示的工程价值。

[待补充：手机影像模组厚度、潜望长焦成本等关键市场数据的原始来源；不得使用内容农场或无法核验的数字。]


# 3. 设计方案


## 3.1 总体方案

总体流程：3×3 摄像头同步采集 → 单张 SAI 预处理与标定/rectification → 按统一 view order 堆叠为 [C,3,3,H,W] 光场张量 → Sparse-EPIT 光场超分辨或 LIIF 任意倍率重建 → 输出高分辨率中心视图/多视图 → 后续 computational zoom、disparity/refocus 展示。

关键原则：计算变焦不等于光学变焦；输出像素数不等于等效原生分辨率；3×3 收益必须通过控制实验证明。当前先保留标准 5×5 设置作为 baseline，3×3 配置通过统一的 angRes 参数切换，避免简单全局替换数字 5。


> Fig.3 建议绘制：3×3 摄像头阵列 → 同步/标定/rectification → [C,3,3,H,W] → Sparse-EPIT/LIIF → 输出视图与计算变焦。当前：未绘制，需重新绘图。


### 当前已完成的算法配置

- VERIFIED：option.py 增加 --angRes / --angRes_in / --angRes_out，并统一 SSR 角分辨率传播。
- VERIFIED：train_SSR.py / test_SSR.py 通过 apply_ssr_angular_resolution 将 angRes=3 同步到 angRes_in/out 与 test 配置。
- VERIFIED：EPIT_SSR 主体使用 angRes_in 做 square angular resolution，AltFilter / BasicTrans 未写死 5×5。
- VERIFIED：测试 tests/test_sparse_epit_shapes.py 覆盖 3×3/5×5 的 SAI row-major、水平/垂直 EPI roundtrip、输出 shape 与错误 shape 拒绝。
- VERIFIED：tests/test_sparse_epit_inference_smoke.py 对 3×3/5×5 做最小前向 smoke test。
- HYPOTHESIS：3×3 稀疏视角能提供比单图更有用的视差/遮挡线索；尚未用 PSNR/SSIM/LPIPS 或视觉证据证明。

## 3.2 分系统方案


**分系统与当前状态**

| 分系统 | 当前状态 | 下一阶段 | 风险/缺口 |
|---|---|---|---|
| 3×3 摄像头阵列 | [待补充：选型与结构] | 完成低成本阵列样机 | 成本、厚度、装配一致性 |
| 同步采集 | [待补充：硬件方案] | 帧同步与丢帧处理 | 动态物体、延迟 |
| 标定/rectification | [待补充：标定流程] | 内参/外参/畸变与颜色校正 | 相机不一致、baseline 标定 |
| LF 数据流水线 | 公共 LF 数据与 3×3/5×5 配置路径已梳理 | 生成 3×3 专用 H5 或统一适配器 | 路径不一致、随机/中心裁剪语义 |
| 算法模型 | Sparse-EPIT 静态 3×3/5×5 可运行 | 3×3 vs 5×5 vs SISR 实验 | 3×3 性能未验证 |
| 评测与 Demo | 测试脚本与 smoke test 已有 | 定量/定性对比 + 现场 Demo | 缺真实阵列样本 |


# 4. 理论分析


## 4.1 SAI 与 EPI 表示

将 3×3 阵列的一次同步拍摄记为 9 张 SAI。张量按 [C, U, V, H, W] 排列，U=V=3；代码中的 SAI flatten 顺序为 row-major，即 view index = u*V+v。水平 EPI 与垂直 EPI 分别沿不同维度重组，测试已确认 3×3 与 5×5 均能 roundtrip 还原。


## 4.2 EPIT 的核心机制

EPIT 在水平/垂直 EPI 上交替执行 epipolar non-local attention，用可学习的局部 mask 约束极线搜索，再配合 3D 卷积融合。当前 EPIT_SSR 的 AltFilter 与 BasicTrans 通过 angRes 参数化，未写死 5×5；但 3×3 时 EPI 长度变短，注意力的感受野与信息量会显著下降。


## 4.3 LIIF 任意倍率重建

EPIT_LIIF 把 BasicLFSR 特征与 LIIF 连续坐标查询结合，可支持 1.5×、2.5×、3.5× 等非整数倍率。它解决的是空间分辨率重建的灵活性，不直接证明 3×3 多视角的有效性。


## 4.4 3×3 稀疏视角的假设

- HYPOTHESIS H1：在受控合成/公共数据上，3×3 多视角可恢复单图 SR 无法恢复的局部细节。
- HYPOTHESIS H2：EPIT 型极线建模在角分辨率降到 3×3 后仍保留一定价值，但性能会下降。
- HYPOTHESIS H3：真实 3×3 阵列必须显式处理标定、同步和 degradation，否则稀疏视角收益会被系统误差覆盖。
这些假设只有在完成定量实验后才能决定 KEEP / MODIFY / REVERT，当前不作为已验证结论写入。


# 5. 作品/产品制作


## 5.1 当前软件原型

代码层已完成上游复现和 Sparse-EPIT 配置化改造。输入输出 shape：3×3 输入 [B,3,3,3,H,W]，经过 EPIT_SSR 2× 空间上采样后输出 [B,3,3,3,2H,2W]；5×5 原设置输出 [B,3,5,5,2H,2W]。该结论来自静态 shape test，不包含真实图像质量评价。

新增或修改的核心文件：option.py、train_SSR.py、test_SSR.py、common.py、utils/utils_datasets.py、utils/utils.py、model/SSR/EPIT_SSR.py，以及 tests/test_sparse_epit_shapes.py、tests/test_sparse_epit_inference_smoke.py。


## 5.2 硬件原型计划

- [待补充：3×3 相机模块选型、基板、同步触发和结构设计；当前硬件 BOM 只有占位文件。]
- [待补充：CAD 与可制造性评估；不得在未测量时声称比传统模组更薄或更便宜。]

> Fig.9 建议绘制：后续真实 3×3 硬件架构与同步/标定链路。当前：无实拍素材，需重新绘图。


# 6. 作品操作/使用方法

演示流程：运行 Sparse-EPIT 推理脚本，输入 9 张同步 SAI 或公共数据集中心 3×3 视图，输出超分辨中心视图或指定倍率结果。若使用公共数据，先核对 view order 与 angRes 配置，避免把 5×5 H5 当成真实 3×3 中心阵列。

现场建议：准备正常演示与预录屏 fallback；若硬件同步不稳定，不得强行现场采集。所有指标须注明所用数据集、退化方式、倍率和 checkpoint。


# 7. 创新性与推广性分析


## 7.1 创新性分析

- 工程创新：在保持 5×5 baseline 的前提下，将 EPIT-SSR 的角分辨率通过 config/argument 统一控制，支持 3×3 Sparse-EPIT，并用 shape/roundtrip/smoke test 保护张量几何。
- 工程创新：将 BasicLFSR 光场超分辨与 LIIF 任意倍率表示结合，提供非整数倍率重建入口。
- 系统创新（规划中，未验证）：针对真实低成本 3×3 阵列增加标定、同步、rectification 与 degradation-aware 处理。
- 必须声明：EPIT 的极线 transformer、BasicLFSR 框架和 LIIF 隐式表示属于原论文作者；本项目当前贡献主要是工程适配与系统集成，不是重新提出基础算法。

## 7.2 推广性分析

主场景为移动影像算法/模块原型。若控制实验证明 3×3 在特定任务上相对单图有可测收益，可进一步评估便携相机、机器人与教学科研模组。当前不将未验证的“更薄、更便宜、更好”写为推广结论。


# 8. 作品/产品优势与价值战略

价值主张：以多视角信息换取更灵活的空间超分辨和计算变焦能力，同时把系统复杂度从单一昂贵光学模组转移到可规模化的阵列与算法。当前这一主张仍属 HYPOTHESIS，需用实验和硬件测量支撑。


**关键主张与证据状态**

| 主张 | 状态 | 需要的最低证据 |
|---|---|---|
| 3×3 多视角优于单图 SR | UNVERIFIED | 同场景 PSNR/SSIM/LPIPS + 视觉 crop |
| 输出高像素数有实用价值 | UNVERIFIED | 有效分辨率/可辨识细节测试，非只看像素数 |
| 计算变焦优于单图 crop/SISR | UNVERIFIED | 同场景固定焦段控制比较 |
| 阵列降低厚度 | UNVERIFIED | CAD 或实物尺寸 vs 定义参考模组 |
| 阵列降低成本 | UNVERIFIED | 带日期 BOM vs 定义参考模组 |

评审时优先展示“已完成—正在进行—下一阶段”的边界，避免把计划当结果。


# 9. 推广方法


## 9.1 竞赛与演示路径

- 主打一个可复现 Demo：3×3 vs 5×5 vs 单图 SR 的并排视觉对比，标注数据与退化条件。
- 准备硬件/网络失败时的预录 fallback；现场操作流程写入附录。

## 9.2 产业化推进路径

- 第一阶段最现实的落地是教学/科研计算成像模组或算法原型授权，而不是直接进入手机供应链。
- [待补充：与潜在用户/厂商的访谈、成本/厚度对比和量产障碍；不得虚构订单或合作。]

# 10. 产品技术积累

- 已复现：AutoDL 上 BasicLFSR-plus / EPIT-SSR（用户确认，需保留实验日志/命令）。
- 已实现：BasicLFSR + LIIF 可变倍率光场超分辨代码入口。
- 已实现：可配置 angRes 的 Sparse-EPIT，支持 angRes=5 与 angRes=3。
- 已测试：tests/test_sparse_epit_shapes.py 与 tests/test_sparse_epit_inference_smoke.py。
- 未完成：定量 benchmark、真实 3×3 阵列、标定/同步、degradation-aware、computational zoom 与深度/refocus。

**研发阶段状态**

| Stage | 内容 | 状态 |
|---|---|---|
| Stage 0 | BasicLFSR-plus / EPIT 复现 | 已完成（保留日志） |
| Stage 1 | LF-SR + LIIF 任意倍率融合 | 已完成代码入口，性能待验证 |
| Stage 2 | 可配置 3×3 LF 输入 | 已完成静态/推理 smoke，性能待验证 |
| Stage 3 | 3×3 vs 5×5 vs SISR 定量实验 | 下一阶段 |
| Stage 4 | 不同 angular sampling / baseline 实验 | 下一阶段 |
| Stage 5 | 3×3 实体摄像头阵列 | 规划 |
| Stage 6 | 标定 + 同步 + real-world LF dataset | 规划 |
| Stage 7 | 真实光场 SR / degradation-aware | 规划 |
| Stage 8 | computational zoom | 规划 |
| Stage 9 | disparity / refocus | 规划 |
| Stage 10 | iCAN 实物 Demo | 最终目标 |


# 11. 附件

附件1：证据与待补充清单


**证据与待补充清单**

| 项目 | 状态/来源 | 说明 |
|---|---|---|
| Sparse-EPIT 代码审计 | research/technical_notes/epit_3x3_code_audit.md | 已生成，静态审计 |
| Sparse-EPIT shape/roundtrip/smoke test | tests/test_sparse_epit_shapes.py、test_sparse_epit_inference_smoke.py | 待执行并保留日志 |
| 上游复现日志与命令 | [待补充] | AutoDL 命令/日志/checkpoint 路径 |
| 3×3 vs 5×5 vs SISR 指标 | [待补充] | PSNR/SSIM/LPIPS、visual crop |
| 真实 3×3 阵列照片/CAD/BOM | [待补充] | 不得无实测声称更薄/更便宜 |
| 市场与竞品资料 | [待补充] | 优先厂商/行业一手来源 |

[待补充：正式提交时需补全设计者、指导老师、具体届次与月份，并附上实验截图、数据表、硬件照片或 CAD。]
