# VariableScaleSR — 任意倍率超分辨率

基于 [LIIF](https://github.com/yinboc/liif)（CVPR 2021 Oral），支持任意浮点倍率的图像超分辨率推理。

## 环境

```bash
pip install -r requirements.txt
```

需要 PyTorch >= 2.0

## 快速开始

```python
from variable_scale_sr import VariableScaleSR

sr = VariableScaleSR("weights/edsr-baseline-liif.pth")

# 方式一：文件到文件
sr.super_resolve_file("input.jpg", 2.5, "output.jpg")

# 方式二：numpy 数组
import cv2
img = cv2.imread("input.jpg")
result = sr.super_resolve(img, 3.0)
cv2.imwrite("output.jpg", result)
```

## 测试

```bash
python test_delivery.py
```

看到 3 个 ✓ 即通过。

## API

### `VariableScaleSR(checkpoint_path, device="cuda")`

| 参数 | 说明 |
|------|------|
| checkpoint_path | .pth 权重文件路径 |
| device | "cuda"（默认）或 "cpu" |

### `super_resolve(image, scale) → np.ndarray`

| 参数 | 说明 |
|------|------|
| image | [H, W, 3] uint8 图像 |
| scale | 放大倍率，推荐 1.1 ~ 4.0 |

### `super_resolve_file(input_path, scale, output_path)`

| 参数 | 说明 |
|------|------|
| input_path | 输入图片路径 |
| scale | 放大倍率 |
| output_path | 输出保存路径 |

## 文件结构

```
├── variable_scale_sr.py    # 核心模块
├── models/                  # LIIF 模型代码
├── utils.py                 # 坐标生成工具
├── weights/
│   └── edsr-baseline-liif.pth  # 预训练权重
├── requirements.txt
├── README.md
└── test_delivery.py
```

## 注意事项

- 倍率推荐 1.1 ~ 4.0，超出范围效果下降
- 无 GPU 时用 `device="cpu"`（速度较慢）
- 大图自动分批推理，不会显存溢出
- 重复调用 `super_resolve` 时特征自动复用
