"""交付包自检脚本 - 验证 VariableScaleSR 可正常工作"""
import os
import sys
import numpy as np

# 确保从 delivery 目录运行
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from variable_scale_sr import VariableScaleSR

# 1. 初始化模型
print("加载模型...")
sr = VariableScaleSR("weights/edsr-baseline-liif.pth")

# 2. 生成随机测试图
img = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)

# 3. 测试三个倍率
all_ok = True
for scale in [1.5, 2.0, 3.0]:
    result = sr.super_resolve(img, scale)
    expected_h = int(64 * scale)
    expected_w = int(64 * scale)

    shape_ok = result.shape == (expected_h, expected_w, 3)
    dtype_ok = result.dtype == np.uint8

    if shape_ok and dtype_ok:
        print(f"  scale={scale}  ✓  通过  shape={result.shape}")
    else:
        print(f"  scale={scale}  ✗  失败  shape={result.shape}  dtype={result.dtype}")
        all_ok = False

if all_ok:
    print("\n全部通过！交付包可用。")
else:
    print("\n有测试失败！")
    sys.exit(1)
