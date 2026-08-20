import os
import sys
import argparse
import math
import numpy as np
import h5py
import torch
from pathlib import Path

# ------------------------------------------------------------------
# 让当前目录下的 liif/ 子目录里的 models / utils 优先被 import
# 避免与 BasicLFSR-plus 自己的 model/ utils/ 命名冲突
# ------------------------------------------------------------------
LIIF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'liif')
if LIIF_DIR not in sys.path:
    sys.path.insert(0, LIIF_DIR)

from variable_scale_sr import VariableScaleSR
from utils import make_coord


class LightFieldLIIF(VariableScaleSR):
    """
    在 VariableScaleSR 基础上增加对多视图的 batch 推理。
    内部仍使用 LIIF 的 encoder + implicit MLP，只是通过把若干 SAI
    拼成 batch 来复用 CUDA kernel，显著快于逐张 for 循环。
    """

    @torch.no_grad()
    def super_resolve_views(self, images, scale, batch_views=0):
        """
        Args:
            images: np.ndarray, shape [N, H, W, 3], uint8（或 0~1 float）
            scale:  float, 目标空间放大倍率，如 1.5 / 2.4 / 3.7
            batch_views: int, 每次同时推理的视图数；<=0 表示一次性全部推理
        Returns:
            np.ndarray, shape [N, H_out, W_out, 3], uint8
        """
        if images.dtype != np.uint8:
            images = np.clip(images, 0.0, 1.0)
            images = (images * 255.0).round().astype(np.uint8)

        N, h, w, _ = images.shape
        h_out = int(round(h * scale))
        w_out = int(round(w * scale))

        # uint8 -> [-1, 1] tensor, [N, 3, H, W]
        t = torch.from_numpy(images).float().permute(0, 3, 1, 2) / 255.0
        t = (t - 0.5) / 0.5
        t = t.to(self.device)

        # 目标坐标与 cell（单视图模板，在 query_rgb 里会按 batch 广播）
        coord = make_coord((h_out, w_out)).to(self.device).unsqueeze(0)  # [1, Q, 2]
        cell = torch.ones_like(coord)
        cell[:, :, 0] *= 2.0 / h_out
        cell[:, :, 1] *= 2.0 / w_out

        groups = [t] if batch_views <= 0 else [
            t[i:i + batch_views] for i in range(0, N, batch_views)
        ]

        out_list = []
        for g in groups:
            gn = g.size(0)
            self.model.gen_feat(g)

            coord_g = coord.expand(gn, -1, -1)
            cell_g = cell.expand(gn, -1, -1)

            # 每组显存占用 ~ gn * chunk * hidden_dim；按组大小等比缩放 chunk
            q = coord_g.shape[1]
            chunk = max(1, 30000 // gn)
            preds = []
            for start in range(0, q, chunk):
                end = min(start + chunk, q)
                preds.append(
                    self.model.query_rgb(coord_g[:, start:end], cell_g[:, start:end])
                )
            pred = torch.cat(preds, dim=1)
            pred = (pred * 0.5 + 0.5).clamp(0, 1)
            pred = pred.view(gn, h_out, w_out, 3).cpu().numpy()
            pred = (pred * 255.0).clip(0, 255).astype(np.uint8)
            out_list.append(pred)

        return np.concatenate(out_list, axis=0)


def load_lf_h5(path):
    """读取 BasicLFSR-plus 格式的 h5，返回 [C, U, V, H, W] 或 [U, V, H, W, C]。"""
    with h5py.File(path, 'r') as f:
        LF = np.array(f['LF'])
    return LF


def save_lf_h5(path, LF):
    """保存为 [C, U, V, H, W] float32。"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, 'w') as f:
        f.create_dataset('LF', data=LF.astype(np.float32), dtype='single')


def calc_psnr_uint8(img1, img2):
    """两个 uint8 图像的 PSNR（边界裁剪到相同尺寸）。"""
    h = min(img1.shape[0], img2.shape[0])
    w = min(img1.shape[1], img2.shape[1])
    a = img1[:h, :w].astype(np.float32)
    b = img2[:h, :w].astype(np.float32)
    mse = np.mean((a - b) ** 2)
    if mse < 1e-10:
        return 100.0
    return 10.0 * math.log10(255.0 ** 2 / mse)


def main():
    parser = argparse.ArgumentParser(
        description='LIIF 任意倍率光场图像超分辨推理（per-view batched）')
    parser.add_argument('--input', type=str, required=True,
                        help='输入 LF .h5，LF 形状需为 [C,U,V,H,W] 或 [U,V,H,W,C]')
    parser.add_argument('--scale', type=float, required=True,
                        help='目标放大倍率，例如 1.5 / 2.4 / 3.7')
    parser.add_argument('--output', type=str, default=None,
                        help='输出 .h5 路径；默认在当前目录生成 *_x{scale:.2f}_liif.h5')
    parser.add_argument('--target', type=str, default=None,
                        help='可选：同分辨率 HR 真值 .h5，用于计算中心视图 PSNR')
    parser.add_argument('--checkpoint', type=str,
                        default='liif/weights/edsr-baseline-liif.pth',
                        help='LIIF 预训练权重路径')
    parser.add_argument('--device', type=str, default='cuda',
                        help='cuda 或 cpu')
    parser.add_argument('--batch_views', type=int, default=0,
                        help='每批推理视图数，0 表示一次性全部推理；大图可设为 4/8')
    parser.add_argument('--save_center', type=str, default=None,
                        help='保存中心视图为图片（png/bmp）')
    args = parser.parse_args()

    LF = load_lf_h5(args.input)
    if LF.ndim != 5:
        raise ValueError(f'LF 必须是 5 维，当前 shape={LF.shape}')

    # 统一规范化为 [C, U, V, H, W]
    if LF.shape[0] == 3:
        C, U, V, H, W = LF.shape
        views = LF.transpose(1, 2, 3, 4, 0)  # [U,V,H,W,C]
    elif LF.shape[-1] == 3:
        U, V, H, W, C = LF.shape
        views = LF
        LF = LF.transpose(4, 0, 1, 2, 3)
    else:
        raise ValueError(f'无法识别颜色维度，shape={LF.shape}')

    print(f'Loaded LF {U}x{V}x{H}x{W}x{C}, target scale={args.scale:.3f}, device={args.device}')

    sr = LightFieldLIIF(args.checkpoint, device=args.device)
    views_flat = views.reshape(U * V, H, W, C)
    sr_views = sr.super_resolve_views(views_flat, scale=args.scale,
                                      batch_views=args.batch_views)

    N, Ho, Wo, C2 = sr_views.shape
    out_lf = sr_views.reshape(U, V, Ho, Wo, C2).transpose(4, 0, 1, 2, 3)

    if args.output is None:
        stem = Path(args.input).stem
        args.output = f'{stem}_x{args.scale:.2f}_liif.h5'
    save_lf_h5(args.output, out_lf)
    print(f'Saved SR LF: {args.output}, shape={out_lf.shape}')

    # 保存中心视图
    if args.save_center:
        try:
            import imageio
            imageio.imwrite(args.save_center, sr_views[(U * V) // 2])
            print(f'Saved center view: {args.save_center}')
        except Exception as e:
            print(f'Warning: save_center failed: {e}')

    # 若有真值，仅计算中心视图 PSNR（可作 smoke test / 快速验证）
    if args.target:
        tgt = load_lf_h5(args.target)
        if tgt.shape[0] == 3:
            _, Ut, Vt, Ht, Wt = tgt.shape
            tgt_views = tgt.transpose(1, 2, 3, 4, 0)
        else:
            Ut, Vt, Ht, Wt, _ = tgt.shape
            tgt_views = tgt
        cu, cv = U // 2, V // 2
        center_sr = sr_views[cu * V + cv]
        center_hr = tgt_views[cu, cv]
        psnr = calc_psnr_uint8(center_sr, center_hr)
        print(f'Center view PSNR (vs --target): {psnr:.2f} dB')


if __name__ == '__main__':
    main()
