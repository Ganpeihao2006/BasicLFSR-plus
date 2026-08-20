#!/usr/bin/env python
"""Single-image SR baseline via the bundled EDSR-baseline + LIIF checkpoint."""

import argparse
import csv
import datetime as dt
import sys
import uuid
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REGISTRY_COLS = [
    "experiment_id", "name", "task", "model_name", "angRes", "scale_factor",
    "variable_scale", "datasets", "degradation", "seed", "status", "command",
    "log_path", "checkpoint_path", "psnr", "ssim", "lpips", "notes", "created_at",
]


def append_registry(registry: Path, row: dict[str, str]):
    registry.parent.mkdir(parents=True, exist_ok=True)
    exists = registry.exists()
    with registry.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=REGISTRY_COLS)
        if not exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in REGISTRY_COLS})


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=str(ROOT / "liif" / "weights" / "edsr-baseline-liif.pth"))
    p.add_argument("--test_dir", default=str(ROOT / "data_for_test" / "SSR"))
    p.add_argument("--scale", type=float, default=2.0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max_scenes", type=int, default=None)
    p.add_argument("--registry", default=str(ROOT / "experiments" / "registry.csv"))
    return p.parse_args()


def main():
    cli = parse_args()

    saved = sys.argv[:]
    sys.argv = ["sisr_probe"]
    try:
        from utils.utils import LF_rgb2ycbcr
        from utils.MultiDegradation import LF_Bicubic
    finally:
        sys.argv = saved
    sys.modules.pop("utils", None)

    from test_LF_LIIF import LightFieldLIIF
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    device = cli.device if cli.device != "cuda" or torch.cuda.is_available() else "cpu"
    model = LightFieldLIIF(cli.checkpoint, device=device)

    lpips_fn = None
    try:
        import lpips
        lpips_fn = lpips.LPIPS(net="alex", verbose=False).to(device)
    except Exception:
        lpips_fn = None

    test_dir = Path(cli.test_dir)
    files = []
    for ds in sorted(p.name for p in test_dir.iterdir() if p.is_dir()):
        files.extend((ds, fp) for fp in sorted((test_dir / ds).glob("*.h5")))
    if cli.max_scenes:
        files = files[: cli.max_scenes]

    psnrs, ssims, lpipss = [], [], []
    for ds, fp in files:
        with h5py.File(fp, "r") as f:
            lf = np.array(f["LF"]).astype(np.float32)
        _, U, V, H, W = lf.shape
        hr = lf[:, U // 2, V // 2, :, :]

        hr_t = torch.from_numpy(hr).unsqueeze(0).unsqueeze(2).unsqueeze(3)
        lr = LF_Bicubic(hr_t, scale=1.0 / cli.scale)[0, :, 0, 0, :, :].numpy()

        lr_u8 = np.clip(lr.transpose(1, 2, 0), 0, 1)
        lr_u8 = (lr_u8 * 255.0).round().astype(np.uint8)
        sr_u8 = model.super_resolve_views(np.expand_dims(lr_u8, 0), scale=cli.scale, batch_views=0)[0]
        sr = (sr_u8.astype(np.float32) / 255.0).transpose(2, 0, 1)

        h = min(hr.shape[-2], sr.shape[-2]); w = min(hr.shape[-1], sr.shape[-1])
        hr = hr[:, :h, :w]; sr = sr[:, :h, :w]

        sr_t = torch.from_numpy(sr).unsqueeze(0).unsqueeze(2).unsqueeze(3)
        hr_t = torch.from_numpy(hr).unsqueeze(0).unsqueeze(2).unsqueeze(3)
        ya = LF_rgb2ycbcr(sr_t)[0, 0, 0, 0].numpy()
        yb = LF_rgb2ycbcr(hr_t)[0, 0, 0, 0].numpy()
        psnr = peak_signal_noise_ratio(yb, ya, data_range=1.0)
        ssim = structural_similarity(yb, ya, data_range=1.0, gaussian_weights=True)

        lp = None
        if lpips_fn is not None:
            a = torch.from_numpy(sr[None]).float().to(device) * 2 - 1
            b = torch.from_numpy(hr[None]).float().to(device) * 2 - 1
            with torch.no_grad():
                lp = float(lpips_fn(a, b).item())

        psnrs.append(psnr); ssims.append(ssim)
        if lp is not None:
            lpipss.append(lp)
        print(f"{ds}/{fp.stem}: psnr={psnr:.4f} ssim={ssim:.6f} lpips={lp if lp is not None else 'NA'}", flush=True)

    mean_p, mean_s = float(np.mean(psnrs)), float(np.mean(ssims))
    mean_l = float(np.mean(lpipss)) if lpipss else None
    print("MEAN psnr=%.4f ssim=%.6f lpips=%s over %d scenes" % (mean_p, mean_s, mean_l if mean_l is not None else "NA", len(psnrs)))

    exp_id = f"EXP-{dt.datetime.now().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:8]}"
    row = {
        "experiment_id": exp_id,
        "name": "SingleViewLIIF_1x1_x2",
        "task": "SSR", "model_name": "SingleViewLIIF", "angRes": "1",
        "scale_factor": f"{cli.scale:g}", "variable_scale": "False",
        "datasets": ",".join(sorted(set(ds for ds, _ in files))),
        "degradation": "iso_gaussian_sig0_bicubic_down", "seed": "0",
        "status": "edsr_liif_pretrained",
        "command": "python " + " ".join(sys.argv), "log_path": "",
        "checkpoint_path": cli.checkpoint, "psnr": f"{mean_p:.4f}", "ssim": f"{mean_s:.6f}",
        "lpips": f"{mean_l:.6f}" if mean_l is not None else "NA",
        "notes": "single center view, EDSR-baseline+LIIF pretrained",
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
    }
    append_registry(Path(cli.registry), row)
    print("appended", exp_id)


if __name__ == "__main__":
    main()
