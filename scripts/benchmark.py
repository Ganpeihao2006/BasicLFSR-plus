#!/usr/bin/env python
"""Unified FlatLight benchmark.

Synthetic smoke mode (default):
  python scripts/benchmark.py --model_name EPIT_SSR --angRes 3 --scale_factor 2

Real test-set mode:
  python scripts/benchmark.py --model_name EPIT_SSR --angRes 5 --scale_factor 2 \
      --checkpoint path.pth --test_dir E:/BasicLFSR-plus/data_for_test/SSR

Bicubic baseline (no checkpoint needed):
  python scripts/benchmark.py --model_name Bicubic --angRes 5 --scale_factor 2 \
      --test_dir E:/BasicLFSR-plus/data_for_test/SSR
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import importlib
import sys
import time
import uuid
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unified FlatLight benchmark")
    p.add_argument("--model_name", default="EPIT_SSR", choices=["EPIT_SSR", "EPIT_LIIF", "Bicubic"])
    p.add_argument("--angRes", type=int, default=3, help="square angular resolution")
    p.add_argument("--scale_factor", type=float, default=2.0)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--device", default="cpu")
    p.add_argument("--size", type=int, default=32, help="LR size for synthetic mode")
    p.add_argument("--reps", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lpips", action="store_true")
    p.add_argument("--registry", default=str(ROOT / "experiments" / "registry.csv"))
    p.add_argument("--artifact_dir", default=str(ROOT / "experiments" / "artifacts"))
    p.add_argument("--test_dir", default=None, help="directory of per-dataset H5 test dirs")
    p.add_argument("--test_datasets", nargs="*", default=None)
    p.add_argument("--max_scenes", type=int, default=None)
    p.add_argument("--blur_sig", type=float, default=0.0)
    p.add_argument("--blur_type", default="iso_gaussian")
    return p.parse_args(argv)


def new_experiment_id() -> str:
    return f"EXP-{dt.datetime.now().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:8]}"


class BicubicBaseline:
    def __call__(self, lr, info=None):
        from utils.utils import LF_interpolate
        scale = float(info["scale"]) if isinstance(info, dict) and "scale" in info else 1.0
        return {"SR": LF_interpolate(lr, scale_factor=scale, mode="bicubic")}

    def parameters(self):
        return iter(())


def load_model(model_name: str, angRes: int, scale_factor: float, checkpoint: str | None, device: str):
    if model_name == "Bicubic":
        return BicubicBaseline(), "bicubic"

    saved_argv = sys.argv[:]
    sys.argv = ["flatlight_benchmark"]
    try:
        from utils.utils import LF_rgb2ycbcr  # noqa: F401
        from utils.MultiDegradation import LF_Bicubic  # noqa: F401
        mod = importlib.import_module(f"model.SSR.{model_name}")
    finally:
        sys.argv = saved_argv

    if model_name == "EPIT_SSR":
        if float(scale_factor) != int(scale_factor):
            raise ValueError("EPIT_SSR requires an integer scale_factor")
        scale_factor = int(scale_factor)

    net = mod.get_model(Namespace(angRes_in=angRes, scale_factor=scale_factor)).to(device).eval()
    checkpoint_status = "missing_random_init"
    if checkpoint:
        state = torch.load(checkpoint, map_location=device)
        sd = state.get("state_dict", state)
        try:
            net.load_state_dict(sd)
            checkpoint_status = "loaded"
        except Exception:
            sd = {k.removeprefix("module."): v for k, v in sd.items()}
            net.load_state_dict(sd)
            checkpoint_status = "loaded"
    return net, checkpoint_status


def make_synthetic_lf(angRes: int, h: int, w: int, seed: int) -> torch.Tensor:
    torch.manual_seed(seed)
    ys = torch.linspace(-1.0, 1.0, h).view(1, 1, 1, 1, h, 1)
    xs = torch.linspace(-1.0, 1.0, w).view(1, 1, 1, 1, 1, w)
    uu = torch.arange(angRes).float().view(1, 1, angRes, 1, 1, 1)
    vv = torch.arange(angRes).float().view(1, 1, 1, angRes, 1, 1)
    base = 0.5 + 0.25 * torch.sin(3 * ys + 0.4 * uu + 2 * xs + 0.3 * vv) + 0.25 * torch.cos(5 * ys - 4 * xs)
    return base.repeat(1, 3, 1, 1, 1, 1).clamp(0.0, 1.0)


def y_channel(lf: torch.Tensor) -> torch.Tensor:
    from utils.utils import LF_rgb2ycbcr
    return LF_rgb2ycbcr(lf)[:, 0:1]


def crop_same(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    h = min(a.shape[-2], b.shape[-2])
    w = min(a.shape[-1], b.shape[-1])
    return a[..., :h, :w], b[..., :h, :w]


def compute_psnr_ssim(sr: torch.Tensor, target: torch.Tensor) -> tuple[float, float]:
    from skimage.metrics import peak_signal_noise_ratio
    from skimage.metrics import structural_similarity
    sr, target = crop_same(sr, target)
    sr_y = y_channel(sr)[0, 0].detach().cpu().numpy()
    tg_y = y_channel(target)[0, 0].detach().cpu().numpy()
    angRes = sr_y.shape[0]
    psnr = 0.0
    ssim = 0.0
    for u in range(angRes):
        for v in range(angRes):
            psnr += peak_signal_noise_ratio(tg_y[u, v], sr_y[u, v], data_range=1.0)
            ssim += structural_similarity(tg_y[u, v], sr_y[u, v], data_range=1.0, gaussian_weights=True)
    n = angRes * angRes
    return psnr / n, ssim / n


_LPIPS_CACHE: dict = {}


def compute_lpips(sr: torch.Tensor, target: torch.Tensor, device: str) -> float | None:
    key = ("alex", device)
    if key not in _LPIPS_CACHE:
        try:
            import lpips
            _LPIPS_CACHE[key] = lpips.LPIPS(net="alex", verbose=False).to(device)
        except Exception:
            return None
    fn = _LPIPS_CACHE[key]
    sr, target = crop_same(sr, target)
    c = sr.shape[2] // 2
    a = (sr[0, :, c, c] * 2 - 1).unsqueeze(0)
    b = (target[0, :, c, c] * 2 - 1).unsqueeze(0)
    with torch.no_grad():
        return float(fn(a.to(device), b.to(device)).item())


def save_visualization(sr: torch.Tensor, target: torch.Tensor, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    sr, target = crop_same(sr, target)
    c = sr.shape[2] // 2
    sr_c = sr[0, :, c, c].permute(1, 2, 0).detach().cpu().numpy().clip(0, 1)
    tg_c = target[0, :, c, c].permute(1, 2, 0).detach().cpu().numpy().clip(0, 1)
    diff = np.abs(sr_c - tg_c).mean(axis=-1)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(sr_c); axes[0].set_title("SR center")
        axes[1].imshow(tg_c); axes[1].set_title("Target center")
        axes[2].imshow(diff, cmap="magma"); axes[2].set_title("|SR-Target|")
        for ax in axes:
            ax.axis("off")
        fig.savefig(path, dpi=110, bbox_inches="tight")
        plt.close(fig)
    except Exception:
        import imageio
        imageio.imwrite(str(path.with_suffix(".sr.png")), (sr_c * 255).astype("uint8"))
        imageio.imwrite(str(path.with_suffix(".target.png")), (tg_c * 255).astype("uint8"))
        imageio.imwrite(str(path.with_suffix(".diff.png")), (diff * 255).astype("uint8"))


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


def load_center_test_lf(h5_path: Path, angRes: int) -> torch.Tensor:
    import h5py
    with h5py.File(h5_path, "r") as f:
        lf = np.array(f["LF"]).astype(np.float32)
    lf = torch.from_numpy(lf).unsqueeze(0)
    _, _, U, V, H, W = lf.shape
    return lf[:, :, (U - angRes) // 2:(U + angRes) // 2, (V - angRes) // 2:(V + angRes) // 2, :, :]


def degrade_ssr(lf: torch.Tensor, scale: float, blur_type: str, sig: float):
    from utils.MultiDegradation import LF_Blur, LF_Bicubic
    blur = LF_Blur(kernel_size=21, blur_type=blur_type, sig=sig, lambda_1=0.0, lambda_2=0.0, theta=0.0)
    lf_blur = blur(lf)[0]
    lf_input = LF_Bicubic(lf_blur, scale=1.0 / scale)
    return lf_input, lf


def run_real_test(cli, net, device):
    test_dir = Path(cli.test_dir)
    datasets = cli.test_datasets or sorted(p.name for p in test_dir.iterdir() if p.is_dir())
    scale = cli.scale_factor
    all_psnr = []
    all_ssim = []
    all_lpips = []
    timing = []
    last = (None, None)
    for ds in datasets:
        ds_dir = test_dir / ds
        if not ds_dir.is_dir():
            continue
        files = sorted(ds_dir.glob("*.h5"))
        if cli.max_scenes:
            files = files[:cli.max_scenes]
        for fp in files:
            lf = load_center_test_lf(fp, cli.angRes).to(device)
            lr, hr = degrade_ssr(lf, scale, cli.blur_type, cli.blur_sig)
            with torch.no_grad():
                t0 = time.perf_counter()
                out = net(lr, {"scale": scale})
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                timing.append((time.perf_counter() - t0) * 1000)
                sr = out["SR"]
            psnr, ssim = compute_psnr_ssim(sr, hr)
            lp = compute_lpips(sr, hr, device) if cli.lpips else None
            all_psnr.append(psnr)
            all_ssim.append(ssim)
            if lp is not None:
                all_lpips.append(lp)
            last = (sr, hr)
    return {
        "psnr": float(np.mean(all_psnr)) if all_psnr else float("nan"),
        "ssim": float(np.mean(all_ssim)) if all_ssim else float("nan"),
        "lpips": float(np.mean(all_lpips)) if all_lpips else None,
        "runtime_ms": float(np.mean(timing)) if timing else float("nan"),
        "n_scenes": len(all_psnr),
        "last": last,
        "datasets": ",".join(datasets),
    }


def main() -> None:
    cli = parse_args()
    _saved_argv = sys.argv[:]
    sys.argv = ["flatlight_benchmark"]
    try:
        import utils.utils  # noqa: F401  (imports option.py; protect its parse_args)
        import utils.MultiDegradation  # noqa: F401
    finally:
        sys.argv = _saved_argv

    device = cli.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    net, checkpoint_status = load_model(cli.model_name, cli.angRes, cli.scale_factor, cli.checkpoint, device)
    params = sum(p.numel() for p in net.parameters()) if hasattr(net, "parameters") else 0
    experiment_id = new_experiment_id()

    if cli.test_dir:
        res = run_real_test(cli, net, device)
        viz = Path(cli.artifact_dir) / f"{experiment_id}_center.png"
        if res["last"][0] is not None:
            save_visualization(res["last"][0], res["last"][1], viz)
        else:
            viz = Path(cli.artifact_dir) / f"{experiment_id}.none"
        degradation = f"{cli.blur_type}_sig{cli.blur_sig}_bicubic_down"
        status = "bicubic" if cli.model_name == "Bicubic" else checkpoint_status
        notes = "real test H5 evaluation"
        row = {
            "experiment_id": experiment_id,
            "name": f"{cli.model_name}_{cli.angRes}x{cli.angRes}_x{cli.scale_factor:g}",
            "task": "SSR", "model_name": cli.model_name, "angRes": str(cli.angRes),
            "scale_factor": f"{cli.scale_factor:g}", "variable_scale": "False",
            "datasets": res["datasets"], "degradation": degradation, "seed": str(cli.seed),
            "status": status, "command": "python " + " ".join(sys.argv), "log_path": str(viz),
            "checkpoint_path": cli.checkpoint or "", "psnr": f"{res['psnr']:.4f}",
            "ssim": f"{res['ssim']:.6f}",
            "lpips": f"{res['lpips']:.6f}" if res["lpips"] is not None else "NA",
            "notes": notes, "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        }
        append_registry(Path(cli.registry), row)
        print(f"experiment_id={experiment_id}")
        print(f"model={cli.model_name} angRes={cli.angRes} scale={cli.scale_factor:g} scenes={res['n_scenes']}")
        print(f"checkpoint_status={checkpoint_status} params={params}")
        print(f"runtime_ms={res['runtime_ms']:.3f}")
        print(f"psnr={res['psnr']:.4f} ssim={res['ssim']:.6f} lpips={res['lpips'] if res['lpips'] is not None else 'NA'}")
        print(f"visualization={viz}")
        return

    from utils.MultiDegradation import LF_Bicubic
    h_out = int(round(cli.size * cli.scale_factor))
    w_out = int(round(cli.size * cli.scale_factor))
    hr = make_synthetic_lf(cli.angRes, h_out, w_out, cli.seed).to(device)
    lr = LF_Bicubic(hr, scale=1.0 / cli.scale_factor).to(device)
    with torch.no_grad():
        _ = net(lr, {"scale": cli.scale_factor})
        t0 = time.perf_counter()
        for _ in range(cli.reps):
            out = net(lr, {"scale": cli.scale_factor})
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        elapsed = (time.perf_counter() - t0) / cli.reps
        sr = out["SR"]

    psnr, ssim = compute_psnr_ssim(sr, hr)
    lp = compute_lpips(sr, hr, device) if cli.lpips else None
    viz = Path(cli.artifact_dir) / f"{experiment_id}_center.png"
    save_visualization(sr, hr, viz)
    row = {
        "experiment_id": experiment_id,
        "name": f"smoke_{cli.model_name}_{cli.angRes}x{cli.angRes}_x{cli.scale_factor:g}",
        "task": "SSR", "model_name": cli.model_name, "angRes": str(cli.angRes),
        "scale_factor": f"{cli.scale_factor:g}", "variable_scale": "False",
        "datasets": "synthetic", "degradation": "bicubic_downsample", "seed": str(cli.seed),
        "status": "smoke" if checkpoint_status == "missing_random_init" else checkpoint_status,
        "command": "python " + " ".join(sys.argv), "log_path": str(viz),
        "checkpoint_path": cli.checkpoint or "", "psnr": f"{psnr:.4f}", "ssim": f"{ssim:.6f}",
        "lpips": f"{lp:.6f}" if lp is not None else "NA",
        "notes": "random-init synthetic smoke; metrics not a real evaluation",
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
    }
    append_registry(Path(cli.registry), row)
    print(f"experiment_id={experiment_id}")
    print(f"model={cli.model_name} angRes={cli.angRes} scale={cli.scale_factor:g}")
    print(f"checkpoint_status={checkpoint_status} params={params}")
    print(f"inference_time_ms={elapsed * 1000:.3f}")
    print(f"psnr={psnr:.4f} ssim={ssim:.6f} lpips={lp if lp is not None else 'NA'}")
    print(f"visualization={viz}")


if __name__ == "__main__":
    main()
