import os
import torch
import numpy as np
from PIL import Image
import models
from utils import make_coord


class VariableScaleSR:
    def __init__(self, checkpoint_path, device="cuda"):
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"权重文件不存在: {checkpoint_path}")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA 不可用，请使用 device='cpu'")
        if device == "cuda":
            torch.cuda.empty_cache()
        ckpt = torch.load(checkpoint_path, map_location=device)
        self.model = models.make(ckpt["model"], load_sd=True).to(device)
        self.model.eval()
        self.device = device

    @torch.no_grad()
    def super_resolve(self, image, scale):
        h_in, w_in = image.shape[:2]
        h_out, w_out = int(h_in * scale), int(w_in * scale)

        # 1. numpy uint8 [0,255] → tensor [-1,1]
        t = torch.from_numpy(image).float().permute(2, 0, 1) / 255.0
        t = (t - 0.5) / 0.5
        t = t.unsqueeze(0).to(self.device)

        self.model.gen_feat(t)

        coord = make_coord((h_out, w_out)).to(self.device)
        cell = torch.ones_like(coord)
        cell[:, 0] *= 2 / h_out
        cell[:, 1] *= 2 / w_out
        coord = coord.unsqueeze(0)
        cell = cell.unsqueeze(0)

        preds = []
        for start in range(0, coord.shape[1], 30000):
            end = min(start + 30000, coord.shape[1])
            preds.append(
                self.model.query_rgb(coord[:, start:end], cell[:, start:end])
            )
        pred = torch.cat(preds, dim=1)

        # 5. tensor [-1,1] → numpy uint8 [0,255]
        pred = (pred * 0.5 + 0.5).clamp(0, 1)
        pred = pred.view(h_out, w_out, 3).cpu().numpy()
        return (pred * 255).clip(0, 255).astype(np.uint8)

    def super_resolve_file(self, input_path, scale, output_path):
        img = np.array(Image.open(input_path).convert("RGB"))
        result = self.super_resolve(img, scale)
        Image.fromarray(result).save(output_path)
