import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from utils.utils import LF_rgb2ycbcr, LF_ycbcr2rgb, LF_interpolate
from model.SSR.EPIT_SSR import AltFilter


class get_model(nn.Module):
    """Multi-to-One Sparse EPIT.

    Input : LR LF [B, 3, U, V, H, W] (e.g. 3x3 = 9 views)
    Output: center-view HR [B, 3, 1, 1, sH, sW]

    Reuses the EPIT encoder (conv_init0 + conv_init + 5x AltFilter) on all
    views, fuses center-view feature with the mean context of the other views,
    then a fixed-scale PixelShuffle decoder produces only the center image.
    """

    def __init__(self, args):
        super(get_model, self).__init__()
        channels = 64
        self.angRes = int(args.angRes_in)
        if self.angRes < 1:
            raise ValueError('args.angRes_in must be a positive integer')
        if float(args.scale_factor) != int(args.scale_factor):
            raise ValueError('SparseEPIT_M2O uses PixelShuffle and requires an integer scale_factor')
        self.scale = int(args.scale_factor)
        self.channels = channels

        #################### Shared EPIT Encoder ####################
        self.conv_init0 = nn.Sequential(
            nn.Conv3d(1, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=False))
        self.conv_init = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.altblock = nn.Sequential(
            AltFilter(self.angRes, channels),
            AltFilter(self.angRes, channels),
            AltFilter(self.angRes, channels),
            AltFilter(self.angRes, channels),
            AltFilter(self.angRes, channels),
        )

        #################### Multi-view Fusion ####################
        # center feature [B,64,H,W] + mean context of other views [B,64,H,W]
        self.fusion = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        )

        #################### Fixed-scale Decoder ####################
        self.upsampling = nn.Sequential(
            nn.Conv2d(channels, channels * self.scale ** 2, kernel_size=1, padding=0, bias=False),
            nn.PixelShuffle(self.scale),
            nn.LeakyReLU(0.2),
            nn.Conv2d(channels, 1, kernel_size=3, padding=1, bias=False),
        )

    def forward(self, lr, info=None):
        [b, c, u, v, h, w] = lr.size()
        if c != 3:
            raise ValueError('SparseEPIT_M2O expects RGB input with c=3, got c=%d' % c)
        if u != self.angRes or v != self.angRes:
            raise ValueError('SparseEPIT_M2O angRes=%d, but input angular shape is %dx%d' % (self.angRes, u, v))

        center_u = u // 2
        center_v = v // 2
        center_idx = center_u * v + center_v

        # ycbcr + bicubic baseline for the center view
        lr_ycbcr = LF_rgb2ycbcr(lr)
        sr_ycbcr = LF_interpolate(lr_ycbcr, scale_factor=self.scale, mode='bicubic')
        sr_center = sr_ycbcr[:, :, center_u, center_v]  # [B,3,sH,sW]

        # shared encoder on all views (Y channel only)
        x = rearrange(lr_ycbcr[:, 0:1, :, :, :, :], 'b c u v h w -> b c (u v) h w')
        buffer = self.conv_init0(x)                       # [B,64,N,H,W]
        buffer = self.conv_init(buffer) + buffer          # [B,64,N,H,W]
        buffer = self.altblock(buffer) + buffer           # [B,64,N,H,W]

        # fusion: center feature + mean context of other views
        feat = rearrange(buffer, 'b c n h w -> b n c h w')             # [B,N,64,H,W]
        center_feat = feat[:, center_idx]                              # [B,64,H,W]
        others = torch.cat([feat[:, :center_idx], feat[:, center_idx + 1:]], dim=1)  # [B,N-1,64,H,W]
        context = others.mean(dim=1)                                   # [B,64,H,W]
        fused = self.fusion(torch.cat([center_feat, context], dim=1))  # [B,64,H,W]

        # decode only the center image
        y = self.upsampling(fused)                        # [B,1,sH,sW]
        sr_center[:, 0:1] += y.float()

        out = {}
        out['SR'] = LF_ycbcr2rgb(sr_center.unsqueeze(2).unsqueeze(3))  # [B,3,1,1,sH,sW]
        return out


class get_loss(nn.Module):
    """L1 loss on the center view of the HR LF."""

    def __init__(self, args):
        super(get_loss, self).__init__()
        self.criterion_Loss = torch.nn.L1Loss()

    def forward(self, out, HR, degrade_info=None):
        # out['SR']: [B,3,1,1,sH,sW]; HR: [B,3,U,V,sH,sW]
        cu = HR.shape[2] // 2
        cv = HR.shape[3] // 2
        hr_center = HR[:, :, cu:cu + 1, cv:cv + 1, :, :]
        return self.criterion_Loss(out['SR'], hr_center)


def weights_init(m):
    pass
