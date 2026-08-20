import sys
import unittest
from argparse import Namespace

sys.argv = ['sparse_epit_test']

import torch
from einops import rearrange

from model.SSR.EPIT_SSR import get_model


def _sai_id_tensor(angRes, h=8, w=8):
    ids = torch.arange(angRes * angRes, dtype=torch.float32).view(angRes, angRes, 1, 1)
    return ids.expand(angRes, angRes, h, w).contiguous()


class SparseEPITShapeTests(unittest.TestCase):
    def test_sai_angular_order_is_row_major(self):
        for angRes in (3, 5):
            ids = _sai_id_tensor(angRes)
            flat = rearrange(ids, 'u v h w -> 1 1 (u v) h w')
            restored = rearrange(flat, '1 1 (u v) h w -> 1 1 u v h w', u=angRes, v=angRes)
            self.assertTrue(torch.equal(restored, ids.unsqueeze(0).unsqueeze(0)))

    def test_horizontal_and_vertical_epi_roundtrip(self):
        for angRes in (3, 5):
            h = 8
            w = 8
            x = rearrange(_sai_id_tensor(angRes, h, w), 'u v hh ww -> 1 1 (u v) hh ww')

            horizontal = rearrange(x, 'b c (u v) hh ww -> b c (v ww) u hh', u=angRes, v=angRes)
            restored_h = rearrange(horizontal, 'b c (v ww) u hh -> b c (u v) hh ww', u=angRes, v=angRes, hh=h, ww=w)
            self.assertTrue(torch.equal(restored_h, x))

            vertical = rearrange(x, 'b c (u v) hh ww -> b c (u hh) v ww', u=angRes, v=angRes)
            restored_v = rearrange(vertical, 'b c (u hh) v ww -> b c (u v) hh ww', u=angRes, v=angRes, hh=h, ww=w)
            self.assertTrue(torch.equal(restored_v, x))

    def test_model_3x3_output_shape(self):
        args = Namespace(angRes_in=3, scale_factor=2)
        net = get_model(args).eval()
        x = torch.randn(1, 3, 3, 3, 8, 8)
        with torch.no_grad():
            out = net(x)['SR']
        self.assertEqual(out.shape, (1, 3, 3, 3, 16, 16))

    def test_model_5x5_default_shape(self):
        args = Namespace(angRes_in=5, scale_factor=2)
        net = get_model(args).eval()
        x = torch.randn(1, 3, 5, 5, 8, 8)
        with torch.no_grad():
            out = net(x)['SR']
        self.assertEqual(out.shape, (1, 3, 5, 5, 16, 16))

    def test_mismatched_angular_input_is_rejected(self):
        args = Namespace(angRes_in=3, scale_factor=2)
        net = get_model(args).eval()
        x = torch.randn(1, 3, 5, 3, 8, 8)
        with self.assertRaises(ValueError):
            net(x)


if __name__ == '__main__':
    unittest.main()
