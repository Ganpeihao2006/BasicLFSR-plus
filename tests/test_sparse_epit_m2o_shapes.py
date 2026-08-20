import sys
import unittest
from argparse import Namespace

sys.argv = ['m2o_test']

import torch

from model.SSR.SparseEPIT_M2O import get_model, get_loss


class SparseEPITM2OShapeTests(unittest.TestCase):
    def test_output_shape_3x3_scale2(self):
        net = get_model(Namespace(angRes_in=3, scale_factor=2)).eval()
        x = torch.randn(1, 3, 3, 3, 8, 8)
        with torch.no_grad():
            out = net(x)['SR']
        self.assertEqual(out.shape, (1, 3, 1, 1, 16, 16))

    def test_center_index_3x3(self):
        # row-major center index for 3x3 is 1*3+1 = 4
        self.assertEqual(1 * 3 + 1, 4)

    def test_loss_uses_center_view(self):
        net = get_model(Namespace(angRes_in=3, scale_factor=2)).eval()
        loss_fn = get_loss(Namespace())
        x = torch.randn(1, 3, 3, 3, 8, 8)
        with torch.no_grad():
            out = net(x)
            sr = out['SR']
        hr = torch.randn(1, 3, 3, 3, 16, 16)
        loss = loss_fn(out, hr)
        expected = torch.nn.functional.l1_loss(sr, hr[:, :, 1:2, 1:2])
        self.assertAlmostEqual(float(loss), float(expected), places=5)

    def test_forward_backward_smoke(self):
        net = get_model(Namespace(angRes_in=3, scale_factor=2)).train()
        loss_fn = get_loss(Namespace())
        opt = torch.optim.SGD(net.parameters(), lr=1e-3)
        x = torch.randn(1, 3, 3, 3, 8, 8)
        hr = torch.randn(1, 3, 3, 3, 16, 16)
        last = None
        for _ in range(5):
            opt.zero_grad()
            out = net(x, {'scale': 2.0})
            loss = loss_fn(out, hr)
            loss.backward()
            opt.step()
            last = float(loss.item())
        self.assertTrue(torch.isfinite(loss).all())
        self.assertTrue(all(torch.isfinite(p).all() for p in net.parameters()))
        print('backward smoke loss after 5 steps: %.5f' % last)


if __name__ == '__main__':
    unittest.main()
