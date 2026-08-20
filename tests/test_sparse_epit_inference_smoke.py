import sys
import unittest
from argparse import Namespace

sys.argv = ['sparse_epit_test']

import torch

from model.SSR.EPIT_SSR import get_model


class SparseEPITInferenceSmokeTests(unittest.TestCase):
    def _run_inference(self, angRes, spatial):
        args = Namespace(angRes_in=angRes, scale_factor=2)
        net = get_model(args).eval()
        x = torch.randn(1, 3, angRes, angRes, spatial, spatial)
        with torch.no_grad():
            out = net(x)['SR']
        expected_h = spatial * 2
        expected_w = spatial * 2
        self.assertEqual(out.shape, (1, 3, angRes, angRes, expected_h, expected_w))
        self.assertTrue(torch.isfinite(out).all())

    def test_inference_3x3(self):
        self._run_inference(3, 16)

    def test_inference_5x5_original(self):
        self._run_inference(5, 16)


if __name__ == '__main__':
    unittest.main()
