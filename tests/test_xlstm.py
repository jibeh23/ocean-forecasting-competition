import math
import unittest

import torch
import torch.nn.functional as F

from src.model import build_model
from src.xlstm import XLSTM, mlstm_parallel


class XLSTMTests(unittest.TestCase):
    def test_parallel_mlstm_matches_recurrent_form(self):
        torch.manual_seed(0)
        B, NH, T, D = 2, 3, 14, 8
        q, k, v = torch.randn(3, B, NH, T, D).unbind(0)
        i_pre, f_pre = torch.randn(B, NH, T) * 2, torch.randn(B, NH, T) + 2
        parallel = mlstm_parallel(q, k, v, i_pre, f_pre, eps=0.0)
        C, n, outputs = torch.zeros(B, NH, D, D), torch.zeros(B, NH, D), []
        for t in range(T):
            f, i = torch.sigmoid(f_pre[..., t])[..., None], torch.exp(i_pre[..., t])[..., None]
            k_t = k[..., t, :] / math.sqrt(D)
            C = f[..., None] * C + i[..., None] * v[..., t, :, None] * k_t[..., None, :]
            n = f * n + i * k_t
            numerator = (C @ q[..., t, :, None]).squeeze(-1)
            outputs.append(numerator / (n * q[..., t, :]).sum(-1, keepdim=True).abs().clamp_min(1))
        self.assertTrue(torch.allclose(parallel, torch.stack(outputs, 2), atol=1e-4))

    def test_starts_at_persistence_for_every_layout(self):
        x, doy = torch.randn(3, 14, 4, 5) + 27, torch.tensor([0.0, 100.0, 364.0])
        for layout in ["none", "middle", "alternate", "all"]:
            for mode in ["map", "cell"]:
                model = XLSTM(grid_shape=(4, 5), input_mean=27, input_std=2, token_mode=mode, embedding_dim=16,
                              num_blocks=2, slstm_layout=layout, climatology_order=2)
                prediction = model(x, doy)
                self.assertEqual(tuple(prediction.shape), (3, 3, 4, 5))
                self.assertTrue(torch.allclose(prediction, x[:, -1:].repeat(1, 3, 1, 1)))
                prediction.sum().backward()

    def test_ridge_skip_recovers_linear_trend(self):
        torch.manual_seed(0)
        base = torch.randn(64, 1, 4, 5) + 27
        trend = torch.randn(64, 1, 1, 1) * 0.1
        series = base + trend * torch.arange(17).view(1, 17, 1, 1)
        X, y = series[:, :14], series[:, 14:]
        model = XLSTM(grid_shape=(4, 5), input_mean=27, input_std=1, embedding_dim=16, num_blocks=1)
        model.fit_linear_skip(X, y, ridge_lambda=1e-6)
        self.assertLess(float(F.mse_loss(model(X), y)), 1e-4)

    def test_build_model_round_trip(self):
        config = {"token_mode": "map", "embedding_dim": 16, "num_blocks": 2, "climatology_order": 2}
        model = build_model("xlstm", input_mean=27, input_std=2, grid_shape=(4, 5), **config)
        clone = build_model("xlstm", input_mean=27, input_std=2, grid_shape=(4, 5), **config)
        clone.load_state_dict(model.state_dict())
        x, doy = torch.randn(2, 14, 4, 5) + 27, torch.tensor([10.0, 200.0])
        self.assertTrue(torch.allclose(model(x, doy), clone(x, doy)))


if __name__ == "__main__":
    unittest.main()
