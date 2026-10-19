import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.evaluate import rmse
from src.itransformer import ITransformer
from src.model import build_model
from src.train import fit


class ITransformerTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.ones((4, 5), bool); self.mask[0, :2] = False
        self.x, self.doy = torch.randn(3, 14, 4, 5) + 27, torch.tensor([0.0, 100.0, 364.0])

    def test_starts_at_persistence(self):
        for use_norm in [True, False]:
            model = ITransformer(grid_shape=(4, 5), input_mean=27, input_std=2, mask=self.mask, d_model=16, n_heads=4, d_ff=32, use_norm=use_norm)
            prediction = model(self.x, self.doy)
            self.assertEqual(tuple(prediction.shape), (3, 3, 4, 5))
            self.assertTrue(torch.allclose(prediction, self.x[:, -1:].repeat(1, 3, 1, 1)))
            prediction.sum().backward()
            self.assertIsNotNone(model.projector.weight.grad)

    def test_land_cells_stay_persistence(self):
        model = ITransformer(grid_shape=(4, 5), input_mean=27, input_std=2, mask=self.mask, d_model=16, n_heads=4, d_ff=32)
        torch.nn.init.normal_(model.projector.weight)
        prediction = model(self.x, self.doy)
        land = torch.from_numpy(~self.mask)
        self.assertTrue(torch.equal(prediction[:, :, land], self.x[:, -1:].repeat(1, 3, 1, 1)[:, :, land]))
        self.assertFalse(torch.allclose(prediction[:, :, ~land], self.x[:, -1:].repeat(1, 3, 1, 1)[:, :, ~land]))

    def test_build_model_round_trip(self):
        config = {"d_model": 16, "n_heads": 4, "e_layers": 1, "d_ff": 32}
        model = build_model("itransformer", input_mean=27, input_std=2, grid_shape=(4, 5), mask=self.mask, **config).eval()
        clone = build_model("itransformer", input_mean=27, input_std=2, grid_shape=(4, 5), mask=self.mask, **config).eval()
        clone.load_state_dict(model.state_dict())
        self.assertTrue(torch.allclose(model(self.x, self.doy), clone(self.x, self.doy)))

    def test_fit_improves_on_synthetic_trend(self):
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as directory:
            paths = {}
            for split, n in [("train", 256), ("validation", 64)]:
                trend = rng.normal(0, 0.1, (n, 1, 1, 1)).astype(np.float32)
                series = 27 + rng.normal(0, 1, (n, 1, 4, 5)).astype(np.float32) + trend * np.arange(17, dtype=np.float32).reshape(1, 17, 1, 1)
                dates = np.datetime64("2010-01-01") + np.arange(n).astype("timedelta64[D]")
                paths[split] = Path(directory) / f"{split}.npz"
                np.savez(paths[split], X=series[:, :14], y=series[:, 14:], dates=dates, mask=self.mask)
            config = {"model": {"type": "itransformer", "d_model": 16, "n_heads": 4, "e_layers": 1, "d_ff": 32, "dropout": 0.0},
                      "data": {"train_file": str(paths["train"]), "validation_file": str(paths["validation"])},
                      "epochs": 15, "learning_rate": 0.003, "batch_size": 32, "device": "cpu", "num_threads": 1}
            validation = np.load(paths["validation"])
            persistence = float(rmse(torch.from_numpy(validation["X"][:, -1:]).repeat(1, 3, 1, 1), torch.from_numpy(validation["y"]), torch.from_numpy(self.mask)))
            result = fit(config, verbose=False)
            self.assertLess(result["best_score"], 0.5 * persistence)


if __name__ == "__main__":
    unittest.main()
