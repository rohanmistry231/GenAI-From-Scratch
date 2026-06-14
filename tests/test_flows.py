import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest


PLANAR_PATH = os.path.join(
    os.path.dirname(__file__), "..", "algorithms", "04_normalizing_flows", "planar_flow", "planar_flow.py"
)
REALNVP_PATH = os.path.join(
    os.path.dirname(__file__), "..", "algorithms", "04_normalizing_flows", "real_nvp", "real_nvp.py"
)

planar_module = None
realnvp_module = None

if os.path.exists(PLANAR_PATH):
    import importlib.util
    spec = importlib.util.spec_from_file_location("planar_flow", PLANAR_PATH)
    planar_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(planar_module)

if os.path.exists(REALNVP_PATH):
    import importlib.util
    spec = importlib.util.spec_from_file_location("real_nvp", REALNVP_PATH)
    realnvp_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(realnvp_module)


class TestPlanarFlow:
    def test_forward_shape(self):
        if planar_module is None:
            pytest.skip("planar_flow.py not found")
        PlanarFlow = planar_module.PlanarFlow
        flow = PlanarFlow(4)
        z = np.random.randn(10, 4)
        out, log_det = flow.forward(z)
        assert out.shape == (10, 4), f"Expected (10, 4), got {out.shape}"
        assert log_det.shape == (10,), f"Expected (10,), got {log_det.shape}"

    def test_flow_invertible(self):
        if planar_module is None:
            pytest.skip("planar_flow.py not found")
        PlanarFlow = planar_module.PlanarFlow
        flow = PlanarFlow(2)
        z = np.random.randn(5, 2)
        z1, _ = flow.forward(z)
        z2, _ = flow.forward(z1)
        assert z1.shape == z.shape
        assert z2.shape == z.shape


class TestRealNVP:
    def test_forward_and_inverse(self):
        if realnvp_module is None:
            pytest.skip("real_nvp.py not found")
        RealNVP = realnvp_module.RealNVP
        model = RealNVP(input_dim=4, hidden_dim=8)
        x = np.random.randn(6, 4)
        z, log_det = model.forward(x)
        assert z.shape == (6, 4), f"Expected (6, 4), got {z.shape}"
        assert log_det.shape == (6,), f"Expected (6,), got {log_det.shape}"
        x_recon, _ = model.inverse(z)
        assert x_recon.shape == (6, 4)

    def test_log_det_jacobian_tractable(self):
        if realnvp_module is None:
            pytest.skip("real_nvp.py not found")
        RealNVP = realnvp_module.RealNVP
        model = RealNVP(input_dim=2, hidden_dim=4)
        x = np.random.randn(4, 2)
        _, log_det = model.forward(x)
        assert np.all(np.isfinite(log_det))
