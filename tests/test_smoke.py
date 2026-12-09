"""CPU smoke tests on small synthetic tensors (no GX data, no checkpoints).

The GX snapshot layout is (B, T, species, Hermite m, Laguerre l, theta, kx, ky, real/imag); the tests shrink it so that
they run in seconds on a laptop.
"""
import importlib
import pkgutil

import pytest
import torch

import stellargx
import stellargx.eval

# Command-line scripts that parse arguments at import time (to be given main() guards).
SCRIPT_MODULES = {"stellargx.eval.targetb_arms"}


def _modules():
    for pkg in (stellargx, stellargx.eval):
        for m in pkgutil.iter_modules(pkg.__path__):
            name = f"{pkg.__name__}.{m.name}"
            if not m.ispkg and name not in SCRIPT_MODULES:
                yield name


@pytest.mark.parametrize("name", sorted(_modules()))
def test_import(name):
    importlib.import_module(name)


def test_autoencoder_roundtrip_shape():
    from stellargx.gx_vit import StellarFormer

    torch.manual_seed(0)
    nsp, nm, nl, nth, nkx, nky = 2, 4, 4, 16, 12, 6
    model = StellarFormer(
        n_species=nsp, Nm=nm, Nl=nl, ntheta=nth, kx=nkx, ky=nky, ri=2,
        patch_size=(8, 6, 3), embed_dim=32, spatial_depth=1, temporal_depth=1, velocity_depth=1,
        vel_dim=8, vel_num_heads=2, num_heads=2, max_time=2,
        use_geometry_conditioning=True, n_geo=12, bottleneck_dim=16, bottleneck_queries=2, bottleneck_depth=1,
    ).eval()
    x = torch.randn(1, 1, nsp, nm, nl, nth, nkx, nky, 2)
    geo = torch.randn(1, 12)
    with torch.no_grad():
        z, grid, crop = model.encode(x, geo=geo)
        u = model.bottleneck.compress(z)
        out, _ = model.decode(model.bottleneck.expand(u, geo), grid, crop)
    assert u.shape == (1, 16)  # bottleneck_dim is the latent size (512 in the paper)
    assert out.shape == (1, nsp, nm, nl, nth, nkx, nky, 2)
    assert torch.isfinite(out).all()


def test_stochastic_stepper_rollout():
    from stellargx.latent_models import StochStep

    torch.manual_seed(0)
    dim, B, M, H = 34, 3, 2, 5
    step = StochStep(dim=dim, n_eps=16, n_geo=12, width=32, hidden=64, depth=2)
    s_prev, s, geo = torch.randn(B, dim), torch.randn(B, dim), torch.randn(B, 12)
    traj = step.rollout(s_prev, s, H, M, geo=geo)
    assert traj.shape == (B, M, H, dim)
    # zero-initialized output layer: the untrained stepper returns s_{t+1} = s_t
    assert torch.allclose(traj[:, :, 0], s.repeat_interleave(M, 0).view(B, M, dim), atol=1e-6)


def test_fair_scores():
    from stellargx.stat_losses import fcrps, fes

    y = torch.zeros(4)
    x = torch.zeros(4, 8)
    assert torch.allclose(fcrps(x, y), torch.zeros(4))
    assert fes(torch.zeros(4, 8, 3), torch.zeros(4, 3)).shape == (4,)
