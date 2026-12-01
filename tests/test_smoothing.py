import sys

import torch
import trimesh

sys.path.insert(0, "/home/tpesch/Repos/vdsds")

from vdsds.deformations import get_deformation
from vdsds.representations.mesh import Mesh
from vdsds.rendering.camera import Camera
from vdsds.scripts.train_sds import (
    TrainModelSDS,
    _camera_at_direction,
    _fibonacci_directions,
)
from vdsds.utils.config import Config


def _sphere_mesh(subdivisions: int = 2) -> object:
    """Unit icosphere with mild high-frequency noise on the vertices."""
    sphere = trimesh.creation.icosphere(subdivisions=subdivisions)
    mesh = Mesh(
        torch.tensor(sphere.vertices, dtype=torch.float32),
        torch.tensor(sphere.faces, dtype=torch.long),
    )
    torch.manual_seed(0)
    noise = 0.05 * torch.randn_like(mesh.V)
    mesh.V = (mesh.V + noise).contiguous()
    return mesh


def test_taubin_smooth_in_place_and_copy():
    mesh = _sphere_mesh()
    V_before = mesh.V.clone()
    smoothed = mesh.taubin_smooth(steps=3, in_place=True)
    assert smoothed is mesh
    assert not torch.equal(mesh.V, V_before)
    assert mesh.V.shape == V_before.shape

    mesh2 = _sphere_mesh()
    V_before2 = mesh2.V.clone()
    smoothed2 = mesh2.taubin_smooth(steps=3, in_place=False)
    assert smoothed2 is not mesh2
    assert torch.equal(mesh2.V, V_before2)  # original untouched
    assert not torch.equal(smoothed2.V, V_before2)


def _laplacian_energy(mesh) -> float:
    L = mesh.L_cotan.coalesce()
    Y = torch.sparse.mm(L, mesh.V)
    return (Y**2).mean().item()


def test_taubin_smooth_reduces_laplacian_energy():
    mesh = _sphere_mesh()
    energy_before = _laplacian_energy(mesh)
    smoothed = mesh.taubin_smooth(steps=5, in_place=False)
    energy_after = _laplacian_energy(smoothed)
    assert energy_after < energy_before


def test_taubin_shrinks_less_than_pure_smoothing():
    """The negative (mu) step keeps the volume close to the original,
    unlike pure positive Laplacian steps which contract."""
    mesh = _sphere_mesh()
    volume_before = mesh.volume.item()
    taubin = mesh.taubin_smooth(steps=5, lam=0.5, k=0.1, in_place=False)
    # Pure smoothing: same number of positive steps, no mu correction.
    pure = mesh.copy()
    with torch.no_grad():
        L = mesh.L_cotan.coalesce()
        idx = L.indices()
        vals = L.values()
        diag = vals[idx[0] == idx[1]]
        dinv = (1.0 / (-diag).clamp_min(1e-8))[:, None]
        V = pure.V
        for _ in range(5):
            V = V + 0.5 * dinv * torch.sparse.mm(L, V)
        pure.V = V.contiguous()
    taubin_shrink = abs(taubin.volume.item() - volume_before) / volume_before
    pure_shrink = abs(pure.volume.item() - volume_before) / volume_before
    assert taubin_shrink < pure_shrink


def test_taubin_rejects_invalid_parameters():
    mesh = _sphere_mesh()
    for kwargs in (
        {"lam": 0.0},
        {"lam": 2.5},
        {"lam": 0.5, "k": 0.0},
        {"lam": 0.5, "k": 5.0},  # k >= 1/lam makes mu non-negative
    ):
        try:
            mesh.taubin_smooth(in_place=False, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"taubin_smooth accepted {kwargs}")


def test_camera_at_direction_places_camera_correctly():
    device = torch.device("cpu")
    for u in _fibonacci_directions(8, device):
        cam = _camera_at_direction(u, radius=2.0, device=device)
        loc = cam.location
        assert torch.allclose(loc / loc.norm(), u, atol=1e-5)
        assert torch.allclose(loc.norm(), torch.tensor(2.0), atol=1e-4)


def test_smooth_projection_fits_deformation_to_smoothed_targets(tmp_path):
    """End to end on a small mesh: the projection's fit loops must pull the
    deformed meshes toward their Taubin-smoothed targets (residual drops)."""
    import numpy as np

    sphere = trimesh.creation.icosphere(subdivisions=2)
    path = tmp_path / "sphere.glb"
    path.write_bytes(trimesh.exchange.export.export_glb(sphere))

    script = TrainModelSDS(
        torch.device("cpu"),
        Config(
            {
                "window": {"view": False},
                "path": {"model": str(path)},
                "model": {"name": "mesh"},
                "deformation": {
                    "name": "vd_full",
                    "num_funcs": 6,
                    "equi_optim_steps": 0,
                },
                "loss": {
                    "smooth_meshes": 8,
                    "smooth_taubin_steps": 3,
                    "smooth_fit_loops": 15,
                    "smooth_fit_lr": 0.01,
                    "smooth_reset_optim": True,
                },
            }
        ),
    )
    script.model.train(
        model=False, centroids=False, sigmas=False, weights=True
    )
    # Perturb the deformation so the deformed meshes carry real (lumpy)
    # geometry for the smoothing to act on.
    torch.manual_seed(0)
    with torch.no_grad():
        script.model.J_deform.weights.add_(
            0.5 * torch.randn_like(script.model.J_deform.weights)
        )
    optimizer = torch.optim.Adam(script.model.get_parameters(), lr=0.0025)

    logs = script.smooth_projection(optimizer)

    assert logs["smooth_residual"] > 1e-4  # smoothing changed the meshes
    assert logs["smooth_fit"] < logs["smooth_residual"]  # the fit moved
    # Adam moments for the weights were cleared.
    weights = script.model.J_deform.weights
    assert weights not in optimizer.state or all(
        v is None for v in optimizer.state.get(weights, {}).values()
    )


def test_smooth_hook_gating(tmp_path):
    """The hook is a no-op outside the cadence and without a VD deformation."""
    import numpy as np

    sphere = trimesh.creation.icosphere(subdivisions=2)
    path = tmp_path / "sphere.glb"
    path.write_bytes(trimesh.exchange.export.export_glb(sphere))

    script = TrainModelSDS(
        torch.device("cpu"),
        Config(
            {
                "window": {"view": False},
                "path": {"model": str(path)},
                "model": {"name": "mesh"},
                "deformation": {"name": "vd_full", "num_funcs": 4,
                                "equi_optim_steps": 0},
                "loss": {"smooth_every": 0},
            }
        ),
    )
    optimizer = torch.optim.Adam(script.model.get_parameters(), lr=0.0025)
    assert script._smooth_hook(optimizer, epoch=0) == {}
    script.config.loss.smooth_every = 10
    assert script._smooth_hook(optimizer, epoch=3) == {}
    assert script._smooth_hook(optimizer, epoch=9) != {}
