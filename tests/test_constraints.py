import os

# The View test creates widgets (and a QApplication); force the offscreen
# platform before any Qt import so the tests run headless.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from vdsds.representations.constraints import ConstraintManager
from vdsds.rendering.camera import Camera, CameraCoordinates
from vdsds.rendering.view_state import (
    Overlay,
    ViewState,
    camera_from_dict,
    camera_to_dict,
)
from vdsds.utils.config import Config
from vdsds.utils.quaternion import Quaternion


# ---------------------------------------------------------------- fixtures


def _make_png(path, size=100):
    """Solid red, fully opaque image with RGBA."""
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[..., 0] = 255
    arr[..., 3] = 255
    Image.fromarray(arr, mode="RGBA").save(path)


@pytest.fixture
def png_path(tmp_path):
    path = tmp_path / "overlay.png"
    _make_png(path)
    return path


@pytest.fixture
def camera():
    Q = Quaternion(torch.tensor([0.7, 0.1, 0.2, 0.3]))
    co = CameraCoordinates(origin=torch.tensor([0.5, -0.25, 1.0]), Q=Q, radius=1.75)
    return Camera(H=512, W=512, F=60, Zn=0.1, Zf=100.0, co=co)


@pytest.fixture
def overlay(png_path):
    return Overlay(str(png_path), scale=1.2, x=7, y=-5, rot=30.0, alpha=0.8)


@pytest.fixture
def view_state(camera, overlay):
    return ViewState(camera=camera.copy(), overlay=overlay)


# ------------------------------------------------------------- camera dict


def test_camera_dict_roundtrip(camera):
    restored = camera_from_dict(camera_to_dict(camera))
    assert restored.H == camera.H
    assert restored.W == camera.W
    assert restored.F == camera.F
    assert restored.Zn == camera.Zn
    assert restored.Zf == camera.Zf
    assert torch.allclose(restored.co.Q.q, camera.co.Q.q, atol=1e-6)
    assert torch.equal(restored.co.origin, camera.co.origin)
    assert restored.co.radius == camera.co.radius


def test_camera_dict_json_types(camera):
    data = camera_to_dict(camera)
    text = json.dumps(data)  # must be JSON-serializable
    assert isinstance(json.loads(text)["co"]["Q"], list)


# ------------------------------------------------------------ viewstate


def test_viewstate_roundtrip(view_state):
    restored = ViewState.from_dict(view_state.to_dict())
    assert torch.allclose(restored.camera.co.Q.q, view_state.camera.co.Q.q, atol=1e-6)
    assert torch.equal(restored.camera.co.origin, view_state.camera.co.origin)
    ov, res_ov = view_state.overlay, restored.overlay
    assert res_ov is not None
    assert (res_ov.scale, res_ov.x, res_ov.y, res_ov.rot, res_ov.alpha) == (
        ov.scale,
        ov.x,
        ov.y,
        ov.rot,
        ov.alpha,
    )


def test_viewstate_without_overlay_roundtrip(camera):
    state = ViewState(camera=camera)
    data = state.to_dict()
    assert data["overlay"] is None
    restored = ViewState.from_dict(data)
    assert restored.overlay is None


# --------------------------------------------------------------- overlay


def test_overlay_roundtrip(png_path, overlay):
    data = overlay.to_dict()
    restored = Overlay.from_dict(data)
    assert restored.img.image().shape == overlay.img.image().shape
    assert torch.equal(restored.img.image(), overlay.img.image())


def test_overlay_roundtrip_keeps_path(png_path, camera, overlay):
    """A reloaded overlay keeps its source path, so it stays serializable.

    Regression: from_dict used to rebuild the overlay from a bare Splimage,
    which carries no source path; every later to_dict (e.g. a manager
    autosave) then raised the 'cannot be serialized' error.
    """
    restored = Overlay.from_dict(overlay.to_dict())
    assert restored.path == overlay.path
    # The path must survive a save/reload round trip through a manager.
    out = Path(png_path).with_name("constraints.json")
    manager = ConstraintManager(out)
    cid = manager.add(ViewState(camera=camera.copy(), overlay=restored), "p")
    reloaded = ConstraintManager(out)
    assert reloaded.get(cid).view.overlay.path == overlay.path
    reloaded.set_prompt(cid, "p2")  # triggers autosave; must not raise



def test_overlay_manipulators(png_path):
    ov = Overlay(str(png_path))
    assert (ov.x, ov.y, ov.rot, ov.scale) == (0, 0, 0.0, 1.0)
    ov.translate(12, -3)
    assert (ov.x, ov.y) == (12, -3)
    ov.rotate(15.0)
    assert ov.rot == 15.0
    ov.scale_by(math.exp(-120 * 1e-4))
    assert ov.scale == pytest.approx(math.exp(-120 * 1e-4))


def test_overlay_image_identity_fills(png_path):
    ov = Overlay(str(png_path))  # 100x100, defaults
    canvas = ov.image(64, 64)
    assert canvas.shape == (1, 4, 64, 64)
    # The image is padded to its diagonal square before placement, so the
    # corners of the canvas are (transparent) padding; the center is the
    # opaque red image.
    assert canvas[0, 3, 0, 0].item() == pytest.approx(0.0)
    center = canvas[0, :, 32, 32]
    assert center[3].item() == pytest.approx(1.0, abs=1e-5)
    assert torch.allclose(center[:3], torch.tensor([1.0, 0.0, 0.0]), atol=1e-5)


def test_overlay_image_translate_clips(png_path):
    ov = Overlay(str(png_path), x=999, y=999)
    canvas = ov.image(64, 64)
    assert torch.equal(canvas, torch.zeros_like(canvas))


def test_overlay_composite(png_path):
    ov = Overlay(str(png_path), alpha=0.35)
    bg = torch.full((1, 4, 64, 64), 0.5)
    render = bg.clone()
    out = ov.overlay(render)
    assert out.shape == (1, 4, 64, 64)
    # Center: opaque overlay blended with alpha 0.35:
    # 0.35 * (1, 0, 0) + 0.65 * (0.5, 0.5, 0.5).
    center = out[0, :, 32, 32]
    assert torch.allclose(center[:3], torch.tensor([0.675, 0.325, 0.325]), atol=1e-4)
    # Corner: transparent overlay padding keeps the background.
    corner = out[0, :, 0, 0]
    assert torch.allclose(corner[:3], bg[0, :3, 0, 0])


def test_overlay_copy_is_independent(png_path, overlay):
    clone = overlay.copy()
    clone.translate(5, 5)
    assert overlay.x == 7
    assert clone.x == 12
    # The Splimage is a deep copy: mutating the clone's tensor must not
    # touch the original.
    clone.img.image()[0, 0, 0, 0] = 0.5
    assert overlay.img.image()[0, 0, 0, 0].item() == 1.0


def test_overlay_from_tensor_cannot_serialize():
    with pytest.raises(ValueError):
        Overlay(torch.zeros(1, 4, 8, 8)).to_dict()


# ---------------------------------------------------------------- manager


def test_manager_roundtrip(tmp_path, camera, overlay):
    path = tmp_path / "constraints.json"
    manager = ConstraintManager(path)
    cid1 = manager.add(
        ViewState(camera=camera.copy(), overlay=overlay), prompt="a big jersey cow"
    )
    cid2 = manager.add(ViewState(camera=Camera()), prompt="")
    assert len(manager) == 2

    fresh = ConstraintManager(path)
    assert set(fresh.items()) == {cid1, cid2}
    c = fresh.get(cid1)
    assert c is not None
    assert c.prompt == "a big jersey cow"
    assert torch.allclose(c.view.camera.co.Q.q, camera.co.Q.q, atol=1e-6)
    assert torch.equal(c.view.camera.co.origin, camera.co.origin)
    ov = c.view.overlay
    assert (ov.scale, ov.x, ov.y, ov.rot, ov.alpha) == (1.2, 7, -5, 30.0, 0.8)
    # The unnamed constraint has no overlay.
    assert fresh.get(cid2).view.overlay is None


def test_manager_missing_file_is_empty(tmp_path):
    manager = ConstraintManager(tmp_path / "missing.json")
    assert len(manager) == 0
    # Saving via add creates the file.
    manager.add(ViewState(camera=Camera()))
    assert (tmp_path / "missing.json").exists()


def test_manager_corrupt_file_is_empty(tmp_path):
    path = tmp_path / "constraints.json"
    path.write_text("{not json")
    manager = ConstraintManager(path)
    assert len(manager) == 0


def test_manager_remove_and_update(tmp_path, view_state):
    path = tmp_path / "constraints.json"
    manager = ConstraintManager(path)
    cid1 = manager.add(view_state.copy(), prompt="first")
    cid2 = manager.add(ViewState(camera=Camera()), prompt="second")

    manager.remove(cid1)
    assert cid1 not in manager
    assert cid2 in manager
    fresh = ConstraintManager(path)
    assert set(fresh.items()) == {cid2}

    camera = fresh.get(cid2).view.camera
    camera.co.origin += 0.25
    fresh.set_view(cid2, ViewState(camera=camera))
    fresh.set_prompt(cid2, "rewritten")
    again = ConstraintManager(path)
    assert again.get(cid2).prompt == "rewritten"
    assert torch.allclose(
        again.get(cid2).view.camera.co.origin, camera.co.origin, atol=1e-6
    )


def test_manager_no_path_is_in_memory(view_state):
    manager = ConstraintManager()
    cid = manager.add(view_state.copy(), prompt="transient")
    assert cid in manager
    assert manager.path is None


def test_manager_save_exports_without_switching_path(tmp_path, view_state):
    path = tmp_path / "constraints.json"
    manager = ConstraintManager(path)
    cid1 = manager.add(view_state.copy(), prompt="first")
    cid2 = manager.add(ViewState(camera=Camera()), prompt="second")
    export = tmp_path / "export.json"

    manager.save(export)
    assert json.loads(export.read_text()).keys() == {cid1, cid2}

    # Autosave target stays the original file: further mutations land
    # there but not in the export.
    cid3 = manager.add(ViewState(camera=Camera()), prompt="third")
    assert json.loads(path.read_text()).keys() == {cid1, cid2, cid3}
    assert json.loads(export.read_text()).keys() == {cid1, cid2}


# --------------------------------------------------- CLI / script defaults


def test_cli_constraints_flag_maps_to_path():
    from vdsds.__main__ import parse_args

    args, config = parse_args(["--task", "view_model", "--constraints", "c.json"])
    assert config["path"]["constraints"] == "c.json"


def test_cli_without_constraints_flag_injects_nothing():
    from vdsds.__main__ import parse_args

    args, config = parse_args(["--task", "view_model"])
    # Nothing is injected; the script default decides (None => in-memory).
    assert "path" not in config


def test_default_constraints_path_is_none():
    from vdsds.scripts.base import ViewableScript

    assert ViewableScript._default_config_overrides["path"]["constraints"] is None


# ------------------------------------------------- train script loading


def test_train_script_loads_constraints_from_json_only(tmp_path):
    """Constraints are loaded from the JSON file and nothing else: a
    populated view manager must not leak into the loader."""
    from types import SimpleNamespace

    from vdsds.scripts.train_sds import TrainModelSDS

    path = tmp_path / "constraints.json"
    cid = ConstraintManager(path).add(ViewState(camera=Camera()), prompt="train file")
    script = TrainModelSDS.__new__(TrainModelSDS)
    script.view = SimpleNamespace(
        constraints=ConstraintManager(tmp_path / "other.json")  # non-empty, unused
    )
    script.view.constraints.add(ViewState(camera=Camera()), prompt="session")
    script.config = Config({"path": {"constraints": str(path)}})
    constraints = script.get_constraints()
    assert set(constraints) == {cid}
    assert constraints[cid].prompt == "train file"


def test_train_script_without_constraints_is_empty():
    from vdsds.scripts.train_sds import TrainModelSDS
    from vdsds.utils.config import Config
    script = TrainModelSDS.__new__(TrainModelSDS)
    script.config = Config({})
    assert script.get_constraints() == {}


# ------------------------------------ constraint-driven prompts (train script)


class _FakeDF:
    def encode_text_2(self, prompts, negative_prompt=None, batch_size=1):
        # (rows, T, D) like the real encoder output.
        return torch.zeros(len(prompts) * batch_size, 1, 1)


def _train_script(constraints, centroid=None, device="cuda:0"):
    """Bare TrainModelSDS instance (skips the model-loading __init__)."""
    from types import SimpleNamespace

    from vdsds.scripts.train_sds import TrainModelSDS

    device = torch.device(device)
    script = TrainModelSDS.__new__(TrainModelSDS)
    script.constraints = constraints
    script.model = SimpleNamespace(
        device=device,  # TrainModelSDS.device delegates here
        model=SimpleNamespace(
            centroid=(
                torch.zeros(3, device=device) if centroid is None else centroid
            )
        ),
    )
    return script


def _build_constraints(pairs):
    """pairs: list of (prompt, offset) -> constraints with identity-Q
    cameras of radius 1, translated to the given offset."""
    from vdsds.representations.constraints import Constraint
    from vdsds.rendering.camera import Camera, CameraCoordinates
    from vdsds.utils.quaternion import Quaternion

    constraints = {}
    for i, (prompt, offset) in enumerate(pairs):
        camera = Camera(
            co=CameraCoordinates(
                origin=torch.zeros(3),
                Q=Quaternion(torch.tensor([1.0, 0, 0, 0])),
                radius=1.0,
            )
        )
        camera.translate(offset)  # location = offset + FORWARD * radius
        constraints[f"cid_{i}"] = Constraint(
            view=ViewState(camera=camera), prompt=prompt
        )
    return constraints


def test_anchors_and_prompts_from_constraints():
    """Module-level derivation: prompts follow prompt texts (prompt-less
    constraints are excluded); anchors follow the views -- every
    constraint carries a view, so anchors exist for all of them."""
    from vdsds.representations.constraints import (
        anchors_from_constraints,
        prompts_from_constraints,
        Constraint,
    )

    constraints = _build_constraints([("a cow", torch.zeros(3))])
    constraints["cid_v"] = Constraint(view=ViewState(camera=Camera()), prompt="")
    constraints["cid_p"] = Constraint(
        view=ViewState(camera=Camera()), prompt="text cow"
    )

    prompt_map = prompts_from_constraints(constraints)
    assert prompt_map == {"cid_0": "a cow", "cid_p": "text cow"}

    anchor_map = anchors_from_constraints(constraints)
    # Identity-Q camera at radius 1: location = (0, 0, -1).
    assert set(anchor_map) == set(constraints)
    assert torch.allclose(
        anchor_map["cid_0"], torch.tensor([0.0, 0.0, 1.0]), atol=1e-6
    )
    # Explicit centroid shifts the direction accordingly.
    shifted = anchors_from_constraints(
        constraints, centroid=torch.tensor([0.0, 1.0, 0.0])
    )
    assert torch.allclose(
        shifted["cid_0"],
        torch.tensor([0.0, 1.0, 1.0]) / math.sqrt(2),
        atol=1e-6,
    )


def test_constraint_prompts_and_anchor_directions():
    """Prompts and anchors are aligned one-to-one over the
    prompt-bearing constraints (all of which carry views)."""
    offsets = [torch.tensor([0.0, 0.0, 0.0]), torch.tensor([1.0, 2.0, 0.0])]
    constraints = _build_constraints([("left cow", offsets[0]), ("", offsets[1])])
    script = _train_script(constraints, device="cpu")

    prompts, anchors = script.get_constraint_prompts()
    # The prompt-less constraint is not taken into account.
    assert prompts == ["left cow"]
    # Anchor = normalized (centroid - camera.location); aligned.
    camera = constraints["cid_0"].view.camera.copy().to(script.device)
    expected = (script.model.model.centroid - camera.location)
    expected = (expected / expected.norm()).tolist()
    assert torch.allclose(
        torch.tensor(anchors[0]), torch.tensor(expected), atol=1e-6
    )
    assert len(anchors) == len(prompts) == 1


def test_get_text_embeds_uses_constraint_prompts():
    from vdsds.scripts.train_sds import TrainModelSDS

    offsets = [torch.tensor([0.0, 0.0, 0.0]), torch.tensor([0.0, 0.0, 0.0])]
    constraints = _build_constraints([("a moose", offsets[0]), ("cow", offsets[1])])
    script = _train_script(constraints, device="cpu")
    # Full script config: class defaults (prompt.view_dependent etc.) plus
    # the test overrides, mirroring how a real run's config is assembled.
    config = Config()
    config.update(TrainModelSDS._default_config_overrides)
    config.update(
        {
            "prompt": {
                "text": ["config prompt"],
                "anchors": [[1.0, 0.0, 0.0]],
            },
            "camera": {"views": 1, "aug_views": 0},
            "diffusion": {"loss": "sds"},
        }
    )
    script.config = config
    prompts, embeds, basis = script.get_text_embeds(_FakeDF())
    assert basis is None  # 'sds' loss: no BSD basis
    assert prompts[0].startswith("a moose")
    assert prompts[1] == "cow"  # last prompt kept raw (MeshUp convention)
    assert all("config prompt" not in p for p in prompts)
    assert embeds.shape[0] == len(prompts)


def test_get_text_embeds_bsd_pairs_prompts_with_anchors():
    from vdsds.scripts.train_sds import TrainModelSDS

    constraints = _build_constraints([("a moose", torch.zeros(3))])
    script = _train_script(constraints, device="cpu")
    # Full script config: class defaults (prompt.view_dependent etc.) plus
    # the test overrides, mirroring how a real run's config is assembled.
    config = Config()
    config.update(TrainModelSDS._default_config_overrides)
    config.update(
        {
            "prompt": {
                "text": ["config prompt"],
                "anchors": [[1.0, 0.0, 0.0]],
            },
            "camera": {"views": 1, "aug_views": 0},
            "diffusion": {"loss": "bsd"},
        }
    )
    script.config = config
    prompts, embeds, basis = script.get_text_embeds(_FakeDF())
    # BSD concept prompt from the constraint (prompt+view are aligned);
    # the trailing "" branch is appended as in the config path.
    assert prompts == ["a moose", ""]
    assert basis is not None
    # Anchor direction: centroid - location = (0, 0, 1) for the
    # identity-Q camera at radius 1.
    assert torch.allclose(
        basis.centroids.flatten(), torch.tensor([0.0, 0.0, 1.0]), atol=1e-6
    )
    assert embeds.shape[0] == len(prompts)


def test_get_text_embeds_constraint_prompts_view_dependent():
    """Constraint prompts feed the view-dependent path (prompts, anchors)."""
    from vdsds.scripts.train_sds import TrainModelSDS
    from vdsds.utils.view_prompts import ViewPromptSet

    constraints = _build_constraints([("a moose", torch.zeros(3))])
    script = _train_script(constraints, device="cpu")
    config = Config()
    config.update(TrainModelSDS._default_config_overrides)
    config.update(
        {
            "prompt": {
                "text": ["config prompt"],
                "anchors": [[1.0, 0.0, 0.0]],
                "view_dependent": True,
                "views": ["front", "side"],
            },
            "camera": {"views": 1, "aug_views": 0},
            "diffusion": {"loss": "bsd"},
        }
    )
    script.config = config
    prompts, viewset, basis = script.get_text_embeds(_FakeDF())
    assert isinstance(viewset, ViewPromptSet)
    # Concept text comes from the constraint; the config prompt is unused.
    assert "config prompt" not in " ".join(viewset.texts)
    assert all(t.startswith("a moose") for t in viewset.texts)
    assert viewset.embeds.shape[0] == 1 and viewset.embeds.shape[1] == 2
    # The concept basis anchors on the constraint's view direction, so the
    # per-view composite weights match the actual capture geometry.
    camera = constraints["cid_0"].view.camera.copy().to(script.device)
    expected = script.model.model.centroid - camera.location
    expected = expected / expected.norm()
    assert torch.allclose(
        basis.centroids.flatten(), expected.to(torch.float32), atol=1e-6
    )


# ---------------------------------------------------- constraint kinds


def test_constraint_type_validation():
    from vdsds.representations.constraints import Constraint
    from vdsds.rendering.camera import Camera

    view = ViewState(camera=Camera())
    constraint = Constraint(view=view, prompt="", type="image")
    assert constraint.type == "image"
    with pytest.raises(ValueError, match="invalid"):
        Constraint(view=view, prompt="", type="bogus")
    constraint.set_type("form")
    assert constraint.type == "form"
    constraint.set_type(None)
    assert constraint.type is None
    with pytest.raises(ValueError, match="invalid"):
        constraint.set_type("bogus")


def test_constraint_type_roundtrip(tmp_path, camera, overlay):
    from vdsds.representations.constraints import ConstraintManager

    path = tmp_path / "constraints.json"
    manager = ConstraintManager(path)
    cid = manager.add(ViewState(camera=camera), prompt="p", type="image")
    assert ConstraintManager(path).get(cid).type == "image"
    manager.set_type(cid, "form")
    assert ConstraintManager(path).get(cid).type == "form"
    manager.set_type(cid, None)
    assert ConstraintManager(path).get(cid).type is None


def test_constraint_type_legacy_files_load_as_none(tmp_path):
    from vdsds.rendering.camera import Camera
    from vdsds.rendering.view_state import camera_to_dict
    from vdsds.representations.constraints import ConstraintManager

    # Pre-type-era file: entries carry no 'type' key.
    path = tmp_path / "legacy.json"
    import json

    path.write_text(
        json.dumps(
            {
                "cid0": {
                    "prompt": "x",
                    "view": {"camera": camera_to_dict(Camera())},
                }
            }
        )
    )
    loaded = ConstraintManager(path).items()
    assert loaded["cid0"].type is None
    assert loaded["cid0"].prompt == "x"


def test_select_constraints_filters_by_type():
    from vdsds.representations.constraints import (
        Constraint,
        select_constraints,
        CONSTRAINT_TYPES,
        DEPTH_TYPES,
        HOLD_TYPES,
        IMAGE_TYPES,
        SILHOUETTE_TYPES,
    )
    from vdsds.rendering.camera import Camera

    def _c(ctype):
        return Constraint(view=ViewState(camera=Camera()), prompt="", type=ctype)

    constraints = {
        "legacy": _c(None),
        "depth": _c("depth"),
        "silhouette": _c("silhouette"),
        "form": _c("form"),
        "image": _c("image"),
        "hold": _c("hold"),
    }
    assert set(select_constraints(constraints, DEPTH_TYPES)) == {
        "legacy", "depth", "form"
    }
    assert set(select_constraints(constraints, SILHOUETTE_TYPES)) == {
        "legacy", "silhouette", "form"
    }
    assert set(select_constraints(constraints, IMAGE_TYPES)) == {"image"}
    assert set(select_constraints(constraints, HOLD_TYPES)) == {"hold"}
    # All kinds are reachable through the union of the type tuples.
    covered = (
        set(DEPTH_TYPES) | set(SILHOUETTE_TYPES) | set(IMAGE_TYPES) | set(HOLD_TYPES)
    )
    assert covered == {None, *CONSTRAINT_TYPES}


def test_prepare_constraint_depths_filter_by_type(monkeypatch):
    from vdsds.utils import depth as depth_module
    from vdsds.rendering.camera import Camera
    from vdsds.representations.constraints import Constraint

    def _c(ctype):
        return Constraint(view=ViewState(camera=Camera()), prompt="", type=ctype)

    constraints = {
        "cid_depth": _c("depth"),
        "cid_sil": _c("silhouette"),
        "cid_form": _c("form"),
        "cid_image": _c("image"),
        "cid_legacy": _c(None),
    }
    script = _train_script(constraints, device="cpu")
    seen = {}

    def fake_from_constraints(cons, **kw):
        seen["ids"] = list(cons.keys())
        return {}

    monkeypatch.setattr(
        depth_module.DepthAnything,
        "depth_from_constraints",
        classmethod(lambda cls, cons, **kw: fake_from_constraints(cons)),
    )
    script.prepare_constraint_depths()
    assert seen["ids"] == ["cid_depth", "cid_form", "cid_legacy"]


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Renderer requires a CUDA device"
)
def test_silhouette_loss_filter_by_type(monkeypatch, tmp_path):
    import numpy as np

    import vdsds.utils.silhouette as silhouette_module
    from vdsds.rendering.camera import Camera
    from vdsds.rendering.view_state import Overlay
    from vdsds.representations.constraints import Constraint

    png = tmp_path / "silhouette.png"
    arr = np.zeros((32, 32, 4), np.uint8)
    arr[..., :3] = 255
    arr[..., 3] = 255
    Image.fromarray(arr, mode="RGBA").save(png)

    def _c(ctype):
        return Constraint(
            view=ViewState(camera=Camera(H=32, W=32), overlay=Overlay(str(png))),
            prompt="",
            type=ctype,
        )

    constraints = {
        "cid_depth": _c("depth"),      # not silhouette-eligible
        "cid_sil": _c("silhouette"),
        "cid_form": _c("form"),
        "cid_image": _c("image"),      # not silhouette-eligible
        "cid_legacy": _c(None),
    }
    script = _train_script(constraints, device="cuda:0")
    script.config = Config({})
    script.model.deformed = lambda cam: Camera.random_rot(radius=1.5)

    seen = {}

    def fake_silhouette(tgt_imgs, meshes, cameras, **kwargs):
        seen["n"] = len(cameras)
        return torch.tensor(0.5)

    monkeypatch.setattr(silhouette_module, "silhouette_loss", fake_silhouette)
    script.silhouette_loss()
    assert seen["n"] == 3  # silhouette + form + legacy only


# ------------------------------------------------------------ hold loss


def _hold_mesh(V_src, delta, flip=False):
    """Mesh-like deformed output: V moved by `delta`, simple triangle."""
    from vdsds.representations.mesh import Mesh

    F = torch.tensor([[0, 1, 2]], dtype=torch.int32)
    if flip:
        F = F[:, [2, 1, 0]].contiguous()
    V = (V_src + delta).detach().requires_grad_(True)
    return Mesh(V=V, F=F)


def _hold_camera():
    return Camera(H=64, W=64)


def test_hold_loss_pins_in_frame_vertices():
    """Whole-frame hold: in-bounds front vertices are pinned, the rest
    are free; gradient lands only on held vertices."""
    from vdsds.representations.constraints import Constraint
    from vdsds.rendering.camera import Camera

    camera = _hold_camera()
    V_src = torch.tensor(
        [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [5.0, 5.0, 0.0], [0.0, 0.0, 2.0]]
    )
    # Displacements: distinct per vertex; the far vertex projects out of
    # the frame, the (0, 0, 2) vertex sits behind the camera.
    delta = torch.tensor(
        [
            [0.1, 0.0, 0.0],
            [0.0, 0.2, 0.0],
            [0.0, 0.0, 0.3],
            [0.7, 0.0, 0.0],
            [0.0, 0.9, 0.0],
        ]
    )
    constraints = {
        "cid_h": Constraint(
            view=ViewState(camera=camera), prompt="", type="hold"
        )
    }
    script = _train_script(constraints, device="cpu")
    script.config = Config({"loss": {"hold_visible_only": False}})
    script.model.model.V = V_src
    mesh = _hold_mesh(V_src, delta)
    script.model.deformed = lambda cam: mesh

    loss = script.hold_loss()
    # Held = vertices 0, 1, 2 (in frame, in front of the camera).
    expected = (delta[:3] ** 2).sum(dim=-1).mean()
    assert torch.allclose(loss.detach(), expected, atol=1e-6)
    # Gradient lands only on the held vertices.
    loss.backward()
    grad = mesh.V.grad
    assert torch.isfinite(grad).all()
    assert torch.all(grad[3] == 0) and torch.all(grad[4] == 0)
    assert (grad[:3].norm(dim=-1) > 0).all()


def test_hold_loss_mask_region(tmp_path):
    """With an overlay, only vertices inside the placed alpha mask are
    held (the placement is the same machinery the losses use)."""
    import numpy as np
    from PIL import Image

    from vdsds.rendering.view_state import Overlay
    from vdsds.representations.constraints import Constraint

    # Opaque left half of a camera-sized png.
    png = tmp_path / "hold_mask.png"
    arr = np.zeros((64, 64, 4), np.uint8)
    arr[..., :3] = 255
    arr[:, :32, 3] = 255
    Image.fromarray(arr, mode="RGBA").save(png)

    camera = _hold_camera()
    V_src = torch.tensor(
        [[0.0, 0.0, 0.0], [-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]]
    )
    delta = torch.tensor([[0.1, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.3]])
    constraints = {
        "cid_h": Constraint(
            view=ViewState(camera=camera, overlay=Overlay(str(png))),
            prompt="",
            type="hold",
        )
    }
    script = _train_script(constraints, device="cpu")
    script.config = Config({"loss": {"hold_visible_only": False}})
    script.model.model.V = V_src
    mesh = _hold_mesh(V_src, delta)
    script.model.deformed = lambda cam: mesh

    # Independent expectation: project through the same camera and
    # sample the placed overlay's alpha.
    placed = Overlay(str(png)).image(camera.H, camera.W)
    mask = placed[0, 0] > 0.5
    uv = camera.project_w2i(V_src)
    selected = [
        i
        for i in range(len(V_src))
        if mask[int(uv[i, 1].round()), int(uv[i, 0].round())] and uv[i, 0] >= 0 and uv[i, 0] < camera.W and uv[i, 1] >= 0 and uv[i, 1] < camera.H
    ]
    assert len(selected) > 0 and len(selected) < 3  # the mask splits them
    loss = script.hold_loss()
    expected = (delta[selected] ** 2).sum(dim=-1).mean()
    assert torch.allclose(loss.detach(), expected, atol=1e-6)


def test_hold_loss_visible_only_weighting():
    """'hold_visible_only' weights by front-facing visibility: a mesh
    whose normals face away from the camera yields zero loss."""
    from vdsds.representations.constraints import Constraint
    from vdsds.rendering.camera import Camera

    camera = _hold_camera()
    V_src = torch.tensor([[0.0, 0.0, 0.0], [0.4, 0.0, 0.0], [0.0, 0.4, 0.0]])
    delta = torch.tensor([[0.1, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.3]])

    def _script(flip):
        constraints = {
            "cid_h": Constraint(
                view=ViewState(camera=camera.copy()), prompt="", type="hold"
            )
        }
        script = _train_script(constraints, device="cpu")
        script.config = Config({"loss": {"hold_visible_only": True}})
        script.model.model.V = V_src
        mesh = _hold_mesh(V_src, delta, flip=flip)
        script.model.deformed = lambda cam: mesh
        return script, mesh

    # Orient the triangle so its normals face the camera, then away.
    normals = None
    script, mesh = _script(flip=False)
    normals = mesh.vertex_normals_normalized[0]
    to_cam = camera.location - (V_src[0] + delta[0])
    facing = float((normals * to_cam / to_cam.norm()).sum())
    flipped = facing < 0

    loss_flat, mesh_flat = _script(flip=flipped)
    flat = loss_flat.hold_loss().detach()
    assert flat > 0

    loss_back, mesh_back = _script(flip=not flipped)
    back = loss_back.hold_loss().detach()
    # All normals face away: every visibility weight is 0 -> zero loss.
    assert back.item() == 0.0


def test_hold_loss_requires_hold_constraints():
    script = _train_script({}, device="cpu")
    with pytest.raises(ValueError, match="'hold'-type"):
        script.hold_loss()


def test_hold_direction_weights_anchor_field():
    """Hold directions are anchors of 1, other constraints' directions
    anchors of 0, smoothly interpolated between (partition of unity)."""
    from vdsds.representations.constraints import Constraint
    from vdsds.rendering.camera import Camera, CameraCoordinates

    # Default camera: centroid -> camera direction is (0, 0, -1); the
    # offset (0, 0, 2) flips it to (0, 0, 1).
    camera_front = _hold_camera()
    camera_back = _hold_camera()
    camera_back.translate(torch.tensor([0.0, 0.0, 2.0]))
    constraints = {
        "cid_h": Constraint(
            view=ViewState(camera=camera_front), prompt="", type="hold"
        ),
        "cid_img": Constraint(
            view=ViewState(camera=camera_back), prompt="", type="image"
        ),
    }
    script = _train_script(constraints, device="cpu")
    script.config = Config({})
    dirs = torch.tensor(
        [[0.0, 0.0, -1.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    )
    weights = script.hold_direction_weights(dirs)
    # At the hold anchor: (near) full hold; at the image anchor
    # (opposite): (near) full freedom; on the 90-degree ring between
    # the two: the smooth midpoint.
    assert weights[0] > 0.9
    assert weights[1] < 0.1
    assert 0.3 < weights[2] < 0.7
    assert 0.3 < weights[3] < 0.7


def test_hold_loss_directional_weighting():
    """The spherical hold field modulates the per-vertex penalty: a
    vertex at the hold anchor is pinned, one at another constraint's
    anchor is (nearly) free."""
    from vdsds.representations.constraints import Constraint
    from vdsds.rendering.camera import Camera

    camera_front = _hold_camera()  # centroid -> camera: (0, 0, -1)
    camera_back = _hold_camera()
    camera_back.translate(torch.tensor([0.0, 0.0, 2.0]))  # (0, 0, 1)
    # v_front sits at the hold anchor direction, v_back at the image
    # constraint's direction; both project into the front camera's
    # frame (no overlay: whole frame). A third vertex sits behind the
    # camera (never selected) so the triangle mesh is well-formed.
    V_src = torch.tensor([[0.0, 0.0, -0.5], [0.0, 0.0, 0.5], [0.0, 0.0, 2.0]])
    delta = torch.tensor([[0.0, 0.0, 0.3], [0.0, 0.0, 0.5], [0.0, 0.0, 0.0]])
    constraints = {
        "cid_h": Constraint(
            view=ViewState(camera=camera_front), prompt="", type="hold"
        ),
        "cid_img": Constraint(
            view=ViewState(camera=camera_back), prompt="", type="image"
        ),
    }

    def _script(directional):
        script = _train_script(constraints, device="cpu")
        script.config = Config(
            {"loss": {"hold_directional": directional, "hold_visible_only": False}}
        )
        script.model.model.V = V_src
        mesh = _hold_mesh(V_src, delta)
        script.model.deformed = lambda cam: mesh
        return script

    flat = _script(False).hold_loss().detach()
    # Only the two in-frame vertices are selected; the behind-camera
    # dummy never contributes.
    assert torch.allclose(flat, (delta[:2] ** 2).sum(dim=-1).mean(), atol=1e-6)
    directional = _script(True).hold_loss().detach()
    # The front vertex keeps its full penalty (~1 weight, disp^2 =
    # 0.09); the back vertex is nearly free (~0 weight on disp^2 =
    # 0.25): the weighted mean sits well below the flat 0.17.
    assert directional.item() < flat.item()
    assert 0.07 < directional.item() < 0.12


def test_hold_direction_weights_requires_hold():
    script = _train_script({}, device="cpu")
    script.config = Config({})
    with pytest.raises(ValueError, match="'hold'-type"):
        script.hold_direction_weights(torch.rand(4, 3))


def test_hold_constraints_excluded_from_prompts():
    from vdsds.representations.constraints import Constraint
    from vdsds.rendering.camera import Camera

    constraints = {
        "cid_p": Constraint(
            view=ViewState(camera=Camera()), prompt="a moose", type="image"
        ),
        "cid_h": Constraint(
            view=ViewState(camera=Camera()), prompt="hold label", type="hold"
        ),
    }
    script = _train_script(constraints, device="cpu")
    prompts, anchors = script.get_constraint_prompts()
    assert prompts == ["a moose"]  # the hold label is not a concept
    assert len(anchors) == 1


def test_regularizer_losses_wire_hold():
    script = _train_script({}, device="cpu")
    script.config = Config(
        {
            "loss": {
                "diffusion": 1.0,
                "jacobian": 0.0,
                "composed_jacobian": 0.0,
                "view_dependence": 0.0,
                "laplacian": 0.0,
                "volume": 0.0,
                "volume_eval_points": 8,
                "silhouette": 0.0,
                "constraint_rgb": 0.0,
                "depth": 0.0,
                "constraint_sds": 0.0,
                "hold": 2.0,
            }
        }
    )
    script.hold_loss = lambda: torch.tensor(1.5)
    regs = script._regularizer_losses(cameras=[], accum_steps=2)
    assert regs["hold"] == (torch.tensor(1.5), 2.0)


def test_constraint_sds_requires_df():
    from vdsds.rendering.camera import Camera
    from vdsds.representations.constraints import Constraint

    script = _train_script(
        {"cid_i": Constraint(view=ViewState(camera=Camera()), prompt="", type="image")},
        device="cpu",
    )
    with pytest.raises(ValueError, match="diffusion guidance"):
        script.constraint_sds_loss()


def test_constraint_sds_requires_image_constraints():
    script = _train_script({}, device="cpu")
    script._df = object()
    with pytest.raises(ValueError, match="'image'-type"):
        script.constraint_sds_loss()


def test_prune_constraint_losses_disables_nonqualifying(tmp_path):
    """A constraint set that only qualifies for some losses disables the
    others (e.g. image-only DDS constraints under the silhouette
    default weight): the run must not crash at the first epoch."""
    import numpy as np

    from vdsds.rendering.camera import Camera
    from vdsds.rendering.view_state import Overlay
    from vdsds.representations.constraints import Constraint
    from vdsds.scripts.train_sds import TrainModelSDS

    png = tmp_path / "ref.png"
    arr = np.zeros((32, 32, 4), np.uint8)
    arr[..., :3] = 255
    arr[..., 3] = 255
    Image.fromarray(arr, mode="RGBA").save(png)
    constraints = {
        "cid_i1": Constraint(
            view=ViewState(camera=Camera(), overlay=Overlay(str(png))),
            prompt="front view",
            type="image",
        ),
        "cid_i2": Constraint(
            view=ViewState(camera=Camera(), overlay=Overlay(str(png))),
            prompt="back view",
            type="image",
        ),
    }
    script = _train_script(constraints, device="cpu")
    # Real-run config: class defaults merged in (loss.silhouette = 100);
    # DDS enabled explicitly (it is opt-in).
    config = Config()
    config.update(TrainModelSDS._default_config_overrides)
    config.loss.constraint_sds = 1.0
    script.config = config
    script._prune_constraint_losses()
    assert script.config.loss.silhouette == 0.0
    assert script.config.loss.constraint_sds == 1.0  # image ones qualify

    # Mixed set: a qualifying form constraint keeps silhouette alive.
    constraints["cid_f"] = Constraint(
        view=ViewState(camera=Camera(), overlay=Overlay(str(png))),
        prompt="",
        type="form",
    )
    script2 = _train_script(constraints, device="cpu")
    config2 = Config()
    config2.update(TrainModelSDS._default_config_overrides)
    script2.config = config2
    script2._prune_constraint_losses()
    assert script2.config.loss.silhouette != 0.0


def test_constraint_sds_loss_paired_shapes(tmp_path):
    """End-to-end with stubs: the DDS branches must match exactly after
    the shared content window -- including when the training renderer
    resizes its output (shader.resize) so the render branch lives at a
    smaller resolution than the camera."""
    import numpy as np

    from vdsds.rendering.camera import Camera
    from vdsds.rendering.view_state import Overlay
    from vdsds.representations.constraints import Constraint
    from vdsds.scripts.train_sds import TrainModelSDS

    png = tmp_path / "ref.png"
    arr = np.zeros((64, 64, 4), np.uint8)
    arr[16:48, 16:48, :3] = 255
    arr[16:48, 16:48, 3] = 255
    Image.fromarray(arr, mode="RGBA").save(png)

    constraints = {
        "cid_i": Constraint(
            view=ViewState(camera=Camera(H=64, W=64), overlay=Overlay(str(png))),
            prompt="a cow",
            type="image",
        ),
    }
    script = _train_script(constraints, device="cpu")
    config = Config()
    config.update(TrainModelSDS._default_config_overrides)
    config.loss.constraint_sds = 1.0
    config.loss.constraint_sds_draws = 2
    script.config = config
    script._apply_profile()  # fills shader.bg_color / lighting (run does)
    script._df = object()  # present, stubbed out below

    # Minimal deformed-model stub: any object carrying V works for the
    # mask pass (the renderer/depth renderer are stubbed anyway).
    class _Deformed:
        pass

    script.model.deformed = lambda cam: _Deformed()
    # Flat-prompt DDS concept selection reads the encoded embeddings.
    script.text_embeds = torch.zeros(4, 2, 8)
    script.prompt_basis = None
    script._embed_batch = 1

    # Camera-sized content masks: render covers the center, the
    # reference the center-left, so the union window is well-defined.
    def fake_renderer(data, camera, light):
        render = torch.rand(1, 3, camera.H, camera.W) * 0.0
        render[:, :, 20:44, 20:44] = 0.8
        return {"render": render}

    def fake_depth_renderer():
        def fn(data, camera, light):
            depth = torch.full((1, 1, camera.H, camera.W), -1.0)
            depth[:, :, 24:40, 24:40] = 0.5
            return {"depth": depth}

        return fn

    script.get_dds_renderer = lambda: fake_renderer
    script.get_depth_renderer = fake_depth_renderer

    dds_calls = []

    def fake_dds(rgb, ref_rgb, embed, t_max=0.5, **kwargs):
        dds_calls.append((tuple(rgb.shape), tuple(ref_rgb.shape)))
        return {"loss_sds": torch.tensor(0.5)}

    class _DF:
        DDS = staticmethod(fake_dds)
        min_step = 10
        max_step = 900

    script._df = _DF()
    loss = script.constraint_sds_loss()
    assert loss.item() == pytest.approx(0.5)
    assert len(dds_calls) == config.loss.constraint_sds_draws
    for rgb_shape, ref_shape in dds_calls:
        assert rgb_shape == ref_shape  # the pairing
        # The crop is bounded by the shared content window: smaller than
        # the full frame on every axis that had background.
        assert rgb_shape[-2] < 64 or rgb_shape[-1] < 64


def test_regularizer_losses_wire_constraint_steps():
    script = _train_script({}, device="cpu")
    script.config = Config(
        {
            "loss": {
                "diffusion": 1.0,
                "jacobian": 0.0,
                "composed_jacobian": 0.0,
                "view_dependence": 0.0,
                "laplacian": 0.0,
                "volume": 0.0,
                "volume_eval_points": 8,
                "silhouette": 2.0,
                "constraint_rgb": 0.0,
                "depth": 0.5,
                "constraint_sds": 0.0,
                "hold": 0.0,
            }
        }
    )
    script.silhouette_loss = lambda: torch.tensor(3.0)
    script.depth_loss = lambda: torch.tensor(1.0)
    regs = script._regularizer_losses(cameras=[], accum_steps=2)
    assert set(regs) == {"silhouette", "depth"}
    assert regs["silhouette"][1] == 2.0 and regs["depth"][1] == 0.5
    assert regs["silhouette"][0].item() == 3.0
    assert regs["depth"][0].item() == 1.0


def test_regularizer_losses_skip_zero_constraint_steps():
    script = _train_script({}, device="cpu")
    script.config = Config(
        {
            "loss": {
                "diffusion": 1.0,
                "jacobian": 0.0,
                "composed_jacobian": 0.0,
                "view_dependence": 0.0,
                "laplacian": 0.0,
                "volume": 0.0,
                "volume_eval_points": 8,
                "silhouette": 0.0,
                "constraint_rgb": 0.0,
                "depth": 0.0,
                "constraint_sds": 0.0,
                "hold": 0.0,
            }
        }
    )
    regs = script._regularizer_losses(cameras=[], accum_steps=2)
    assert regs == {}


# ------------------------------------------- view interactions (headless)


@pytest.fixture
def no_frame_loop(monkeypatch):
    """Keep the View's background frame retriever from firing (no model to
    render in the interaction test)."""
    from vdsds.utils.timer import TimedJob

    monkeypatch.setattr(TimedJob, "start", lambda self, action=None, frequency=None: None)


class _FakeHost:
    """Minimal stand-in for a Model: enough for ObjViewer's camera."""

    device = torch.device("cpu")
    dtype = torch.float32


def test_view_interactions(tmp_path, png_path, no_frame_loop):
    from vdsds.view.keymap import K_ALT, K_CTRL
    from vdsds.view.view import View

    constraints_path = tmp_path / "view_constraints.json"
    view = View(_FakeHost(), fps=1, constraints_path=constraints_path)
    view.frame_retriever.stop()  # no unused model to render in this test
    try:
        assert len(view.constraints) == 0
        assert view.window.window.constraint_list.count() == 0
        action_btns = (
            view.window.window.constraint_set_view_btn,
            view.window.window.constraint_jump_btn,
            view.window.window.constraint_prompt_btn,
            view.window.window.constraint_delete_btn,
        )
        # No selection: per-constraint actions are disabled.
        assert all(not btn.isEnabled() for btn in action_btns)

        # ----- overlay state and live manipulation hooks -----
        view.load_overlay(png_path)
        ov = view.view_state.overlay
        assert ov is not None

        view._mouse_drag(12, 7, [K_ALT])
        assert (ov.x, ov.y) == (12, 7)
        # With Alt, the camera untouched (drag counters cleared on action).
        assert view.viewer.rot_x == 0 and view.viewer.rot_y == 0

        view._mouse_drag(3, 5, [K_ALT, K_CTRL])
        assert ov.rot == 3

        view._mouse_scroll(-160, [K_ALT])
        assert ov.scale == pytest.approx(math.exp(-160 * 1e-3))

        # Unmodified keys fall through to the viewer as before.
        view._mouse_drag(5, 2, [])
        assert view.viewer.rot_x == 5 and view.viewer.rot_y == 2
        assert (ov.x, ov.y) == (12, 7)  # untouched without Alt

        # ----- add constraint captures camera + overlay state -----
        origin0 = view.viewer.camera.co.origin.clone()
        cid = view.add_constraint("a moose")
        assert cid in view.constraints
        assert view.window.window.constraint_list.count() == 1
        rec = view.constraints.get(cid)
        assert rec.prompt == "a moose"
        assert torch.equal(rec.view.camera.co.origin, origin0)
        assert rec.view.overlay.x == 12
        assert rec.view.overlay.rot == 3
        # Saved immediately:
        data = json.loads(constraints_path.read_text())
        assert set(data) == {cid}
        assert data[cid]["prompt"] == "a moose"
        assert data[cid]["view"]["overlay"]["x"] == 12

        # ----- set view resets the constraint to the current view -----
        view.viewer.camera.translate(torch.tensor([0.5, 0.0, 0.0]))
        view.set_constraint_view(cid)
        rec2 = view.constraints.get(cid)
        assert torch.allclose(rec2.view.camera.co.origin, view.viewer.camera.co.origin)
        data = json.loads(constraints_path.read_text())
        assert data[cid]["view"]["camera"]["co"]["origin"] == pytest.approx(
            [v for v in (origin0 + torch.tensor([0.5, 0.0, 0.0])).tolist()]
        )

        # ----- set prompt -----
        view.set_constraint_prompt(cid, "updated")
        assert view.constraints.get(cid).prompt == "updated"
        item = view.window.window.constraint_list.item(0)
        assert item.text().startswith("updated")
        # The entry line shows the overlay image name, toolTip the path.
        assert "overlay.png" in item.text()
        assert item.toolTip().endswith("overlay.png")

        # ----- jump to view restores camera + overlay -----
        view.viewer.camera.translate(torch.tensor([-0.25, 0.0, 0.0]))
        view.jump_constraint(cid)
        assert torch.equal(view.viewer.camera.co.origin, rec2.view.camera.co.origin)
        assert view.view_state.camera is view.viewer.camera
        assert view.view_state.overlay.x == 12
        assert view.view_state.overlay.rot == 3

        # ----- save JSON (export; autosaves keep their own file) -----
        export_path = tmp_path / "export_copy.json"
        view.save_constraints(export_path)
        exported = json.loads(export_path.read_text())
        assert set(exported) == {cid}
        assert exported[cid]["prompt"] == "updated"

        # ----- delete -----
        view.delete_constraint(cid)
        assert len(view.constraints) == 0
        assert view.window.window.constraint_list.count() == 0
        data = json.loads(constraints_path.read_text())
        assert data == {}
        assert all(not btn.isEnabled() for btn in action_btns)

        # ----- real Qt wheel path: vertical zooms (Alt), tilt is inert -----
        from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
        from PySide6.QtGui import QKeyEvent, QWheelEvent

        w = view.window.window
        vp = w.viewport
        w.keyPressEvent(QKeyEvent(QEvent.KeyPress, K_ALT, Qt.NoModifier))
        radius0 = view.viewer.camera.co.radius

        def _wheel(dx: int, dy: int) -> QWheelEvent:
            return QWheelEvent(
                QPointF(5.0, 5.0),
                QPointF(5.0, 5.0),
                QPoint(0, 0),
                QPoint(dx, dy),
                Qt.NoButton,
                Qt.AltModifier,
                Qt.ScrollPhase.NoScrollPhase,
                False,
            )

        scale0 = view.view_state.overlay.scale
        vp.wheelEvent(_wheel(0, 120))
        assert view.view_state.overlay.scale != scale0  # vertical wheel zooms
        assert view.viewer.camera.co.radius == radius0  # Alt keeps camera out

        # Horizontal-only (wheel tilt): no zoom, no camera translation.
        scale_before_tilt = view.view_state.overlay.scale
        vp.wheelEvent(_wheel(120, 0))
        assert view.view_state.overlay.scale == scale_before_tilt
        assert view.viewer.camera.co.radius == radius0

        w.keyReleaseEvent(QKeyEvent(QEvent.KeyRelease, K_ALT, Qt.NoModifier))

        # ----- frame emission squeezes the batch before the overlay hook
        # (Regression: with an overlay hook that draws nothing -- flat
        # prompts without a view cache -- the batched (1, H, W, C) frame
        # reached the viewport's format check and raised.)
        h, w = view.window.dimensions
        view.viewer.get_render = lambda hh, ww, overlay=None: torch.rand(1, 3, hh, ww)
        view.overlay = lambda camera: None  # train script's hook, no viewset
        frames = []
        view.frame_ready.connect(frames.append)
        view.update()
        assert len(frames) == 1
        assert frames[0].shape == (h, w, 3)
        assert frames[0].dtype == np.uint8
        # A hook that draws text keeps working (valid HxWxC in and out).
        view.overlay = lambda camera: "overlay text"
        view.update()
        assert frames[1].shape == (h, w, 3)
    finally:
        view.close()


# --------------------------------------- depth-loss method (train script)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Renderer requires a CUDA device"
)
def test_train_script_depth_loss_uses_constraint_images(monkeypatch, tmp_path):
    import numpy as np

    import vdsds.utils.depth as depth_module
    from vdsds.representations.constraints import Constraint
    from vdsds.rendering import Camera, LightSource
    from vdsds.rendering.view_state import Overlay
    from vdsds.representations.mesh import Mesh

    def _png(path, alpha_area=20):
        arr = np.zeros((100, 100, 4), np.uint8)
        arr[alpha_area : 100 - alpha_area, alpha_area : 100 - alpha_area, :3] = 255
        arr[alpha_area : 100 - alpha_area, alpha_area : 100 - alpha_area, 3] = 255
        Image.fromarray(arr, mode="RGBA").save(path)

    png_a = tmp_path / "sketch_a.png"
    _png(png_a)

    mesh = Mesh(
        V=torch.tensor([[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.0, 0.5, 0.0]]),
        F=torch.tensor([[0, 1, 2]], dtype=torch.int32),
    ).to("cuda:0")
    camera = Camera.random_rot(radius=1.5, point_upwards=True).to("cuda:0")
    constraints = {
        # image + view: full depth step participant
        "cid_d": Constraint(
            view=ViewState(camera=camera, overlay=Overlay(str(png_a))), prompt=""
        ),
        # view only (no image): no DA v3 depth, not matched
        "cid_view_only": Constraint(
            view=ViewState(camera=camera.copy()), prompt=""
        ),
    }
    script = _train_script(constraints)
    script.config = Config(
        {"lighting": {"alignment": "camera", "jitter_sigma": 0.0, "strength": 1.0}}
    )
    script.model.deformed = lambda cam: mesh
    script.randomized_light = lambda cam: LightSource().to(script.model.device)

    da_calls = []
    loss_calls = []

    def fake_from_constraints(cons):
        da_calls.append(1)
        return {"cid_d": torch.rand(60, 80)}

    def fake_depth_loss(rendered, measured, mode="affine", **kwargs):
        loss_calls.append((rendered, measured, mode))
        return torch.tensor(0.1234, device=rendered.device)

    monkeypatch.setattr(
        depth_module.DepthAnything,
        "depth_from_constraints",
        classmethod(lambda cls, cons, **kw: fake_from_constraints(cons)),
    )
    monkeypatch.setattr(depth_module, "depth_loss", fake_depth_loss)

    # Precompute before the run (what run() does when loss.depth is on):
    # the DA v3 load/infer/unload cycle happens inside this call.
    script.prepare_constraint_depths()
    assert len(da_calls) == 1

    loss = script.depth_loss()
    assert loss.item() == pytest.approx(0.1234)
    rendered, measured, mode = loss_calls[0]
    assert rendered.shape == (1, 1, camera.H, camera.W)
    assert measured.shape == (1, 1, camera.H, camera.W)
    assert rendered.device.type == "cuda"
    assert torch.isfinite(rendered).all()
    assert mode == "affine"
    # No further DA v3 queries: the maps were precomputed before the run.
    script.depth_loss()
    assert len(da_calls) == 1
    assert len(loss_calls) == 2


def test_train_script_depth_loss_requires_precomputed_depths():
    script = _train_script(
        _build_constraints([("a cow", torch.zeros(3))]), device="cpu"
    )
    with pytest.raises(ValueError, match="not precomputed"):
        script.depth_loss()


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Renderer requires a CUDA device"
)
def test_train_script_silhouette_loss_over_constraint_overlays(monkeypatch, tmp_path):
    import numpy as np

    import vdsds.utils.silhouette as silhouette_module
    from vdsds.representations.constraints import Constraint
    from vdsds.rendering import Camera
    from vdsds.rendering.view_state import Overlay, camera_to_dict
    from vdsds.representations.mesh import Mesh

    # Overlay png: opaque center (alpha 1) with transparent border.
    png = tmp_path / "silhouette.png"
    arr = np.zeros((100, 100, 4), np.uint8)
    arr[20:80, 20:80, :3] = 255
    arr[20:80, 20:80, 3] = 255
    Image.fromarray(arr, mode="RGBA").save(png)

    mesh = Mesh(
        V=torch.tensor([[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.0, 0.5, 0.0]]),
        F=torch.tensor([[0, 1, 2]], dtype=torch.int32),
    ).to("cuda:0")
    camera = Camera.random_rot(radius=1.5, point_upwards=True).to("cuda:0")
    constraints = {
        "cid_s": Constraint(
            view=ViewState(camera=camera, overlay=Overlay(str(png))),
            prompt="",
        ),
        # An overlay-less constraint must be skipped.
        "cid_no_overlay": Constraint(view=ViewState(camera=camera.copy()), prompt=""),
    }
    script = _train_script(constraints)
    script.config = Config({})
    script.model.deformed = lambda cam: mesh

    calls = []

    def fake_silhouette(tgt_imgs, meshes, cameras, **kwargs):
        calls.append((tgt_imgs, meshes, cameras, kwargs))
        return torch.tensor(0.6789, device=tgt_imgs.device)

    monkeypatch.setattr(silhouette_module, "silhouette_loss", fake_silhouette)

    loss = script.silhouette_loss()
    assert loss.item() == pytest.approx(0.6789)
    # Single qualified constraint: batch of one RGBA target image.
    tgt_imgs, meshes_in, cams, extra = calls[0]
    assert extra == {"in_weight": 0.0}  # config default: inverse term off
    assert tgt_imgs.shape == (1, 4, camera.H, camera.W)
    assert tgt_imgs.device.type == "cuda"
    mask = tgt_imgs[0, 3]
    assert (mask > 0).any() and (mask == 0).any()
    # The deformed mesh and constraint camera are forwarded per image,
    # pairing with the target.
    assert meshes_in == [mesh]
    assert camera_to_dict(cams[0]) == camera_to_dict(camera)


def test_train_script_silhouette_inverse_weight_from_config(monkeypatch, tmp_path):
    import numpy as np

    import vdsds.utils.silhouette as silhouette_module
    from vdsds.representations.constraints import Constraint
    from vdsds.rendering import Camera
    from vdsds.rendering.view_state import Overlay

    png = tmp_path / "silhouette.png"
    arr = np.zeros((32, 32, 4), np.uint8)
    arr[..., :3] = 255
    arr[..., 3] = 255
    Image.fromarray(arr, mode="RGBA").save(png)

    camera = Camera(H=32, W=32)
    constraints = {
        "cid_s": Constraint(
            view=ViewState(camera=camera, overlay=Overlay(str(png))), prompt=""
        )
    }
    script = _train_script(constraints, device="cpu")
    script.config = Config({"loss": {"silhouette_inverse": 0.4}})
    script.model.deformed = lambda cam: Camera.random_rot(radius=1.5)

    calls = []

    def fake_silhouette(tgt_imgs, meshes, cameras, **kwargs):
        calls.append(kwargs)
        return torch.tensor(0.5)

    monkeypatch.setattr(silhouette_module, "silhouette_loss", fake_silhouette)
    script.silhouette_loss()
    assert calls[0] == {"in_weight": 0.4}


def test_train_script_silhouette_loss_requires_overlays():
    from vdsds.representations.constraints import Constraint

    script = _train_script(
        {"cid_x": Constraint(view=ViewState(camera=Camera()), prompt="")}
    )
    with pytest.raises(ValueError, match="requires constraints with overlays"):
        script.silhouette_loss()


def test_get_constraints_grayscale_option(tmp_path):
    """'path.constraint_grayscale' converts overlay RGB to luminance in
    memory (alpha preserved); off (default) keeps color."""
    import numpy as np

    from vdsds.representations.constraints import Constraint
    from vdsds.representations.constraints import ConstraintManager
    from vdsds.rendering.camera import Camera
    from vdsds.rendering.view_state import Overlay
    from vdsds.scripts.train_sds import TrainModelSDS

    # Left half pure red, right half pure green, both opaque.
    png = tmp_path / "color.png"
    arr = np.zeros((32, 32, 4), np.uint8)
    arr[:, :16, 0] = 255
    arr[:, 16:, 1] = 255
    arr[..., 3] = 255
    Image.fromarray(arr, mode="RGBA").save(png)

    camera = Camera(H=32, W=32)
    constraint = Constraint(
        view=ViewState(camera=camera, overlay=Overlay(str(png))),
        prompt="",
        type="image",
    )

    def _script(grayscale):
        cpath = tmp_path / "constraints.json"
        manager = ConstraintManager(cpath)
        cid = manager.add(constraint.view, constraint.prompt, type="image")
        script = _train_script({}, device="cpu")
        script.config = Config(
            {
                "path": {
                    "constraints": str(cpath),
                    "constraint_grayscale": grayscale,
                }
            }
        )
        loaded = script.get_constraints()
        return loaded[cid]

    color = _script(False)
    img = color.view.overlay.img.image()[0, :3]
    assert (img[:, :, 0] > 0.9).any() and (img[:, :, 1] > 0.9).any()

    gray = _script(True)
    gimg = gray.view.overlay.img.image()
    rgb, alpha = gimg[0, :3], gimg[0, 3]
    # All three channels equal (luminance), red half darker than green.
    assert torch.allclose(rgb[0], rgb[1]) and torch.allclose(rgb[1], rgb[2])
    lum_left, lum_right = rgb[0, :, :16].mean(), rgb[0, :, 16:].mean()
    assert lum_right > lum_left  # green (0.587) vs red (0.299)
    assert torch.allclose(alpha, torch.ones_like(alpha))
