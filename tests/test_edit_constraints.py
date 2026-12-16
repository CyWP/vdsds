"""CPU-only tests for 'edit' constraints and the edit-target pipeline.

The Qwen edit pipeline, RMBG and nvdiffrast rendering are all mocked here:
no model weights are downloaded and no CUDA device is used.
"""

import json

import pytest
import torch
from PIL import Image

from vdsds.rendering.camera import Camera, CameraCoordinates
from vdsds.rendering.view_state import Overlay, ViewState
from vdsds.representations.constraints import (
    DEPTH_TYPES,
    EDIT_TYPES,
    HOLD_TYPES,
    IMAGE_TYPES,
    PROMPT_TYPES,
    SILHOUETTE_TYPES,
    Constraint,
    ConstraintManager,
    prompts_from_constraints,
    select_constraints,
)
from vdsds.utils.config import Config
from vdsds.utils.imgedit import ImageEditor
from vdsds.utils.quaternion import Quaternion


def _camera(h=64, w=64):
    co = CameraCoordinates(
        origin=torch.zeros(3),
        Q=Quaternion(torch.tensor([1.0, 0.0, 0.0, 0.0])),
        radius=1.0,
    )
    return Camera(H=h, W=w, F=60, Zn=0.01, Zf=50.0, co=co)


def _script(constraints, config=None):
    """Bare TrainModelSDS with a fake model (no CUDA, no model loading)."""
    from types import SimpleNamespace

    from vdsds.scripts.train_sds import TrainModelSDS

    script = TrainModelSDS.__new__(TrainModelSDS)
    script.constraints = constraints
    script.model = SimpleNamespace(
        device=torch.device("cpu"),
        model=SimpleNamespace(centroid=torch.zeros(3)),
        deformed=lambda camera: None,
    )
    script.config = config or Config({})
    return script


# ------------------------------------------------------- model / persistence


def cid_in(cid, d):
    return cid in d


def test_edit_type_is_valid_and_other_losses_ignore_it():
    c = Constraint(view=ViewState(_camera()), type="edit", edit_prompt="make it red")
    assert c.type == "edit"
    assert c.get_edit_prompt() == "make it red"
    assert cid_in("cid", select_constraints({"cid": c}, EDIT_TYPES))
    assert cid_in("cid", select_constraints({"cid": c}, DEPTH_TYPES))
    assert cid_in("cid", select_constraints({"cid": c}, SILHOUETTE_TYPES))
    assert cid_in("cid", select_constraints({"cid": c}, PROMPT_TYPES))
    assert not cid_in("cid", select_constraints({"cid": c}, IMAGE_TYPES))
    assert not cid_in("cid", select_constraints({"cid": c}, HOLD_TYPES))


def test_edit_prompt_roundtrips_and_legacy_files_load(tmp_path):
    path = tmp_path / "constraints.json"
    manager = ConstraintManager(path)
    cid = manager.add(
        ViewState(_camera()), prompt="", type="edit", edit_prompt="add horns"
    )
    data = json.loads(path.read_text())
    assert data[cid]["edit_prompt"] == "add horns"
    restored = ConstraintManager(path).get(cid)
    assert restored.edit_prompt == "add horns"

    # Old files without the key still load (empty instruction).
    data[cid].pop("edit_prompt")
    path.write_text(json.dumps(data))
    assert ConstraintManager(path).get(cid).edit_prompt == ""

    manager.set_edit_prompt(cid, "remove horns")
    assert json.loads(path.read_text())[cid]["edit_prompt"] == "remove horns"


# --------------------------------------------------------------- image editor


def test_quantized_model_without_offload_is_default():
    from vdsds.scripts.train_sds import TrainModelSDS

    cfg = TrainModelSDS._default_config_overrides["edit"]
    assert cfg["cpu_offload"] is False
    assert "SDNQ" in cfg["model"]
    assert ImageEditor._model_id == cfg["model"]
    defaults = ImageEditor._load_model.__defaults__
    assert defaults is not None and False in defaults


def test_image_edit_broadcasts_prompts_and_restores_size(monkeypatch):
    seen = {}

    def fake_inference(cls, imgs, prompts, **kwargs):
        seen["prompts"] = list(prompts)
        # Return a different size: edit() must resample back to the input.
        return [Image.new("RGB", (48, 32), (255, 255, 255)) for _ in imgs]

    monkeypatch.setattr(ImageEditor, "_run_inference", classmethod(fake_inference))
    imgs = torch.zeros(2, 3, 16, 24)
    out = ImageEditor.edit(imgs, "a single instruction")
    assert seen["prompts"] == ["a single instruction"] * 2
    assert out.shape == (2, 4, 16, 24)
    assert out[:, :3].unique().tolist() == [1.0]
    assert torch.all(out[:, 3] == 1)


def test_background_color_contrasts_with_base_image():
    from vdsds.utils.img import ImgUtils

    brown = torch.tensor([0.6, 0.3, 0.2]).view(1, 3, 1, 1).expand(1, 3, 16, 16)
    bg = ImgUtils.background_color(brown)
    assert bg.shape == (3,)
    assert torch.isfinite(bg).all() and bool(((bg >= 0) & (bg <= 1)).all())
    assert ((bg - brown[0, :, 0, 0]) ** 2).sum().sqrt() > 0.7

    white = torch.ones(1, 3, 16, 16)
    assert ImgUtils.background_color(white).min() < 0.5

    # RGBA: only opaque pixels count; a blue transparent border is ignored.
    rgba = torch.zeros(1, 4, 16, 16)
    rgba[:, :3] = torch.tensor([0.6, 0.3, 0.2]).view(1, 3, 1, 1)
    rgba[:, 3, 4:12, 4:12] = 1.0
    assert ((ImgUtils.background_color(rgba) - brown[0, :, 0, 0]) ** 2).sum().sqrt() > 0.7


def test_matte_clean_removes_background_colored_patch():
    from vdsds.utils.rmbg import BackgroundRemover

    rgba = torch.zeros(1, 4, 16, 16)
    rgba[:, :3] = torch.tensor([0.5, 0.2, 0.1]).view(1, 3, 1, 1)
    rgba[:, 3, 3:13, 3:13] = 1.0
    # A background-colored blob inside the subject and a stray blob outside.
    blue = torch.tensor([0.0, 0.0, 1.0]).view(1, 3, 1, 1)
    rgba[:, :3, 6:9, 6:9] = blue
    rgba[:, :3, 0:2, 0:2] = blue
    rgba[:, 3, 0:2, 0:2] = 1.0
    clean = BackgroundRemover.clean(rgba, background=[0.0, 0.0, 1.0])
    assert clean.shape == rgba.shape
    assert clean[0, 3, 7, 7] == 0  # background blob inside removed
    assert clean[0, 3, 0, 0] == 0  # stray component removed
    assert clean[0, 3, 5, 5] > 0  # subject kept


def test_constraint_rgb_loss_uses_foreground_pixels(tmp_path):
    import numpy as np

    import vdsds.scripts.train_sds as train_module

    png = tmp_path / "rgb_target.png"
    arr = np.zeros((16, 16, 4), dtype=np.uint8)
    arr[4:12, 4:12, :3] = 255
    arr[4:12, 4:12, 3] = 255
    Image.fromarray(arr, mode="RGBA").save(png)
    constraint = Constraint(
        view=ViewState(camera=_camera(16, 16), overlay=Overlay(str(png))),
        type="edit",
        edit_prompt="anything",
    )
    script = _script({"cid": constraint}, Config({}))

    class FakeRenderer:
        def __call__(self, data, cam, light):
            return {"render": torch.zeros(1, 3, cam.H, cam.W)}

    script.get_albedo_renderer = FakeRenderer
    loss = script.constraint_rgb_loss()
    assert loss.ndim == 0 and float(loss) > 0


def test_viewstate_light_roundtrip():
    from vdsds.rendering import LightSource

    light = LightSource(
        origin=torch.tensor([1.0, 2.0, 3.0]), strength=torch.tensor(2.0)
    )
    state = ViewState(camera=_camera(), light=light)
    restored = ViewState.from_dict(state.to_dict())
    assert torch.allclose(restored.light.origin, light.origin)
    assert restored.light.strength.item() == pytest.approx(2.0)
    assert ViewState.from_dict({"camera": state.to_dict()["camera"]}).light is None


def test_constraint_rgb_loss_uses_stored_light(tmp_path):
    import numpy as np

    from vdsds.rendering import LightSource

    png = tmp_path / "target.png"
    arr = np.zeros((16, 16, 4), dtype=np.uint8)
    arr[4:12, 4:12, :3] = 255
    arr[4:12, 4:12, 3] = 255
    Image.fromarray(arr, mode="RGBA").save(png)
    constraint = Constraint(
        view=ViewState(
            camera=_camera(16, 16),
            overlay=Overlay(str(png)),
            light=LightSource(strength=torch.tensor(2.0)),
        ),
        type="edit",
        edit_prompt="x",
    )
    script = _script({"cid": constraint}, Config({}))
    seen = {}

    class ShadedRenderer:
        def __call__(self, data, cam, light):
            seen["strength"] = float(light.strength)
            return {"render": torch.ones(1, 4, cam.H, cam.W)}

    script.get_edit_renderer = ShadedRenderer

    def no_albedo():
        raise AssertionError("stored light should select the shaded renderer")

    script.get_albedo_renderer = no_albedo
    assert float(script.constraint_rgb_loss()) >= 0
    assert seen["strength"] == 2.0


def test_gradient_clip_applies_when_configured():
    script = _script({}, Config({}))
    p = torch.nn.Parameter(torch.zeros(2))
    p.grad = torch.tensor([3.0, 4.0])
    script.model.get_parameters = lambda: [p]
    script.config = Config({"optim": {"grad_clip": 1.0}})
    script._clip_grads()
    assert float(p.grad.norm()) == pytest.approx(1.0)
    script.config = Config({"optim": {"grad_clip": None}})
    p.grad = torch.tensor([3.0, 4.0])
    script._clip_grads()
    assert float(p.grad.norm()) == pytest.approx(5.0)


def test_constraint_rgb_regularizer_wiring(monkeypatch):
    script = _script({}, Config({}))
    script.config = Config(
        {
            "loss": {
                "jacobian": 0,
                "composed_jacobian": 0,
                "view_dependence": 0,
                "laplacian": 0,
                "volume": 0,
                "silhouette": 0,
                "constraint_rgb": 5.0,
                "depth": 0,
                "constraint_sds": 0,
                "hold": 0,
            }
        }
    )
    monkeypatch.setattr(script, "constraint_rgb_loss", lambda: torch.tensor(0.2))
    regs = script._regularizer_losses([], 1)
    assert "constraint_rgb" in regs
    assert regs["constraint_rgb"][0].item() == pytest.approx(0.2)
    assert regs["constraint_rgb"][1] == 5.0


# ----------------------------------------------------------- trainer pipeline


def test_prepare_constraint_edits_attaches_matted_overlay(monkeypatch, tmp_path):
    import vdsds.scripts.train_sds as train_module

    camera = _camera()
    constraint = Constraint(
        view=ViewState(camera=camera.copy()),
        prompt="",
        type="edit",
        edit_prompt="give it wings",
    )
    cid = "edit_cid"
    script = _script(
        {cid: constraint},
        Config(
            {
                "path": {"constraint_edit_dir": str(tmp_path / "cache")},
                "edit": {"max_side": 64},
            }
        ),
    )
    seen = {}

    class FakeRenderer:
        def __call__(self, data, cam, light):
            render = torch.ones(1, 4, cam.H, cam.W)
            return {"render": render}

    script.get_edit_renderer = FakeRenderer

    def fake_edit(cls, imgs, prompts, **kwargs):
        seen["prompts"] = list(prompts)
        seen["kwargs"] = kwargs
        # 40% border on a 64 px camera -> 26 px each side; the crop below
        # must restore the exact camera frame.
        assert imgs.shape == (1, 3, 116, 116)
        return torch.full((1, 4, 116, 116), 0.5)

    def fake_remove(cls, imgs, device=None):
        rgba = imgs.clone()
        rgba[:, 3] = 0.0
        rgba[:, :, 16:48, 16:48] = 1.0
        return rgba

    monkeypatch.setattr(train_module.ImageEditor, "edit", classmethod(fake_edit))
    monkeypatch.setattr(train_module.BackgroundRemover, "remove", classmethod(fake_remove))

    script.prepare_constraint_edits()

    assert seen["prompts"] == ["give it wings"]
    assert seen["kwargs"]["max_side"] == 64
    overlay = constraint.view.overlay
    assert isinstance(overlay, Overlay)
    assert overlay.img.image().shape == (1, 4, 64, 64)
    # The generated target must land (up to Overlay's integer-pixel
    # centering) on the camera frame, not shrunk into it.
    assert (overlay.image(64, 64) - overlay.img.image()).abs().mean() < 0.05
    assert bool((overlay.img.image()[0, 3] == 0).any())
    assert overlay.path is not None
    # Existing losses now see the synthesized image.
    for types in (DEPTH_TYPES, SILHOUETTE_TYPES):
        assert cid in select_constraints(script.constraints, types)
    assert cid not in select_constraints(script.constraints, IMAGE_TYPES)


def test_edit_cache_is_reused(monkeypatch, tmp_path):
    import vdsds.scripts.train_sds as train_module

    cache = tmp_path / "cache"
    constraint = Constraint(
        view=ViewState(_camera()), type="edit", edit_prompt="same edit"
    )
    script = _script(
        {"cid": constraint},
        Config({"path": {"constraint_edit_dir": str(cache)}}),
    )
    script.get_edit_renderer = lambda: (lambda data, cam, light: {
        "render": torch.ones(1, 4, cam.H, cam.W)
    })
    monkeypatch.setattr(
        train_module.ImageEditor,
        "edit",
        classmethod(lambda cls, imgs, prompts, **kw: torch.ones(1, 4, 64, 64)),
    )
    monkeypatch.setattr(
        train_module.BackgroundRemover,
        "remove",
        classmethod(lambda cls, imgs, device=None: imgs),
    )
    script.prepare_constraint_edits()
    assert len(list(cache.glob("cid_*.png"))) == 1

    def should_not_run(*args, **kwargs):
        raise AssertionError("cached edit should not call the editor again")

    monkeypatch.setattr(
        train_module.ImageEditor, "edit", classmethod(should_not_run)
    )
    script.prepare_constraint_edits()
    assert constraint.view.overlay.path.endswith(".png")


def test_edit_prompt_without_instruction_is_skipped(monkeypatch):
    import vdsds.scripts.train_sds as train_module

    constraint = Constraint(view=ViewState(_camera()), type="edit", edit_prompt="")

    def should_not_run(*args, **kwargs):
        raise AssertionError("empty edit prompt should be skipped")

    monkeypatch.setattr(train_module.ImageEditor, "edit", classmethod(should_not_run))
    script = _script({"cid": constraint}, Config({}))
    script.prepare_constraint_edits()
    assert constraint.view.overlay is None


def test_regular_prompt_on_edit_constraint_feeds_diffusion_concepts():
    constraint = Constraint(
        view=ViewState(_camera()),
        prompt="a winged horse",
        type="edit",
        edit_prompt="add wings",
    )
    assert prompts_from_constraints(select_constraints({"cid": constraint}, PROMPT_TYPES)) == {
        "cid": "a winged horse"
    }
    script = _script({"cid": constraint}, Config({}))
    prompts, anchors = script.get_constraint_prompts()
    assert prompts == ["a winged horse"]
    assert len(anchors) == 1 and len(anchors[0]) == 3


def test_edit_overlay_image_uses_alpha_matte_for_silhouette_target():
    # Sanity check the interface the loss actually reads: overlay.image()
    # at the constraint camera resolution is RGBA with our matte.
    rgba = torch.zeros(3, 4, 8, 8)
    rgba[:, :3] = torch.tensor([0.1, 0.2, 0.3]).view(1, 3, 1, 1)
    rgba[:, 3, 2:6, 2:6] = 1.0
    overlay = Overlay(_splimage(rgba[0]))
    placed = overlay.image(8, 8)
    assert placed.shape == (1, 4, 8, 8)
    assert bool((placed[0, 3] > 0.5).any())
    assert bool((placed[0, 3] < 0.5).any())


def _splimage(chw):
    from vdsds.utils.img import Splimage

    return Splimage(chw)
