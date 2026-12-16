import hashlib
import json
import logging
import math
import random
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import ClassVar

import torch
import torch.nn.functional as F
from jaxtyping import Float
from torch import Tensor

from ..rendering import Camera, CameraCoordinates, LightSource, Renderer
from ..rendering.conventions import FORWARD
from ..rendering.light import cosine_sample_hemisphere
from ..rendering.shader import (
    Albedo,
    Alpha,
    Antialias,
    BackgroundColor,
    Clamp,
    HardLambertShader,
    LambdaShader,
    Normal,
    SoftLambertShader,
)
from ..rendering.view_state import Overlay, camera_to_dict
from ..representations.constraints import (
    DEPTH_TYPES,
    EDIT_TYPES,
    HOLD_TYPES,
    IMAGE_TYPES,
    PROMPT_TYPES,
    SILHOUETTE_TYPES,
    Constraint,
    ConstraintManager,
    anchors_from_constraints,
    prompts_from_constraints,
    select_constraints,
)
from ..utils.config import Config
from ..utils.deepfloyd import DeepFloydGuidance
from ..utils.depth import DepthAnything
from ..utils.img import ImgUtils, Splimage
from ..utils.imgedit import ImageEditor
from ..utils.quaternion import Quaternion
from ..utils.rmbg import BackgroundRemover
from ..utils.resize_right import resize
from ..utils.spherical_basis import SphericalGaussianBasis
from ..utils.video import write_video
from ..utils.view_prompts import ViewPromptSet, format_view_weights, view_qualifier
from .analyze import AnalyzeDeformation
from .base import ViewableScript
from .orbit import OrbitFrames

logger = logging.getLogger(__name__)


def _cotan_degree_inv(mesh) -> Float[Tensor, "V"]:
    """Inverse cotan degrees of a mesh, for neighbor-averaging.

    The mesh cotan Laplacian is L = W - D (W = cotan weights, D = positive
    per-vertex degree diagonal), so D = -diag(L). Neither sparse backend
    exposes .diagonal() in this torch build, so the diagonal is read from
    the COO index/value arrays directly.

    Args:
        mesh: Mesh exposing L_cotan (coalesced COO, V x V).

    Returns:
        out: 1 / D_ii per vertex.
    """
    L = mesh.L_cotan.coalesce()
    idx = L.indices()
    vals = L.values()
    diag = vals[idx[0] == idx[1]]
    return 1.0 / (-diag).clamp_min(1e-8)


def _fibonacci_directions(n: int, device) -> Float[Tensor, "M 3"]:
    """N unit directions evenly distributed on the sphere (Fibonacci).

    Args:
        n: Number of directions.
        device: Target device.

    Returns:
        out: Unit directions (n, 3).
    """
    i = torch.arange(n, device=device, dtype=torch.float32) + 0.5
    polar = torch.acos(1 - 2 * i / n)
    azim = torch.pi * (1 + 5**0.5) * i
    return torch.stack(
        [azim.cos() * polar.sin(), azim.sin() * polar.sin(), polar.cos()], dim=-1
    )


def _camera_at_direction(direction: Float[Tensor, "3"], radius: float, device) -> Camera:
    """Camera positioned along `direction` (centroid -> camera) at `radius`.

    Only the camera location matters for the deformation evaluation; the
    roll around the direction is arbitrary. The rotation places the
    default forward axis (0, 0, -1) onto the requested direction, matching
    the default camera's placement convention (it sits at -Z).

    Args:
        direction: Unit camera-position direction, (3,).
        radius: Camera distance from the origin.
        device: Target device.

    Returns:
        out: Camera whose location is `radius * direction`.
    """
    direction = direction / direction.norm().clamp_min(1e-8)
    fwd = torch.tensor(FORWARD, dtype=torch.float32, device=device)
    axis = torch.linalg.cross(fwd, direction)
    c = (fwd * direction).sum()
    if c < -1 + 1e-6:
        # Antipode: 180 degrees about any axis perpendicular to forward.
        axis = torch.tensor([1.0, 0.0, 0.0], device=device)
        Q = Quaternion.from_axis_angle(axis, torch.tensor(torch.pi, device=device))
    elif axis.norm() < 1e-8:
        Q = Quaternion.identity().to(device)
    else:
        # Quaternion.rotate_vector applies the conjugate (q* v q), i.e. the
        # inverse of the from_axis_angle rotation; negate the angle so the
        # forward axis lands on the requested direction.
        Q = Quaternion.from_axis_angle(
            axis / axis.norm(), -torch.acos(c.clamp(-1.0, 1.0))
        )
    return Camera(
        H=64, W=64, F=60, co=CameraCoordinates(radius=radius, Q=Q)
    ).to(device)



class TrainModelSDS(ViewableScript):
    # Shading profiles place the shader/lighting keys that differ between the
    # legacy renderer setup and the MeshUp-parity renderer setup (see
    # experiments/meshup_parity.yaml). Profile values only fill leaves that
    # neither the class defaults nor the user config set, so explicitly
    # configured values always win. Select 'none' to skip the mechanism
    # entirely (all profile-managed keys must then come from the config).
    _shading_profiles: ClassVar[dict[str, dict[str, any]]] = {
        "legacy": {
            "shader": {
                "shading": "soft",
                "bg_color": [0.2, 0.7, 0.0],
                "crop_fit": True,
            },
            "lighting": {
                "alignment": "camera",
                "jitter_sigma": math.pi / 4,
            },
        },
        "meshup": {
            "shader": {
                "shading": "hard",
                "bg_color": [1.0, 1.0, 1.0],
                "crop_fit": False,
            },
            "lighting": {
                "alignment": "cosine_camera",
                "jitter_sigma": 0.0,
            },
        },
    }
    _default_profile: ClassVar[str] = "meshup"  # New (workspace) config.

    _default_config_overrides: ClassVar[dict[str, any]] = {
        "log": {
            "print": True,
            "save": True,
        },
        "window": {
            "fps": 12,
            "close_on_finish": True,
        },
        "path": {
            "run_dir": None,
            # Optional cache directory for generated 'edit' constraint
            # targets. Files are keyed by constraint id, edit text and
            # camera, so later runs skip the (expensive) edit inference.
            "constraint_edit_dir": None,
        },
        # Qwen-Image-Edit-2511 (SDNQ uint4) settings for 'edit'
        # constraints. It fits in ~22 GB peak VRAM, so no CPU offload is
        # needed; 'cpu_offload' is an escape hatch for the full bf16
        # weights. Avoid checkpoints that quantize the VAE (static output).
        "edit": {
            "model": "Disty0/Qwen-Image-Edit-2511-SDNQ-uint4-svd-r32",
            "steps": 40,
            # Lower CFG and a framing instruction keep edits from turning
            # into caricatures or running off the canvas.
            "true_cfg_scale": 2.5,
            "instruction": (
                "Keep the entire subject fully visible inside the frame "
                "with clear margins; do not crop or extend it beyond the edges"
            ),
            "guidance_scale": 1.0,
            "negative_prompt": " ",
            "seed": 0,
            "max_side": 1024,
            # Fraction of the longer camera side added on *each* side of
            # the source render before editing (default 25%). The margin keeps the edit
            # model from running out of canvas (e.g. growing a snout into
            # the frame edge); the result is cropped back to the camera.
            "border": 0.4,
            "cpu_offload": False,
            "device": None,
        },
        "optim": {
            "epochs": 1500,
            "lr": 0.0025,
            # Optional global gradient-norm clip (None disables). Useful
            # for assets whose Poisson solve amplifies occasional large
            # constraint-view gradients into an exploding deformation.
            "grad_clip": None,
            "accum_steps": 2,
            "step_mode": "accum",  # Options: 'accum' (ours), 'meshup'
            "seed": None,
            "train_model": False,
            "train_centroids": False,
            "train_sigmas": False,
            "train_weights": True,
        },
        "diffusion": {
            "loss": "bsd",  # Options: 'sds','bsd'
            "model_size": "L",  # Options: 'S', 'M', 'L', 'XL'
            "dtype": "float16",
            "cpu_offload": False,
            "guidance_scale": 100.0,
        },
        "prompt": {
            "text": ["Moose with large antlers", "Giraffe"],
            "anchors": [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],
            # "text": ["Moose with large antlers"],
            # "anchors": [[1.0, 0.0, 0.0]],
            "overlap": 0.75,
            "basis_proc": "norm",  # Options: 'norm', 'square', 'max'
            "negative": None,
            "base": None,  # Base prompt text, e.g. the base object.
            "base_branch_weight": -0.2,  # Blend weight of the base branch.
            # Extra strings appended to every prompt (e.g. rendering style
            # qualifiers like '4k', 'realistic', 'unreal engine').
            "extra": [],
            # View-dependent prompts: every concept prompt is expanded into
            # one variant per canonical view ("{prompt}, {qualifier}"), all
            # variants are encoded once up front, and each render composites
            # the embeddings for its camera (view weights x concept branch
            # weights). Works with both 'sds' and 'bsd' diffusion losses.
            "view_dependent": False,
            # 4-view cardinal set: contradiction-free conditioning - the
            # 5-view ring left the -X flank with a ~50/50 'front'+'back'
            # mix and no side qualifier (a confirmed artifact source);
            # every camera here is within 45 degrees of a compatible
            # view with no opposing pair.
            "views": ["front", "side", "back", "sideL"],
            "view_mode": "mix",  # Options: 'mix', 'select'
            "view_overlap": None,  # Angular falloff; None uses 'overlap'.
            # Perp-Neg (Armandpour et al. 2023) style conditioning: the
            # nearest view's prompt is the positive; the other views'
            # directions push orthogonally to it as negatives.
            # 'score': faithful score-space version (one extra UNet pass
            # per view; SDS loss only). 'embed': the heuristic applied to
            # the precomputed embeddings (no extra cost; both losses).
            "perpneg": False,
            "perpneg_mode": "score",  # Options: 'score', 'embed'
            "perpneg_scale": 1.5,  # Negative weight magnitude.
            "perpneg_weighting": "sphere",  # Options: 'fixed', 'sphere'
        },
        "loss": {
            "diffusion": 1.0,
            "jacobian": 0.0,  # Weight-space prior; swept to suppress motion.
            "composed_jacobian": 500.0,  # Per-entry reg at rendered view dirs.
            "laplacian": 0.0,
            # 'deformed': cotan-Laplacian difference against the base mesh
            # sampled around the sphere (default; the per-function Poisson
            # variant stays near zero for affine per-function fields).
            "laplacian_mode": "deformed",  # Options: 'deformed', 'functions'
            "laplacian_eval_points": 4,  # Sampled directions ('deformed').
            # Neighbor-averaging steps smoothing the per-vertex Laplacian
            # difference before the penalty (0 = off). Smoothed targets
            # region-level deviation from the base mesh, letting local
            # detail ridges through.
            "laplacian_smooth": 0,
            "volume": 0.0,
            "volume_eval_points": 32,
            "view_dependence": 3000.0,  # Anti-inflation of the view basis.
            # Constraint-view rendered-vs-monocular depth distribution
            # loss over the constraint images' DA v3 depths (see
            # TrainModelSDS.depth_loss; wired as an epoch regularizer;
            # DA v3 load/infer/unload happens once before the run).
            "depth": 0.0,
            # Pixel-wise MSE between the albedo render and the target
            # image at each constraint view (foreground pixels only).
            # Useful alongside silhouette in the geometry phase: it ties
            # surface color/pattern to the edited target without going
            # through the diffusion model.
            "constraint_rgb": 0.0,
            # Constraint-view silhouette consistency loss (top-k
            # Chamfer against the constraint overlays' alpha; wired as
            # an epoch regularizer).
            "silhouette": 100.0,
            # Weight of the silhouette under-coverage (inverse) term;
            # 0 keeps the original over-coverage-only behavior.
            "silhouette_inverse": 0.0,
            # Periodic Taubin-smoothing projection of the VD deformation
            # (see TrainModelSDS.smooth_projection): every 'smooth_every'
            # epochs (0 = off), 'smooth_meshes' deformed meshes are
            # sampled around the view sphere, Taubin-smoothed
            # ('smooth_taubin_steps' cotan lambda|mu iterations), and the
            # deformation weights are fit to the smoothed meshes by
            # 'smooth_fit_loops' gradient-descent loops at
            # 'smooth_fit_lr' (Adam over J_deform.weights only). The fit
            # residual is logged as 'smooth_residual' (before) and
            # 'smooth_fit' (after).
            "smooth_every": 0,
            "smooth_meshes": 16,
            # Direction sampling for the projection: 'random' (uniform on
            # the sphere, fresh per event) or 'fibonacci' (fixed evenly
            # distributed ring).
            "smooth_sampling": "random",
            "smooth_taubin_steps": 5,
            "smooth_taubin_lambda": 0.5,
            "smooth_taubin_k": 0.1,
            "smooth_fit_loops": 10,
            "smooth_fit_lr": 0.0025,
            # Clear the outer optimizer's Adam moments for the deformation
            # weights after each projection (they refer to the pre-projection
            # parameter neighborhood).
            "smooth_reset_optim": True,
            # Paired-noise DDS loss over 'image' constraints (see
            # TrainModelSDS.constraint_sds_loss and DeepFloydGuidance.
            # DDS): the constraint photo is the diffusion reference at
            # the constraint camera. Stochastic per (t, noise) draw;
            # averaged over 'constraint_sds_draws' draws per epoch.
            "constraint_sds": 0.0,
            # DDS draws per epoch (averaged); one grad UNet pass each.
            "constraint_sds_draws": 2,
            # Upper fraction of the noise schedule DDS samples t from
            # (the paired difference loses its signal toward pure
            # noise).
            "constraint_sds_t_max": 0.5,
            # Fixed (t, noise) draw bank for the DDS loss: per-step
            # sampling noise buries the (subtle) paired signal under
            # gradient variance, so draws are pre-sampled once and
            # cycled -- the gradient becomes a consistent direction the
            # optimizer can descend.
            "constraint_sds_bank": 8,
            # Content-border pixels kept around the union of the
            # render's and the reference's content extents before the
            # latent encoding (both images are cropped to the same
            # window, so the comparison is pixel-aligned without dead
            # background).
            "constraint_sds_border": 16,
            # Zero-displacement pin over 'hold' constraints (see
            # TrainModelSDS.hold_loss): vertices projecting into the
            # constraint's region keep their source position.
            "hold": 0.0,
            # Weight each held vertex's penalty by its front-facing
            # visibility (clamped normal-to-camera dot) instead of a
            # flat penalty over the whole selected region.
            "hold_visible_only": False,
            # Directional hold weighting over the view-direction sphere
            # (see TrainModelSDS.hold_direction_weights): 'hold'
            # constraints are anchors of value 1, every other loaded
            # constraint an anchor of value 0, and the normalized
            # spherical-Gaussian field between them multiplies the
            # per-vertex hold penalty -- geometry stays pinned around
            # the hold directions and free around the constraints that
            # drive deformation.
            "hold_directional": True,
            # Angular falloff of the hold-direction Gaussians; None
            # falls back to 'prompt.overlap'.
            "hold_overlap": None,
        },
        "model": {"name": "vertextured_mesh"},
        "deformation": {
            "name": "vd_full",  # Options: 'full', 'vd_full', 'vd_restrained'
            "num_funcs": 12,
            "init": "fibonacci",  # Options: 'fibonacci', 'random'
            "overlap": 2.25,
            "normalize": False,
            "equi_optim_steps": 200,
        },
        "camera": {
            "H": 512,
            "W": 512,
            "Zn": 0.01,
            "Zf": 50.0,
            "F_min": 30,
            "F_max": 90,
            "radius_min": 1.25,
            "radius_max": 1.75,
            "views": 8,
            "view_source": "orbit",  # Options: 'random', 'orbit'abs
            "elevation_min": 0.0,  # Only used for 'orbit' mode
            "elevation_max": math.pi / 3,  # Only used for 'orbit' mode
            "point_upwards": True,
            "aug_views": 0,
            "aug_type": "jitter",  # Options: 'jitter', 'random'
            "jitter_range": math.pi / 4,
            "adapt_dist": False,  # MeshUp-style per-epoch distance rescale.
            "force_deformation_alignment": False,
            # Orthographic rendering: distortion-free camera (fills the
            # frame regardless of distance). ortho_scale None auto-fits
            # the source mesh bounding box (+ margin) at startup.
            "orthographic": False,
            "ortho_scale": None,
        },
        "shader": {
            "resize": True,
            "down_H": 224,  # Only used if 'resize' is True
            "down_W": 224,  # Only used if 'resize' is True
            "shading_beta": 5.0,
            # 'shading', 'bg_color' and 'crop_fit' are managed by the
            # shading profiles (see _shading_profiles).
            "antialias": True,
        },
        "lighting": {
            # 'alignment' and 'jitter_sigma' are managed by the shading
            # profiles (see _shading_profiles).
            "strength": 5.0,
        },
        "post": {
            "orbit": True,
            "check_batch_views": 2,
            "analyze": True,
            # Mid-run deformation checkpoint interval (epochs; 0 = off).
            "checkpoint_every": 500,
            # Snapshot render interval (epochs; 0 = off): fixed cameras
            # into run_dir/renders/ for mid-run visual judgment.
            "render_every": 100,
            # Short orbit video interval (epochs; 0 = off): the in-memory
            # model rendered from a front-starting orbit into
            # run_dir/orbits/.
            "orbit_every": 200,
            # Frame count of each periodic orbit video.
            "orbit_frames": 120,
        },
        # Training-phase schedule: switches the shading/lighting profile,
        # the step mode ('accum' vs 'meshup' batch computing) and any other
        # dotted-key overrides at epoch boundaries. Each entry is at least
        # {'epochs': N}; 'profile': 'meshup'|'legacy'|'none' applies its
        # shading profile, remaining keys are merged as full-strength
        # overrides (e.g. {'optim.step_mode': 'meshup'}). When non-empty,
        # the phase epoch counts sum to the effective total and replace
        # 'optim.epochs'.
        "schedule": [],
    }

    def _apply_profile(self) -> None:
        """Applies the shading profile selected by the merged config.

        Fills every profile-managed leaf key that neither the class
        defaults nor the user config set, so explicitly configured values
        always win. Runs once at the top of :meth:`run`, before any
        rendering settings are read; the whole mechanism can be bypassed
        with 'profile: none'.
        """
        name = self.config.pop("profile", None)
        if name is None:
            name = self._default_profile
        if name == "none":
            return
        if name not in self._shading_profiles:
            raise ValueError(f"Shading profile '{name}' is invalid.")
        self._fill_missing(self.config, self._shading_profiles[name])

    def _fill_missing(self, config: Config, values: dict[str, any]):
        for key, value in values.items():
            if key not in config:
                config[key] = value
            elif isinstance(value, Mapping):
                self._fill_missing(config[key], value)

    def get_constraints(self) -> dict[str, Constraint]:
        """Load the constraints from the configured JSON file.

        Reads the JSON at 'path.constraints' (typically provided via the
        --constraints flag). Returns empty when the config entry is None
        (the default); constraints are only ever loaded from the file.

        With 'path.constraint_grayscale', every overlay image is
        converted to its luminance in memory (alpha preserved) — the
        references become black/white versions of themselves. The
        transform is view-time only: overlays stay path-backed, so
        serialization and the on-disk files are untouched.

        Returns:
            out: The id-keyed constraint dict.
        """
        path = self.config.get("path", None)
        if path is None:
            return {}
        constraints_path = path.get("constraints", None)
        if constraints_path is None:
            return {}
        constraints = ConstraintManager(Path(constraints_path)).items()
        if path.get("constraint_grayscale", False):
            for constraint in constraints.values():
                view = constraint.view
                overlay = view.overlay if view is not None else None
                if overlay is None or overlay.img is None:
                    continue
                img = overlay.img.image()  # (B, C, H, W)
                rgb, alpha = img[:, :3], img[:, 3:4]
                weights = torch.tensor(
                    [0.299, 0.587, 0.114], device=img.device, dtype=img.dtype
                )
                luminance = (rgb * weights[None, :, None, None]).sum(
                    dim=1, keepdim=True
                )
                gray = torch.cat([luminance.expand_as(rgb), alpha], dim=1)
                overlay.img = Splimage(gray)
        return constraints

    def prepare_constraint_edits(self) -> None:
        """Synthesize RGBA targets for 'edit' constraints before training.

        Each edit constraint is rendered at its captured camera (the
        viewer-matching half-Lambert chain over the starting geometry,
        with alpha intact), composited over a background color chosen to
        contrast with the shaded subject, then edited by
        Qwen-Image-Edit-2511 and foreground-matted with RMBG. The RGBA
        image is
        attached to the constraint's view as an overlay, so the existing
        silhouette and depth losses consume it like any other image
        constraint. The constraint's *regular* prompt, if any, is left for
        the view-dependent diffusion concepts.

        With ``path.constraint_edit_dir`` the targets are cached as PNGs
        keyed by constraint id, edit text and camera; later runs reuse them
        and the overlays stay path-backed. Without it they live only in
        memory for this run. Both models load and unload within their own
        inference calls -- nothing stays resident after this method.
        """
        eligible = {
            cid: c
            for cid, c in select_constraints(self.constraints, EDIT_TYPES).items()
            if c.view is not None
            and c.view.camera is not None
            and str(c.edit_prompt or "").strip()
        }
        if not eligible:
            return
        cfg = self.config.get("edit", None) or {}
        path_cfg = self.config.get("path", None) or {}
        cache_dir = path_cfg.get("constraint_edit_dir", None)
        if cache_dir is not None:
            cache_dir = Path(cache_dir)
            cache_dir.mkdir(parents=True, exist_ok=True)
        device = cfg.get("device", None) or self.device
        run_dir = path_cfg.get("run_dir", None)
        edit_out = Path(run_dir) / "edit_images" if run_dir is not None else None
        if edit_out is not None:
            edit_out.mkdir(parents=True, exist_ok=True)
        qwen_cache = cache_dir / "qwen" if cache_dir is not None else None
        if qwen_cache is not None:
            qwen_cache.mkdir(parents=True, exist_ok=True)
        generated = 0
        for cid, constraint in eligible.items():
            view = constraint.view
            camera = view.camera.copy().to(self.device)
            prompt = str(constraint.edit_prompt).strip()
            instruction = str(cfg.get("instruction", "")).strip()
            full_prompt = prompt + (", " + instruction if instruction else "")
            cfg_scale = float(cfg.get("true_cfg_scale", 2.5))
            # A generous margin (40% of the frame per side) plus the
            # framing instruction keeps the edited subject inside view.
            border = max(
                1, round(float(cfg.get("border", 0.4)) * max(camera.H, camera.W))
            )
            digest = hashlib.sha1(
                json.dumps(
                    {
                        "edit": full_prompt,
                        "camera": camera_to_dict(camera),
                        "border": border,
                        "cfg": cfg_scale,
                    },
                    sort_keys=True,
                ).encode()
            ).hexdigest()[:12]
            cache_path = (
                cache_dir / f"{cid}_{digest}.png" if cache_dir is not None else None
            )
            # Overlay.image() fits the image's diagonal square into the
            # camera frame. The edit target is already camera-sized, so
            # undo that fit to keep it pixel-aligned with the render.
            side = math.ceil(math.sqrt(camera.H**2 + camera.W**2))
            fit = side / min(camera.H, camera.W)
            light = LightSource.from_camera(
                camera, strength=torch.tensor(1.5, device=self.device)
            )
            # Snapshot the exact light used for the edit source so the
            # constraint-view RGB loss can reproduce it.
            view.light = LightSource(
                origin=light.origin.detach().cpu(),
                strength=light.strength.detach().cpu(),
            )
            if cache_path is not None and cache_path.exists():
                view.overlay = Overlay(str(cache_path), scale=fit, alpha=1.0)
                if edit_out is not None:
                    shutil.copy2(cache_path, edit_out / f"{cid}_{digest}_target.png")
                    cached_qwen = (
                        qwen_cache / f"{cid}_{digest}.png"
                        if qwen_cache is not None
                        else None
                    )
                    if cached_qwen is not None and cached_qwen.exists():
                        shutil.copy2(
                            cached_qwen, edit_out / f"{cid}_{digest}_qwen.png"
                        )
                continue
            with torch.no_grad():
                render = self.get_edit_renderer()(
                    self.model.deformed(camera), camera, light
                )["render"][0].clamp(0.0, 1.0).cpu()
            bg = ImgUtils.background_color(render)
            print(f"  {cid[:6]}: edit background {[round(float(v), 2) for v in bg]}")
            alpha = render[3:4]
            rgb = alpha * render[:3] + (1 - alpha) * bg.view(3, 1, 1)
            padded = F.pad(rgb, (border, border, border, border))
            padded[:, :border] = bg.view(3, 1, 1)
            padded[:, -border:] = bg.view(3, 1, 1)
            padded[:, :, :border] = bg.view(3, 1, 1)
            padded[:, :, -border:] = bg.view(3, 1, 1)
            edited = ImageEditor.edit(
                padded[None],
                [full_prompt],
                device=device,
                max_side=int(cfg.get("max_side", 1024)),
                model_id=cfg.get("model", None),
                cpu_offload=bool(cfg.get("cpu_offload", False)),
                num_inference_steps=int(cfg.get("steps", 40)),
                true_cfg_scale=cfg_scale,
                guidance_scale=float(cfg.get("guidance_scale", 1.0)),
                negative_prompt=cfg.get("negative_prompt", " "),
                seed=cfg.get("seed", 0),
            )
            # Crop the bordered edit back to the constraint camera frame.
            edited = edited[
                :, :, border : border + camera.H, border : border + camera.W
            ]
            # Persist the raw Qwen output (before matting) both in the cache
            # and in this run's folder.
            if qwen_cache is not None:
                ImgUtils.tensor2pil(edited).save(qwen_cache / f"{cid}_{digest}.png")
            if edit_out is not None:
                ImgUtils.tensor2pil(edited).save(edit_out / f"{cid}_{digest}_qwen.png")
            rgba = BackgroundRemover.clean(
                ImgUtils.resize(
                    BackgroundRemover.remove(edited, device=device),
                    camera.H,
                    camera.W,
                ),
                background=bg.tolist(),
            )
            if cache_path is not None:
                ImgUtils.tensor2pil(rgba).save(cache_path)
                view.overlay = Overlay(str(cache_path), scale=fit, alpha=1.0)
            else:
                view.overlay = Overlay(Splimage(rgba[0]), scale=fit, alpha=1.0)
            if edit_out is not None:
                ImgUtils.tensor2pil(rgba).save(edit_out / f"{cid}_{digest}_target.png")
            generated += 1
        print(
            f"Prepared {generated} edit target(s) for {len(eligible)} "
            f"edit constraint(s)."
        )

    def _prune_constraint_losses(self):
        """Zeroes constraint-view loss weights with no qualifying
        constraints.

        The constraint-workflow defaults (e.g. loss.silhouette = 100)
        assume qualifying constraints exist; a run whose constraint set
        contains none of a loss's eligible kinds (e.g. only 'image'
        constraints for the silhouette weight, or no constraints at
        all) would otherwise raise at the first epoch. Each loss is
        disabled explicitly, with a notice, when its eligible set is
        empty: silhouette/depth need overlays, DDS needs 'image'
        constraints, hold needs 'hold' constraints -- all need views.
        """
        eligible = {
            "silhouette": (SILHOUETTE_TYPES, True),
            "depth": (DEPTH_TYPES, True),
            "constraint_rgb": (SILHOUETTE_TYPES + IMAGE_TYPES, True),
            "constraint_sds": (IMAGE_TYPES, True),
            "hold": (HOLD_TYPES, False),
        }
        loss_cfg = self.config.get("loss", None)
        if loss_cfg is None:
            return
        disabled = []
        for name, (types, needs_overlay) in eligible.items():
            if loss_cfg.get(name, 0.0) == 0.0:
                continue
            qualifies = [
                c
                for c in self.constraints.values()
                if c.type in types
                and c.view is not None
                and c.view.camera is not None
                and (c.view.overlay is not None or not needs_overlay)
            ]
            if not qualifies:
                loss_cfg[name] = 0.0
                disabled.append(name)
        if disabled:
            print(
                "No qualifying constraints for the constraint-view "
                f"loss(es) {', '.join(disabled)}; disabled."
            )

    def get_depth_renderer(self) -> Renderer:
        """Cached depth renderer (clip-space z/w, ``NO_DEPTH`` background)."""
        if not hasattr(self, "_depth_renderer"):
            self._depth_renderer = Renderer.depth(self.device)
        return self._depth_renderer

    def prepare_constraint_depths(self) -> None:
        """Precompute the constraint mono depths before the run starts.

        DA v3 loads, infers all depth-eligible constraint images and
        unloads within the single :meth:`DepthAnything.depth_from_constraints`
        call; nothing of it is needed during training. Only constraints
        whose type participates in the depth loss ('depth', 'form',
        legacy None) are inferred; 'image'/'silhouette' constraints are
        skipped.
        """
        eligible = select_constraints(self.constraints, DEPTH_TYPES)
        self._mono_depths = DepthAnything.depth_from_constraints(eligible)

    def depth_loss(self, mode: str = "affine") -> Float[Tensor, ""]:
        """Rendered-vs-monocular depth distribution loss over the views
        of the loaded constraints.

        The monocular references are the precomputed DA v3 depths of
        the constraint images (:meth:`prepare_constraint_depths`, run
        once before training when ``loss.depth`` is enabled). The
        rendered reference is the clip-space depth of the deformed
        model at the constraint cameras (``Renderer.depth``,
        ``NO_DEPTH`` background); mono maps are resampled to the
        camera resolution.

        Args:
            mode: Depth loss mode ('affine' or 'minmax') passed
                through to :func:`depth_loss`.

        Returns:
            out: Scalar depth loss over the constraint batch.
        """
        from ..utils.depth import depth_loss

        if not hasattr(self, "_mono_depths"):
            raise ValueError(
                "Constraint mono depths are not precomputed; enable "
                "'loss.depth' so they are derived before the run starts."
            )
        rendered, measured = [], []
        for cid, mono in self._mono_depths.items():
            camera = self.constraints[cid].view.camera.copy().to(self.device)
            data = self.model.deformed(camera)
            rendered.append(
                self.get_depth_renderer()(data, camera, self.randomized_light(camera))[
                    "depth"
                ]
            )
            measured.append(
                ImgUtils.resize(mono[None, None], camera.H, camera.W).to(self.device)
            )
        if len(rendered) == 0:
            raise ValueError("Depth loss requires constraints with images and views.")
        return depth_loss(
            torch.cat(rendered, dim=0), torch.cat(measured, dim=0), mode=mode
        )

    def silhouette_loss(self) -> Float[Tensor, ""]:
        """Silhouette consistency loss over the views of the loaded
        constraints.

        Forwards to the original ported implementation
        (:func:`vdsds.utils.silhouette.silhouette_loss`, unmodified:
        top-k Chamfer distance from projected out-of-mask deformed-mesh
        vertices to the target silhouette pixels, over-coverage term
        only). The loss requires an RGBA image from the constraint: the
        constraint overlay is placed at the constraint camera's
        resolution and its alpha channel carries the target silhouette.

        Constraints without an overlay are skipped with a notice; with
        none qualifying, this raises. Wired into the epoch update as a
        regularizer via ``_regularizer_losses``; the config multiplier
        ``loss.silhouette`` applies there (per epoch; no
        accumulation-step compensation since the constraint batch is
        constant).

        Returns:
            out: Scalar silhouette loss over the constraint batch.
        """
        from ..utils.silhouette import silhouette_loss as silhouette_loss_fn

        tgt_imgs, meshes, cameras = [], [], []
        for cid, constraint in select_constraints(
            self.constraints, SILHOUETTE_TYPES
        ).items():
            view = constraint.view if constraint is not None else None
            overlay = view.overlay if view is not None else None
            camera = view.camera if view is not None else None
            if overlay is None:
                print(f"Skipping constraint {cid[:6]}: no overlay (rgba target).")
                continue
            if camera is None:
                print(f"Skipping constraint {cid[:6]}: no view attached.")
                continue
            camera = camera.copy().to(self.device)
            placed = overlay.image(camera.H, camera.W)
            if bool((placed[0, 3] >= 0.999).all()):
                print(
                    f"Constraint {cid[:6]}: overlay is fully opaque; its "
                    "alpha covers the whole frame, so the silhouette loss "
                    "has no out-of-mask vertices to penalize. The target "
                    "needs a transparent background (a real alpha "
                    "silhouette) to constrain the shape."
                )
            tgt_imgs.append(placed.to(self.device))
            meshes.append(self.model.deformed(camera))
            cameras.append(camera)
        if len(tgt_imgs) == 0:
            raise ValueError("Silhouette loss requires constraints with overlays.")
        loss_cfg = self.config.get("loss", None)
        in_weight = (
            loss_cfg.get("silhouette_inverse", 0.0) if loss_cfg is not None else 0.0
        )
        return silhouette_loss_fn(
            torch.cat(tgt_imgs, dim=0),
            meshes,
            cameras,
            in_weight=in_weight,
        )

    def get_albedo_renderer(self) -> Renderer:
        """Renderer for constraint-view RGB loss: unshaded albedo only."""
        if not hasattr(self, "_albedo_renderer"):
            self._albedo_renderer = Renderer([Albedo(), Clamp()], device=self.device)
        return self._albedo_renderer

    def constraint_rgb_loss(self) -> Float[Tensor, ""]:
        """MSE between the render and the target at constraint views.

        A constraint that carries a light snapshot is rendered with that
        exact illumination chain (the one used to produce its edit source),
        so the comparison needs no de-shading. Older constraints without a
        light fall back to the unshaded albedo render. Only foreground
        target pixels (alpha > 0.5) are compared, so the edited image's
        background cannot pull the surface color. Gradients flow through
        the deformed mesh into the deformation weights.
        """
        albedo_renderer = None  # created only for constraints without a light
        shaded_renderer = None
        losses = []
        for cid, constraint in select_constraints(
            self.constraints, SILHOUETTE_TYPES + IMAGE_TYPES
        ).items():
            view = constraint.view if constraint is not None else None
            overlay = view.overlay if view is not None else None
            if overlay is None or view.camera is None:
                continue
            camera = view.camera.copy().to(self.device)
            placed = overlay.image(camera.H, camera.W).to(self.device)
            target = placed[:, :3]
            mask = placed[:, 3:4] > 0.5
            if not bool(mask.any()):
                continue
            deformed = self.model.deformed(camera)
            if view.light is not None:
                if shaded_renderer is None:
                    shaded_renderer = self.get_edit_renderer()
                render = shaded_renderer(deformed, camera, view.light.to(self.device))[
                    "render"
                ][:, :3]
            else:
                if albedo_renderer is None:
                    albedo_renderer = self.get_albedo_renderer()
                light = LightSource.from_camera(
                    camera, strength=torch.tensor(1.5, device=self.device)
                )
                render = albedo_renderer(deformed, camera, light)["render"][:, :3]
            losses.append(((render - target) * mask).square().sum() / (mask.sum() * 3))
        if not losses:
            raise ValueError("Constraint RGB loss requires constraints with images.")
        return torch.stack(losses).mean()

    def constraint_cond_embed(self, cid: str) -> Float[Tensor, "T D"]:
        """The shared DDS conditioning embedding for one constraint.

        Both DDS branches must see the same embedding so the score
        difference isolates image content; this returns the
        per-camera conditioning the training loss itself would use at
        the constraint's view.

        - View-dependent prompts: the canonical-view composite at the
          constraint's camera direction, concept-weighted by the
          anchor basis at that direction; the perp-neg composite when
          perp-neg conditioning is active.
        - Flat prompts: the concept embedding selected by the anchor
          basis at the constraint's view direction (argmax); concept 0
          without a basis (plain single-prompt SDS).

        Args:
            cid: The constraint id (must carry a view).

        Returns:
            out: The (T, D) conditioning embedding.
        """
        camera = self.constraints[cid].view.camera.copy().to(self.device)
        center = self.model.model.centroid
        dirs = (camera.location - center)[None]  # centroid -> camera
        dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        viewset = getattr(self, "viewset", None)
        if viewset is not None:
            weights = None
            if self.prompt_basis is not None:
                # Anchor-basis convention: deltas point camera -> centroid.
                delta = (center - camera.location)[None]
                alphas = self.get_prompt_basis(self.prompt_basis, delta)
                weights = alphas[:, : self.prompt_basis.num_funcs]
            prompt_cfg = self.config.prompt
            if prompt_cfg.perpneg:
                composite = viewset.perpneg_embeds(
                    dirs,
                    concept_weights=weights,
                    weighting=prompt_cfg.perpneg_weighting,
                    scale=prompt_cfg.perpneg_scale,
                )
            else:
                composite = viewset.composite(dirs, concept_weights=weights)
            return composite[0]
        text_embeds = getattr(self, "text_embeds", None)
        if text_embeds is None:
            raise ValueError(
                "Constraint DDS needs the encoded prompt embeddings "
                "(set during run); plain flat-SDS setups without "
                "view-dependent prompts are not supported."
            )
        # Flat path: pick the concept by anchor argmax at the
        # constraint's view direction.
        idx = 0
        if self.prompt_basis is not None:
            delta = (center - camera.location)[None]
            alphas = self.get_prompt_basis(self.prompt_basis, delta)
            idx = int(alphas[:, : self.prompt_basis.num_funcs].argmax(dim=-1)[0])
        batch = getattr(self, "_embed_batch", 1)
        return text_embeds[idx * batch]

    def get_dds_renderer(self) -> Renderer:
        """Dedicated renderer for the DDS render branch.

        Matches the chain the constraint references were captured with
        (the viewer's half-Lambert camera-lit look), NOT the training
        chain: the paired score difference must compare like with like,
        otherwise the irreducible shading mismatch floods the delta and
        the geometry signal drowns in it. No resize shader -- the
        branch's crop window is applied at full camera resolution.
        """
        if not hasattr(self, "_dds_renderer"):
            self._dds_renderer = Renderer.basic(
                bg_color=torch.tensor(
                    self.config.shader.bg_color, device=self.device
                ),
                shading="half",
                device=self.device,
            )
        return self._dds_renderer

    def get_edit_renderer(self) -> Renderer:
        """Renderer for edit sources: half-Lambert chain with alpha intact.

        Unlike the DDS renderer, no background is composited in the shader:
        each edit constraint picks a background color that is absent from
        its own shaded subject (see :meth:`ImgUtils.background_color`), and
        that color is composited afterwards.
        """
        if not hasattr(self, "_edit_renderer"):
            self._edit_renderer = Renderer.basic(
                bg_color=torch.zeros(3, device=self.device),
                shading="half",
                background=False,
                device=self.device,
            )
        return self._edit_renderer

    def constraint_sds_loss(self, draws: int | None = None) -> Float[Tensor, ""]:
        """Paired-noise DDS loss over the 'image' constraints.

        For each draw, one 'image'-type constraint is sampled; its
        placed overlay image is the diffusion reference and the mesh
        is rendered at the constraint camera. Both are composited over
        the configured background color, cropped to the shared content
        window (union of the render's depth-coverage extent and the
        reference's alpha extent, plus 'loss.constraint_sds_border'
        pixels of margin), and passed to :meth:`DeepFloydGuidance.DDS`
        with the shared conditioning embedding
        (:meth:`constraint_cond_embed`).

        The (t, noise) draws come from a fixed pre-sampled bank
        ('loss.constraint_sds_bank', cycled) rather than fresh sampling
        per call: with subtle targets the paired signal is small, and
        per-step sampling noise buries it under gradient variance. The
        loss is averaged over 'loss.constraint_sds_draws' draws per
        call — treat it as a per-epoch regularizer with no
        accumulation-step compensation, like the other constraint-view
        losses.

        Returns:
            out: Scalar loss, averaged over the draws.

        Raises:
            ValueError: No diffusion guidance (before run) or no
                'image'-type constraints.
        """
        df = getattr(self, "_df", None)
        if df is None:
            raise ValueError(
                "Constraint DDS requires the diffusion guidance; it is "
                "only available during a run."
            )
        ids = list(select_constraints(self.constraints, IMAGE_TYPES).keys())
        if not ids:
            raise ValueError(
                "Constraint DDS requires 'image'-type constraints with "
                "images and views; none are loaded."
            )
        if draws is None:
            draws = int(self.config.loss.constraint_sds_draws)
        t_max = float(self.config.loss.constraint_sds_t_max)
        # Fixed draw bank: pre-sampled once (the noise lives in the
        # fixed-size 64x64 latent, so (t, eps) pairs are reusable across
        # every call and mesh state), cycled via a persistent cursor.
        if not hasattr(self, "_dds_bank"):
            bank_size = max(1, int(self.config.loss.constraint_sds_bank))
            hi = int(df.min_step + t_max * (df.max_step - df.min_step))
            self._dds_bank = [
                (
                    torch.randint(
                        df.min_step, max(hi, df.min_step + 1), [1], device=self.device
                    ),
                    torch.randn((1, 3, 64, 64), device=self.device),
                )
                for _ in range(bank_size)
            ]
            self._dds_cursor = 0
        losses = []
        for _ in range(draws):
            cid = ids[random.randrange(len(ids))]
            t, noise = self._dds_bank[self._dds_cursor % len(self._dds_bank)]
            self._dds_cursor += 1
            losses.append(self.constraint_sds_draw(cid, t, noise))
        return torch.stack(losses).mean()

    def constraint_sds_draw(
        self,
        cid: str,
        t: Float[Tensor, "1"],
        noise: Float[Tensor, "1 3 64 64"],
    ) -> Float[Tensor, ""]:
        """One paired-noise DDS draw against the constraint `cid`.

        Shared body of :meth:`constraint_sds_loss` (also usable for
        evaluation: call under no_grad with an explicit bank slot).
        """
        df = self._df
        border = int(self.config.loss.constraint_sds_border)
        bg = torch.tensor(
            self.config.shader.bg_color, device=self.device, dtype=torch.float32
        )
        view = self.constraints[cid].view
        camera = view.camera.copy().to(self.device)
        # Reference: the placed overlay composited over the training
        # background (rmbg'd constraints carry their subject in the
        # alpha channel, so only the subject remains). Overlays load
        # on their source device (typically CPU); everything below
        # runs on the script device.
        placed = view.overlay.image(camera.H, camera.W).to(self.device)  # (1, 4, H, W)
        alpha = placed[:, 3:4]
        ref_rgb = alpha * placed[:, :3] + (1 - alpha) * bg[None, :, None, None]
        # Render at the constraint camera (gradient flows through
        # this branch only); deterministic camera-aligned light so
        # the paired difference stays content-driven.
        data = self.model.deformed(camera)
        # Viewer-matching chain and light (the references were
        # captured with it): the paired difference is then mostly
        # geometry, not shading.
        # Reuse the light captured with the edit constraint when present:
        # the target was rendered with it, so keeping it removes a shading
        # mismatch from the paired score difference.
        if view.light is not None:
            light = view.light.to(self.device)
        else:
            light = LightSource.from_camera(
                camera, strength=torch.tensor(1.5, device=self.device)
            )
        render = self.get_dds_renderer()(data, camera, light)["render"]
        # Render content mask from the depth renderer (no grad): the
        # training render already composites its background away.
        with torch.no_grad():
            depth = self.get_depth_renderer()(data, camera, light)["depth"]
        ren_mask = (depth >= 0.0).float()  # (1, 1, H, W)
        # Shared content window: union of both extents (+border),
        # so both crops align in pixel space. The window is computed
        # at the camera resolution (masks live there); the training
        # renderer may resize its output (shader.resize), so the
        # render-side crop indices are scaled to its actual size.
        union = ((ren_mask[:, 0] + alpha[:, 0]) > 0.0).float()  # (1, H, W)
        window = torch.zeros_like(placed)
        window[:, 3] = union
        top, bottom, left, right = ImgUtils.crop_alpha_bounds(
            window, border=border
        )
        h, w = camera.H, camera.W
        r_h, r_w = render.shape[-2:]
        sl = (
            slice(None),
            slice(None),
            slice(round(top * r_h / h), r_h - round(bottom * r_h / h)),
            slice(round(left * r_w / w), r_w - round(right * r_w / w)),
        )
        ref_sl = (
            slice(None),
            slice(None),
            slice(top, h - bottom),
            slice(left, w - right),
        )
        render_crop = render[sl]
        ref_crop = ref_rgb[ref_sl]
        # The branches must match exactly for the paired score
        # difference; the reference is resampled to the (resized)
        # render branch's crop size.
        ref_crop = F.interpolate(
            ref_crop, size=render_crop.shape[-2:], mode="bilinear",
            align_corners=False,
        )
        embed = self.constraint_cond_embed(cid)
        return df.DDS(render_crop, ref_crop, embed, t=t, noise=noise)["loss_sds"]

    def hold_direction_weights(
        self, dirs: Float[Tensor, "N 3"]
    ) -> Float[Tensor, "N"]:
        """Hold multiplier over the view-direction sphere.

        A spherical-Gaussian basis is built over the loaded constraints'
        camera directions: 'hold' constraints are positive anchors
        (hold value 1) and every other constraint is a zero anchor
        (hold value 0) -- geometry stays pinned around the hold
        directions and stays free around the constraints that drive
        deformation. The per-direction multiplier is the normalized
        basis row summed over the hold columns ('norm' processing, a
        partition of unity), so it is ~1 at hold directions, ~0 at the
        other constraints' directions and smoothly interpolated
        between. Vertex queries use the direction from the model
        centroid toward the (source) vertex, the same convention as the
        anchor directions.

        Args:
            dirs: Unit query directions from the centroid, (N, 3).

        Returns:
            out: Hold multiplier per query direction, (N,), in [0, 1].
        """
        center = self.model.model.centroid
        hold_dirs, zero_dirs = [], []
        for cid, constraint in self.constraints.items():
            view = constraint.view
            camera = view.camera if view is not None else None
            if camera is None:
                continue
            d = camera.location.to(center.device) - center
            d = d / d.norm().clamp_min(1e-8)
            (hold_dirs if constraint.type == "hold" else zero_dirs).append(d)
        if not hold_dirs:
            raise ValueError("Hold weighting requires 'hold'-type constraints.")
        centroids = torch.stack(hold_dirs + zero_dirs, dim=0)  # (F, 3)
        n_hold = len(hold_dirs)
        loss_cfg = self.config.get("loss", None)
        overlap = loss_cfg.get("hold_overlap", None) if loss_cfg is not None else None
        if overlap is None:
            prompt_cfg = self.config.get("prompt", None)
            overlap = prompt_cfg.get("overlap", 0.75) if prompt_cfg is not None else 0.75
        basis = SphericalGaussianBasis(
            num_funcs=len(centroids),
            num_dims=1,
            batch_size=1,
            sigma_overlap=overlap,
            centroids=centroids,
            normalize=True,
        ).to(self.device)
        raw = basis._basis(dirs.to(basis.centroids.device))  # (N, F)
        raw = raw / raw.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return raw[:, :n_hold].sum(dim=-1)

    def hold_loss(self) -> Float[Tensor, ""]:
        """Zero-displacement loss over the regions of the 'hold'
        constraints.

        A hold constraint pins geometry: every base-mesh vertex whose
        projection falls inside the constraint's captured region (the
        overlay alpha mask when an overlay is attached, the whole
        frame otherwise) and that sits in front of the constraint
        camera must keep its source position — the squared displacement
        ``V_deformed - V_source`` is penalized there. With
        'loss.hold_visible_only', each vertex's penalty is weighted by
        its front-facing visibility (clamped normal-to-camera dot),
        so occluded/back-facing geometry that happens to project into
        the region is not held. With 'loss.hold_directional' (default
        on), the penalty is additionally multiplied by the
        spherical-Gaussian hold field over the constraint directions
        (:meth:`hold_direction_weights`): fully pinned around the hold
        constraints' directions, free around the other constraints'
        anchors, smooth in between.

        Selection uses source-mesh projections (detached); the gradient
        flows through the deformed positions only. The loss is a
        per-epoch regularizer over the fixed constraint set (no
        accumulation-step compensation), wired via ``loss.hold``.

        Returns:
            out: Scalar weighted mean squared displacement over all
                held vertices (0 when a hold constraint's region
                selects no vertices).
        """
        holds = select_constraints(self.constraints, HOLD_TYPES)
        if not holds:
            raise ValueError(
                "Hold loss requires 'hold'-type constraints with views; "
                "none are loaded."
            )
        visible_only = bool(self.config.loss.hold_visible_only)
        loss_cfg = self.config.get("loss", None)
        directional = (
            loss_cfg.get("hold_directional", True) if loss_cfg is not None else True
        )
        terms = []
        for cid, constraint in holds.items():
            view = constraint.view
            camera = view.camera if view is not None else None
            if camera is None:
                print(f"Skipping hold constraint {cid[:6]}: no view attached.")
                continue
            camera = camera.copy().to(self.device)
            data = self.model.deformed(camera)
            V_def = data.V  # (N, 3), gradient path
            V_src = self.model.model.V.detach()  # (N, 3)
            # Image-space selection: source-mesh projections inside the
            # captured region. Whole frame when no overlay is attached.
            if view.overlay is not None:
                placed = view.overlay.image(camera.H, camera.W)  # (1, 4, H, W)
                mask = placed[:, 0] > 0.5  # (1, H, W)
            else:
                mask = torch.ones(
                    (1, camera.H, camera.W), dtype=torch.bool, device=camera.device
                )
            uv = camera.project_w2i(V_src)  # (N, 2) pixels (u, v)
            u, v = uv[:, 0], uv[:, 1]
            in_bounds = (
                (u >= 0) & (u < camera.W) & (v >= 0) & (v < camera.H)
            )
            ui = u.long().clamp(0, camera.W - 1)
            vi = v.long().clamp(0, camera.H - 1)
            # The mask lives on the overlay's device (typically CPU);
            # move it to the projection's device for the gather.
            inside = in_bounds & mask[0].to(uv.device)[vi, ui]
            # Visibility: only vertices in front of the camera can be
            # meaningfully 'seen' by the capture.
            cam_pts = camera.project_w2c(V_src)
            inside &= cam_pts[:, 2] > 0
            if inside.sum() == 0:
                print(f"Skipping hold constraint {cid[:6]}: region selects no vertices.")
                continue
            if visible_only:
                # Continuous front-facing weight: clamped normal-to-camera
                # dot of the deformed surface.
                normals = data.vertex_normals_normalized  # (N, 3)
                to_cam = camera.location - V_def
                to_cam = to_cam / to_cam.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                weight = (normals * to_cam).sum(dim=-1).clamp(0.0, 1.0)
            else:
                weight = torch.ones_like(inside, dtype=V_def.dtype)
            # Directional hold field over the sphere: pinned around the
            # hold directions, free around the other constraints' anchor
            # directions (query directions run centroid -> source vertex).
            if directional:
                v_dirs = V_src - self.model.model.centroid
                v_dirs = v_dirs / v_dirs.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                weight = weight * self.hold_direction_weights(v_dirs)
            disp = V_def - V_src  # (N, 3)
            w = weight * inside.to(V_def.dtype)  # (N,)
            terms.append((disp**2).sum(dim=-1).mul(w).sum() / w.sum().clamp_min(1e-8))
        if not terms:
            # Differentiable zero through the deformation graph.
            camera = next(iter(holds.values())).view.camera.copy().to(self.device)
            return (self.model.deformed(camera).V * 0.0).sum()
        return torch.stack(terms).mean()

    def run(self):
        device = self.device
        config = self.config
        self._apply_profile()
        if config.path.run_dir is None:
            # CLI runs often omit the run dir; derive one so finish()
            # has somewhere to write the deformation, logs and config.
            from datetime import datetime

            run_dir = Path("outputs") / datetime.now().strftime("%Y%m%d_%H%M%S")
            config.path.run_dir = str(run_dir)
            print(f"No 'path.run_dir' set; artifacts will go to {run_dir}.")
        self.constraints = self.get_constraints()
        if self.constraints:
            print(f"Loaded {len(self.constraints)} constraint(s) for training.")
            # Must precede pruning/depth prep: the generated overlays are
            # what makes 'edit' constraints qualify for those losses.
            self.prepare_constraint_edits()
        self._prune_constraint_losses()
        def _phase_depth(p: dict) -> float:
            # Schedule phases may carry dotted keys ('loss.depth') or
            # nested dicts ({'loss': {'depth': ...}}) depending on how
            # they were built (CLI JSON wrapping nests them).
            v = p.get("loss.depth")
            if v is None and isinstance(p.get("loss"), Mapping):
                v = p["loss"].get("depth")
            return v or 0.0

        depth_enabled = config.loss.depth != 0.0 or any(
            _phase_depth(p) != 0 for p in (config.get("schedule") or [])
        )
        if self.constraints and depth_enabled:
            # DA v3 load/infer/unload happens inside this single call,
            # before training starts; nothing of it runs per epoch.
            # Schedule phases that enable the depth loss count too (the
            # base config may leave it at 0 until a phase).
            self.prepare_constraint_depths()
        df = DeepFloydGuidance(config.diffusion, device)
        seed = config.optim.seed
        if seed is not None:
            seed = int(seed)
            random.seed(seed)
            torch.manual_seed(seed)
            torch.backends.cudnn.deterministic = True
        self._radius_min = config.camera.radius_min
        self._radius_max = config.camera.radius_max
        if config.camera.orthographic and config.camera.ortho_scale is None:
            # Auto-fit: cover the source mesh bounding box (+25% margin
            # for deformation growth).
            V = self.model.model.V
            extent = (V.amax(0) - V.amin(0)).abs().max()
            self.config.camera.ortho_scale = float(extent) * 1.25
        self.model.train(
            model=config.optim.train_model,
            centroids=config.optim.train_centroids,
            sigmas=config.optim.train_sigmas,
            weights=config.optim.train_weights,
        )
        self.renderer = self.get_renderer()
        accum_steps = config.optim.accum_steps
        prompts, text_embeds, prompt_basis = self.get_text_embeds(df)
        # Kept for the live viewer's view-weights overlay (None without
        # view-dependent prompts) and for the constraint-DDS embedding
        # selection.
        self.viewset = text_embeds if isinstance(text_embeds, ViewPromptSet) else None
        # Full embeds kept for the flat-path DDS concept selection.
        self.text_embeds = text_embeds
        self.prompt_basis = prompt_basis
        self._df = df
        self._embed_batch = config.camera.views * (1 + config.camera.aug_views)
        batch_size = config.camera.views * (1 + config.camera.aug_views)
        optimizer = torch.optim.Adam(
            [*self.model.get_parameters()],
            lr=config.optim.lr,
        )
        phases = self._build_schedule()
        epoch = 0
        for phase_epochs, phase in phases:
            if phase is not None:
                self._enter_phase(optimizer, phase, epoch)
            for _ in range(phase_epochs):
                if self.abort_requested():
                    return
                optimizer.zero_grad()
                if config.camera.adapt_dist:
                    self._adapt_dist(epoch)
                cameras = self.camera_batch()
                loss_dict = self.epoch_update(
                    optimizer, cameras, df, text_embeds, prompt_basis, len(prompts)
                )
                loss_dict.update(self._smooth_hook(optimizer, epoch))
                self.log(epoch, loss_dict)
                self._checkpoint(epoch)
                self._render_hook(epoch)
                self._orbit_hook(epoch)
                epoch += 1

    def _orbit_hook(self, epoch: int) -> None:
        """Writes a short orbit video of the current model periodically.

        Every post.orbit_every epochs, post.orbit_frames frames of the
        in-memory deformed model (no reload) are rendered from a
        front-starting orbit and written to the run dir's orbits/
        subfolder. Unlike the finish() orbit, statics are skipped —
        this is a progress artifact, not a deliverable.

        Args:
            epoch: Index of the epoch that just completed.
        """
        every = self.config.post.orbit_every
        if not every or every <= 0 or epoch % every != 0:
            return
        run_dir = self.config.path.run_dir
        if run_dir is None:
            return
        out_dir = Path(run_dir) / "orbits"
        out_dir.mkdir(exist_ok=True, parents=True)
        frames = int(self.config.post.orbit_frames)
        camera = self._snapshot_camera()
        Q_step = Quaternion.from_axis_angle(
            CameraCoordinates._up.to(camera.device),
            torch.tensor(2 * torch.pi / frames, device=camera.device),
        )

        def orbit_frames():
            for _ in range(frames):
                light = self._snapshot_light(camera)
                rgb = self._snapshot_renderer().render(
                    self.model.deformed(camera), camera, light
                )["render"][:, :3]
                yield Splimage(rgb)
                camera.co.Q *= Q_step

        with torch.no_grad():
            write_video(
                orbit_frames(),
                out_dir / f"orbit_e{epoch:05d}.mp4",
                fps=30,
            )

    def _snapshot_renderer(self) -> Renderer:
        """Lazily created shared renderer for snapshot/orbit artifacts."""
        if not hasattr(self, "__snapshot_renderer"):
            self.__snapshot_renderer = Renderer.basic(
                bg_color=torch.ones(3, device=self.device), device=self.device
            )
        return self.__snapshot_renderer

    def _snapshot_camera(self, azimuth: float = 0.0) -> Camera:
        """Fixed diagnostic camera at an orbit azimuth (0 = front).

        Args:
            azimuth: Orbit azimuth in radians about the world-up axis
            (empirically +pi/2 puts the camera at -X).

        Returns:
            out: 384x384 camera at ``self._radius_max`` with the
            configured orthographic settings.
        """
        co = CameraCoordinates(
            Q=Quaternion.from_axis_angle(
                CameraCoordinates._up.to(self.device),
                torch.tensor(azimuth, device=self.device),
            ),
            radius=self._radius_max,
        )
        return Camera(
            H=384,
            W=384,
            F=60,
            co=co,
            orthographic=self.config.camera.orthographic,
            ortho_scale=self.config.camera.ortho_scale or 1.5,
        ).to(self.device)

    def _snapshot_light(self, camera: Camera) -> LightSource:
        """Camera-aligned diagnostic light for snapshot/orbit artifacts."""
        return LightSource.from_camera(
            camera, strength=torch.tensor(1.5, device=self.device)
        )

    _snapshot_cameras: ClassVar[dict[str, float]] = {
        # Camera azimuths about CameraCoordinates._up applied to the
        # default camera (sits at -Z): empirically +pi/2 puts the camera
        # at -X and -pi/2 at +X. Named after the canonical view each
        # camera corresponds to (the full 8-view orbit ring).
        "front": 0.0,
        "frontDiag": -torch.pi / 4,
        "side": -torch.pi / 2,
        "backDiag": 5 * torch.pi / 4,
        "back": torch.pi,
        "backDiagL": 3 * torch.pi / 4,
        "sideL": torch.pi / 2,
        "frontDiagL": torch.pi / 4,
    }

    def _render_hook(self, epoch: int) -> None:
        """Renders fixed snapshot cameras every post.render_every epochs.

        One image per camera into the run dir's renders/ subfolder, so
        long runs can be judged (and stopped) mid-training instead of
        reading the diffusion loss as a proxy. The deformation is
        evaluated per camera, so the snapshots show the per-view geometry
        directly; with two concepts on opposite flank anchors, the
        side/sideL pair is the differentiation signal.

        Args:
            epoch: Index of the epoch that just completed.
        """
        every = self.config.post.render_every
        if not every or every <= 0 or epoch % every != 0:
            return
        run_dir = self.config.path.run_dir
        if run_dir is None:
            return
        out_dir = Path(run_dir) / "renders"
        out_dir.mkdir(exist_ok=True, parents=True)
        renderer = self._snapshot_renderer()
        with torch.no_grad():
            for name, angle in self._snapshot_cameras.items():
                cam = self._snapshot_camera(angle)
                light = self._snapshot_light(cam)
                rgb = renderer.render(self.model.deformed(cam), cam, light)[
                    "render"
                ][:, :3]
                Splimage(rgb).save(out_dir / f"e{epoch:04d}_{name}.png")

    def _checkpoint(self, epoch: int) -> None:
        """Periodically saves the deformation checkpoint mid-run.

        Every 'post.checkpoint_every' epochs the deformation (and logs,
        when 'log.save') is written atomically into the run dir, so an
        interrupted run keeps its progress. The final checkpoint written
        by :meth:`finish` supersedes this one.

        Args:
            epoch: Index of the epoch that just completed.
        """
        every = self.config.post.checkpoint_every
        if not every or every <= 0 or (epoch + 1) % every != 0:
            return
        run_dir = self.config.path.run_dir
        if run_dir is None:
            return
        run_dir = Path(run_dir)
        run_dir.mkdir(exist_ok=True, parents=True)
        file = run_dir / "deformation.vd3d"
        tmp = file.with_suffix(".vd3d.tmp")
        self.model.save(tmp)
        tmp.replace(file)
        if self.config.log.save and hasattr(self, "_logs"):
            Config(self._logs).save(run_dir / "logs.yaml")
        logger.info(f"Checkpointed deformation at epoch {epoch} -> {file}")

    def _build_schedule(self) -> list[tuple[int, dict[str, any] | None]]:
        """Resolves the phase schedule into (epochs, overrides) pairs.

        An empty 'schedule' config yields the single implicit phase of
        'optim.epochs' epochs without overrides, matching the unscheduled
        behavior. Otherwise each phase contributes its 'epochs' count (all
        counts must be positive, summing to the effective total) together
        with its override dict (minus 'epochs'), and 'optim.epochs' is set
        to the total so saved configs record the true run length.
        """
        schedule = self.config.get("schedule") or []
        if not schedule:
            return [(int(self.config.optim.epochs), None)]
        phases: list[tuple[int, dict[str, any]]] = []
        for phase in schedule:
            phase = dict(phase)  # do not mutate the config's dict entries
            epochs = int(phase.pop("epochs", 0))
            if epochs <= 0:
                raise ValueError(f"Schedule phase expects a positive 'epochs': {phase}")
            phases.append((epochs, phase))
        self.config.optim.epochs = sum(n for n, _ in phases)
        return phases

    def _enter_phase(
        self, optimizer: torch.optim.Optimizer, phase: dict[str, any], epoch: int
    ) -> None:
        """Switches to a training phase at an epoch boundary.

        Applies the named shading profile first ('profile' is popped; its
        managed shader/lighting values are set, overriding the currently
        merged ones), then merges the remaining dotted-key overrides at full
        strength. 'optim.lr' propagates to the optimizer parameter groups
        (Adam is constructed once for the whole run). The renderer is
        rebuilt so the shader chain picks up the new shading mode.
        """
        profile = phase.pop("profile", None)
        if profile is not None and profile != getattr(self, "_current_profile", None):
            if profile != "none":
                if profile not in self._shading_profiles:
                    raise ValueError(f"Shading profile '{profile}' is invalid.")
                for section, values in self._shading_profiles[profile].items():
                    self.config[section].update(values)
                # Rebuild only on an actual profile change: frequent phase
                # alternation would otherwise recreate the nvdiffrast
                # context hundreds of times.
                self.renderer = self.get_renderer()
            self._current_profile = profile
        self.config.update(phase)
        # Phase overrides may re-enable constraint-view losses whose
        # qualifying constraint set is empty; prune again on the merged
        # config so a phase cannot crash the run.
        self._prune_constraint_losses()
        # LR may arrive nested (Dict wrapping splits dotted keys) or dotted.
        lr = phase.get("optim.lr")
        if lr is None and isinstance(phase.get("optim"), Mapping):
            lr = phase["optim"].get("lr")
        if lr is not None:
            for group in optimizer.param_groups:
                group["lr"] = lr
        if profile is not None or phase:
            self.renderer = self.get_renderer()
        logged: dict[str, any] = {"phase_profile": profile}
        logged.update({f"phase:{key}": value for key, value in phase.items()})
        self.log(epoch, logged)

    def epoch_update(
        self,
        optimizer: torch.optim.Optimizer,
        cameras: list[tuple[Camera, Camera]],
        df: DeepFloydGuidance,
        text_embeds,
        prompt_basis: SphericalGaussianBasis | None,
        num_prompts: int,
    ) -> dict[str, any]:
        """Performs one epoch's parameter update with the configured mode.

        Dispatches on `optim.step_mode`. The optimizer gradients must be
        zeroed before the call (one `zero_grad` per epoch for both modes).

        Args:
            optimizer: Adam instance over the model parameters.
            cameras: Camera pairs (render, deformation) of this epoch.
            df: Diffusion guidance.
            text_embeds: Pre-encoded prompt text embeddings.
            prompt_basis: The BSD prompt basis (None for 'sds' loss).
            num_prompts: Number of concept prompts.

        Returns:
            out: Loss dict for logging.
        """
        mode = self.config.optim.step_mode
        if mode == "accum":
            return self._epoch_accum(
                optimizer, cameras, df, text_embeds, prompt_basis, num_prompts
            )
        elif mode == "meshup":
            return self._epoch_meshup(
                optimizer, cameras, df, text_embeds, prompt_basis, num_prompts
            )
        raise ValueError(f"Step mode '{mode}' is invalid.")

    def _epoch_accum(
        self,
        optimizer: torch.optim.Optimizer,
        cameras: list[tuple[Camera, Camera]],
        df: DeepFloydGuidance,
        text_embeds,
        prompt_basis: SphericalGaussianBasis | None,
        num_prompts: int,
    ) -> dict[str, any]:
        """Our epoch update: mean over accum_steps, one optimizer step.

        Renders and re-noises fresh at every accumulation step; all
        gradients are evaluated at the current parameters and the diffusion
        loss is divided by accum_steps so the accumulated diffusion
        gradient is the mean over the accumulation draws. Regularizers are
        applied once, against the batch-mean diffusion gradient, and a
        single `optimizer.step()` completes the epoch.

        Args:
            optimizer: Adam instance over the model parameters.
            cameras: Camera pairs (render, deformation) of this epoch.
            df: Diffusion guidance.
            text_embeds: Pre-encoded prompt text embeddings.
            prompt_basis: The BSD prompt basis (None for 'sds' loss).
            num_prompts: Number of concept prompts.

        Returns:
            out: Loss dict for logging.
        """
        accum_steps = self.config.optim.accum_steps
        loss_dict = {}
        epoch_loss = 0.0
        for _ in range(accum_steps):
            reconstruction_loss = (
                self.diffusion_loss(cameras, df, text_embeds, prompt_basis, num_prompts)
                * self.config.loss.diffusion
            ) / accum_steps
            reconstruction_loss.backward()
            epoch_loss += reconstruction_loss.item()
        loss_dict["reconstruction_loss"] = epoch_loss
        self._apply_regularizers(cameras, loss_dict)
        self._clip_grads()
        optimizer.step()
        return loss_dict

    def _epoch_meshup(
        self,
        optimizer: torch.optim.Optimizer,
        cameras: list[tuple[Camera, Camera]],
        df: DeepFloydGuidance,
        text_embeds,
        prompt_basis: SphericalGaussianBasis | None,
        num_prompts: int,
    ) -> dict[str, any]:
        """MeshUp's epoch update: step inside the accumulation loop.

        Replicates the stepping pattern of MeshUp's `loop.py`: the render
        batch is computed once per epoch and reused (with `retain_graph`)
        across the accumulation iterations, the diffusion loss is applied
        at full weight (no 1/accum_steps normalization), regularizers are
        recomputed and backward-ed inside the loop, and `optimizer.step()`
        runs after every backward — two smaller steps per epoch whose
        second one contains the leftover gradients of the first (there is
        no zero_grad between the steps).

        Args:
            optimizer: Adam instance over the model parameters.
            cameras: Camera pairs (render, deformation) of this epoch.
            df: Diffusion guidance.
            text_embeds: Pre-encoded prompt text embeddings.
            prompt_basis: The BSD prompt basis (None for 'sds' loss).
            num_prompts: Number of concept prompts.

        Returns:
            out: Loss dict for logging.
        """
        accum_steps = self.config.optim.accum_steps
        loss_dict = {}
        epoch_loss = 0.0
        renders = self.get_training_renders(cameras)
        for _ in range(accum_steps):
            reconstruction_loss = (
                self.diffusion_step(
                    renders, cameras, df, text_embeds, prompt_basis, num_prompts
                )
                * self.config.loss.diffusion
            )
            # Retain: the next accumulation step backwards through the
            # same (render-time) graph — the stale-graph behavior of the
            # original loop.
            reconstruction_loss.backward(retain_graph=True)
            epoch_loss += reconstruction_loss.item()
            self._apply_regularizers(cameras, loss_dict)
            self._clip_grads()
            optimizer.step()
        loss_dict["reconstruction_loss"] = epoch_loss
        return loss_dict

    def _regularizer_losses(
        self, cameras: list[tuple[Camera, Camera]], accum_steps: int
    ) -> dict[str, tuple[torch.Tensor, float]]:
        """Builds the configured regularizer losses with their weights.

        Args:
            cameras: Camera pairs (render, deformation) of this epoch
                (needed for the composed-jacobian loss).
            accum_steps: Accumulation steps, used by the accum_steps-
                compensated regularizers.

        Returns:
            out: Map from log name (without '_loss' suffix) to
                (unweighted loss tensor, weight) pairs, in application
                order.
        """
        cfg = self.config
        regs: dict[str, tuple[torch.Tensor, float]] = {}
        if cfg.loss.jacobian != 0.0:
            # num_funcs compensates the basis-mean dilution of the
            # weight-space reg (per composed jacobian entry the realized
            # balance is loss.jacobian : diffusion). No accum_steps
            # scaling: the diffusion gradient is already a batch mean.
            regs["jacobian"] = (
                self.jacobian_loss(),
                cfg.loss.jacobian * cfg.deformation.num_funcs,
            )
        if cfg.loss.composed_jacobian != 0.0:
            # No num_funcs/accum_steps compensation: the mean is taken
            # over composed per-view jacobian entries and over the view
            # batch, matching the batch-mean diffusion gradient, so the
            # nominal weight is directly comparable to the per-entry
            # identity pull of a plain jacobian field.
            regs["composed_jacobian"] = (
                self.composed_jacobian_loss(cameras),
                cfg.loss.composed_jacobian,
            )
        if cfg.loss.view_dependence != 0.0:
            regs["view_dependence"] = (
                self.view_dependence_loss(),
                cfg.loss.view_dependence * accum_steps,
            )
        if cfg.loss.laplacian != 0.0:
            if cfg.loss.laplacian_mode == "deformed":
                regs["laplacian"] = (
                    self.deformed_laplacian_loss(),
                    cfg.loss.laplacian * accum_steps,
                )
            elif cfg.loss.laplacian_mode == "functions":
                regs["laplacian"] = (
                    self.laplacian_loss(),
                    cfg.loss.laplacian * accum_steps,
                )
            else:
                raise ValueError(
                    f"Laplacian mode '{cfg.loss.laplacian_mode}' is invalid."
                )
        if cfg.loss.volume != 0.0:
            regs["volume"] = (
                self.volume_loss(),
                cfg.loss.volume * accum_steps,
            )
        # Constraint-view steps: evaluated once per epoch on the fixed
        # constraint set, so no accumulation-step compensation.
        if cfg.loss.silhouette != 0.0:
            regs["silhouette"] = (self.silhouette_loss(), cfg.loss.silhouette)
        if cfg.loss.constraint_rgb != 0.0:
            regs["constraint_rgb"] = (
                self.constraint_rgb_loss(),
                cfg.loss.constraint_rgb,
            )
        if cfg.loss.depth != 0.0:
            regs["depth"] = (self.depth_loss(), cfg.loss.depth)
        if cfg.loss.constraint_sds != 0.0:
            regs["constraint_sds"] = (
                self.constraint_sds_loss(),
                cfg.loss.constraint_sds,
            )
        if cfg.loss.hold != 0.0:
            regs["hold"] = (self.hold_loss(), cfg.loss.hold)
        return regs

    def _clip_grads(self) -> None:
        clip = self.config.optim.get("grad_clip", None)
        if clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model.get_parameters(), float(clip))

    def _apply_regularizers(
        self, cameras: list[tuple[Camera, Camera]], loss_dict: dict[str, any]
    ):
        """Backwards the configured regularizer losses and logs them.

        Args:
            cameras: Camera pairs (render, deformation) of this epoch.
            loss_dict: Log dict; regularizer entries are appended as
                '<name>_loss'.
        """
        for name, (loss, weight) in self._regularizer_losses(
            cameras, self.config.optim.accum_steps
        ).items():
            weighted = loss * weight
            if not weighted.requires_grad:
                # E.g. a depth loss with no rendered geometry returns a
                # detached zero. There is nothing to update this epoch.
                print(f"Skipping non-differentiable regularizer '{name}'.")
                loss_dict[f"{name}_loss"] = weighted.item()
                continue
            weighted.backward()
            loss_dict[f"{name}_loss"] = weighted.item()

    def get_constraint_prompts(self) -> tuple[list[str], list[list[float]]]:
        """Prompts and their anchors from the loaded constraints.

        Constraints always carry views, so every prompt-bearing
        constraint has an anchor: the (prompt, anchor) lists are
        aligned, one entry per prompt-bearing constraint. Constraints
        without a prompt are simply not taken into account.

        Returns:
            out: (prompts, anchors) with one normalized (3,) anchor per
                prompt.
        """
        prompt_map = prompts_from_constraints(
            # 'hold' constraints are geometric pins; their text is a
            # label, not a concept prompt.
            select_constraints(self.constraints, PROMPT_TYPES)
        )
        anchor_map = anchors_from_constraints(
            self.constraints, self.model.model.centroid
        )
        prompts = list(prompt_map.values())
        anchors = [[float(v) for v in anchor_map[cid].tolist()] for cid in prompt_map]
        return prompts, anchors

    def get_prompt_concepts(self) -> tuple[list[str], list[list[float]]]:
        """Resolves the concept prompts and anchors for this run.

        The single prompt/anchor source shared by the flat and the
        view-dependent paths: loaded constraints win over the config
        (each prompt-bearing constraint carries its own view, so its
        anchor is derived from the actual camera), and the config's
        'prompt.text'/'prompt.anchors' serve as the fallback. String
        prompts count as one concept (len() would count characters).

        Returns:
            out: (concepts, anchors), one (x, y, z) anchor per concept.
        """
        if self.constraints:
            prompts, anchors = self.get_constraint_prompts()
            if prompts:
                print(
                    "Deriving prompt(s)/anchor(s) from the loaded constraints; "
                    "config prompt text/anchors are ignored."
                )
                return prompts, anchors
            print(
                "Loaded constraint(s) carry no prompt; falling back to the "
                "config prompt text/anchors."
            )
        txt = self.config.prompt.text
        concepts = list(txt) if isinstance(txt, list) else [txt]
        return concepts, self.config.prompt.anchors

    def _extra_suffix(self) -> str:
        """Renders prompt.extra into the suffix appended to every prompt."""
        extra = self.config.prompt.extra
        if isinstance(extra, str):
            # CLI overrides arrive as strings; lists survive the JSON
            # parse path.
            extra = [extra.strip()] if extra.strip() else []
        return ", " + ", ".join(str(e) for e in extra) if len(extra) > 0 else ""

    def _prompt_basis(
        self, num_text: int, anchors: list[list[float]] | None = None
    ) -> SphericalGaussianBasis:
        """BSD concept basis: one spherical Gaussian per concept prompt.

        Centers each Gaussian on its prompt anchor (the resolved
        'prompt.anchors', or the anchors derived from loaded
        constraints) and normalizes to a partition of unity.

        Args:
            num_text: Number of concept prompts to cover.
            anchors: Anchor directions, one (x, y, z) per concept;
                None reads 'prompt.anchors' from the config.

        Returns:
            out: Basis with one function per concept prompt.

        Raises:
            ValueError: Anchor count does not match the prompt count.
        """
        cfg = self.config.prompt
        if anchors is None:
            anchors = cfg.anchors
        centroids = torch.tensor(anchors, dtype=torch.float32)
        # A single anchor direction is commonly written flat ([x, y, z]);
        # normalize to the (N, 3) convention.
        if centroids.ndim == 1:
            centroids = centroids[None]
        if centroids.shape[0] != num_text:
            raise ValueError(
                f"{centroids.shape[0]} anchor(s) resolved but the prompt "
                f"text encodes {num_text} concept prompt(s); provide one "
                "(x, y, z) anchor per prompt, e.g. [[0.0, 1.0, 0.0]] for "
                "a single prompt."
            )
        return SphericalGaussianBasis(
            num_funcs=num_text,
            num_dims=1,
            batch_size=1,
            sigma_overlap=cfg.overlap,
            centroids=centroids,
            normalize=True,
        ).to(self.device)

    def get_text_embeds(
        self, df: DeepFloydGuidance
    ) -> tuple[list[str], Float[Tensor, "..."] | ViewPromptSet, SphericalGaussianBasis | None]:
        cfg = self.config
        concepts, anchors = self.get_prompt_concepts()
        if cfg.prompt.view_dependent:
            return self.get_view_text_embeds(df, concepts, anchors)
        views = cfg.camera.views
        aug_views = cfg.camera.aug_views
        batch_size = views * (1 + aug_views)
        extra_suffix = self._extra_suffix()
        # MeshUp convention: the last prompt is kept raw (no rendering
        # suffix); extras still apply to every prompt.
        prompts = [
            p + ", a 3d rendering" + extra_suffix
            if i != len(concepts) - 1
            else p + extra_suffix
            for i, p in enumerate(concepts)
        ]
        if cfg.diffusion.loss == "bsd":
            basis = self._prompt_basis(len(concepts), anchors)
            # Base prompt branch sits after the concept prompts and before
            # the empty uncond branch, so branch order matches the basis
            # columns plus the appended base weight.
            if cfg.prompt.base is not None:
                prompts.append(cfg.prompt.base + ", a 3d rendering" + extra_suffix)
            prompts.append("")
        else:
            basis = None
        if cfg.prompt.negative is None:
            # encode_prompt fills uncond tokens with [""] * batch internally.
            negative_prompt = None
        else:
            # encode_prompt requires the negative list to match the prompt
            # list length (each text is repeated batch_size times there);
            # encode_text_2 slices the embeds back down to batch_size.
            negative_prompt = [cfg.prompt.negative] * (
                len(prompts) * batch_size
            )  # (L * batch_size,)
        text_embeds = df.encode_text_2(
            prompts,
            negative_prompt=negative_prompt,
            batch_size=batch_size,
        )
        return prompts, text_embeds, basis

    def get_view_text_embeds(
        self,
        df: DeepFloydGuidance,
        concepts: list[str],
        anchors: list[list[float]] | None = None,
    ) -> tuple[list[str], ViewPromptSet, SphericalGaussianBasis | None]:
        """Encodes the canonical-view prompt variants once at startup.

        Every concept prompt is expanded into one variant per configured
        canonical view ("{prompt}, {view} view"), plus the static branches
        (optional base prompt, BSD blank branch) that do not vary with the
        view. Static branches keep their fixed embeddings; each concept
        branch's embedding is later composited per render from its view
        sub-prompts weighted by (anchor alpha x view weight).

        The concepts and anchors come from the unified source
        (:meth:`get_prompt_concepts`), so constraint-derived prompts get
        the same view-dependent conditioning as config prompts.

        Args:
            df: Diffusion guidance (used only for encoding here).
            concepts: Undecorated concept prompt texts.
            anchors: Resolved concept anchors (one (x, y, z) per
                concept); None reads 'prompt.anchors' from the config.

        Returns:
            out: (prompts, viewset, basis); prompts mirrors the flat path
            (decorated concepts, then the static branch texts) so
            num_prompts bookkeeping stays identical.
        """
        cfg = self.config
        prompt_cfg = cfg.prompt
        views = list(prompt_cfg.views)
        extra_suffix = self._extra_suffix()
        variant_texts = []
        for i, p in enumerate(concepts):
            # MeshUp's last-prompt-raw rule only makes sense when the last
            # concept is a distinct prompt; for duplicated-identical
            # prompts it would give the two object halves different render
            # suffixes, so all variants get the suffix there.
            distinct = len(set(concepts)) > 1
            render_suffix = (
                ", a 3d rendering"
                if (distinct or i != len(concepts) - 1)
                else ""
            )
            variant_texts += [
                f"{p}, {view_qualifier(v)}" + render_suffix + extra_suffix
                for v in views
            ]
        static_texts = []
        if cfg.diffusion.loss == "bsd":
            # Static branches only exist in the BSD branch layout (same
            # guard as the flat path: SDS ignores base/blank branches).
            if prompt_cfg.base is not None:
                static_texts.append(
                    prompt_cfg.base + ", a 3d rendering" + extra_suffix
                )
            static_texts.append("")
        basis = (
            self._prompt_basis(len(concepts), anchors)
            if cfg.diffusion.loss == "bsd"
            else None
        )
        negative_prompt = (
            # One negative entry per encoded text (batch_size=1 below).
            [prompt_cfg.negative] * (len(variant_texts) + len(static_texts))
            if prompt_cfg.negative is not None
            else None
        )
        overlap = (
            prompt_cfg.view_overlap
            if prompt_cfg.view_overlap is not None
            else prompt_cfg.overlap
        )
        viewset = ViewPromptSet.build(
            df,
            variant_texts,
            static_texts,
            views,
            negative_prompt=negative_prompt,
            mode=prompt_cfg.view_mode,
            sigma_overlap=overlap,
        )
        logger.info(
            "Encoded view-dependent prompt cache: "
            f"{len(concepts)} concept(s) x {len(views)} view(s) "
            f"({viewset.embeds.shape[2]}x{viewset.embeds.shape[3]} each), "
            f"mode '{viewset.mode}'."
        )
        prompts = concepts + static_texts
        return prompts, viewset, basis

    def _viewer_overlay(self) -> Callable[[Camera], str | None] | None:
        """Live canonical-view weights for the viewer's current camera.

        Draws the view-prompt weights ("view prompts (mix): front 0.79
        side 0.11 ...") onto the viewer frame while view-dependent
        prompts are active; None before the cache is built or when
        disabled, which draws nothing.
        """
        def overlay(camera: Camera) -> str | None:
            viewset = getattr(self, "viewset", None)
            if viewset is None:
                return None
            with torch.no_grad():
                center = self.model.model.centroid
                dirs = camera.location - center
                weights = viewset.view_weights(dirs)[0]
            return format_view_weights(weights, viewset.views, viewset.mode)

        return overlay

    def view_directions(
        self, cameras: list[tuple[Camera, Camera]]
    ) -> Float[Tensor, "B 3"]:
        """Unit camera-position directions from the mesh centroid.

        One direction per render camera, pointing from the object center
        toward the camera — the same frame as CANONICAL_VIEWS (validated
        on the cow model: face-on view is -Z, dorsal/top view -Y).

        Args:
            cameras: Camera pairs (render, deformation) of this epoch.

        Returns:
            out: Unit directions for the render cameras.
        """
        center = self.model.model.centroid
        dirs = torch.stack([rc.location for rc, _ in cameras], dim=0) - center
        return dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    def get_prompt_basis(
        self, basis_func: SphericalGaussianBasis, deltas: Float[Tensor, "N 3"]
    ) -> Float[Tensor, "M N"]:
        cfg = self.config.prompt
        proc = cfg.basis_proc
        basis = basis_func._basis(deltas)
        if proc == "norm":
            basis = basis / basis.sum(dim=-1, keepdim=True)
        elif proc == "square":
            basis = basis**2
            basis = basis / basis.sum(dim=-1, keepdim=True)
        elif proc == "max":
            processed = torch.zeros_like(basis)
            # Advanced indexing over dim 0 would zero out entire rows:
            # scatter one column index per row explicitly.
            arange = torch.arange(basis.shape[0], device=basis.device)
            processed[arange, basis.argmax(dim=-1)] = 1.0
            basis = processed
        else:
            raise ValueError(f"Basis processign option '{proc}' is invalid.")

        if cfg.base is not None:
            # Append the constant base branch weight, then rescale the
            # blend weights so they sum to 1 per view.
            device = deltas.device
            base = torch.full(
                (basis.shape[0], 1),
                float(cfg.base_branch_weight),
                dtype=basis.dtype,
                device=device,
            )
            basis = torch.cat([basis, base], dim=-1)
            basis = basis / basis.sum(dim=-1, keepdim=True)

        return basis

    def diffusion_loss(
        self,
        cameras: list[tuple[Camera, Camera]],
        df: DeepFloydGuidance,
        text_embeds,
        alpha_basis: SphericalGaussianBasis | None,
        num_prompts: int,
    ) -> Float[Tensor, ""]:
        renders = self.get_training_renders(cameras)
        return self.diffusion_step(
            renders, cameras, df, text_embeds, alpha_basis, num_prompts
        )

    def diffusion_step(
        self,
        renders: Float[Tensor, "B 3 H W"],
        cameras: list[tuple[Camera, Camera]],
        df: DeepFloydGuidance,
        text_embeds,
        alpha_basis: SphericalGaussianBasis | None,
        num_prompts: int,
    ) -> Float[Tensor, ""]:
        """Evaluates the configured diffusion loss on a render batch.

        Re-noises and re-runs the UNet at every call (fresh timesteps and
        noise per invocation); `renders` may be a recomputed or a reused
        render batch, depending on the step mode.

        Args:
            renders: Render batch (B, 3, H, W), kept differentiable.
            cameras: Camera pairs (render, deformation) the renders belong
                to; deformation cameras provide the view deltas.
            df: Diffusion guidance.
            text_embeds: Pre-encoded prompt text embeddings.
            alpha_basis: The BSD prompt basis (None for 'sds' loss).
            num_prompts: Number of concept prompts.

        Returns:
            out: Diffusion loss ('loss_sds').
        """
        cfg = self.config.diffusion
        prompt_cfg = self.config.prompt
        if cfg.loss == "sds":
            if isinstance(text_embeds, ViewPromptSet):
                dirs = self.view_directions(cameras)
                with torch.no_grad():
                    if prompt_cfg.perpneg:
                        pos, neg = text_embeds.perpneg_plan(
                            dirs,
                            prompt_cfg.perpneg_weighting,
                            prompt_cfg.perpneg_scale,
                        )
                if prompt_cfg.perpneg:
                    if prompt_cfg.perpneg_mode == "score":
                        # Branch embeddings are constants; compute them
                        # outside no_grad so the UNet loss call below sees
                        # the differentiable renders (the combination math
                        # itself runs under no_grad inside).
                        branches = text_embeds.branch_embeds(dirs)
                        rt = df.PerpNegSDS(
                            renders,
                            branches,
                            text_embeds.uncond,
                            pos,
                            neg,
                        )
                    else:
                        with torch.no_grad():
                            composite = text_embeds.perpneg_embeds(
                                dirs,
                                weighting=prompt_cfg.perpneg_weighting,
                                scale=prompt_cfg.perpneg_scale,
                            )
                            uncond = text_embeds.uncond[None].expand(
                                composite.shape[0], -1, -1
                            )
                            embeds = torch.cat([composite, uncond], dim=0)
                        rt = df.SDS(renders, embeds, controller=None)
                else:
                    with torch.no_grad():
                        text_embeds = text_embeds.sds_embeds(dirs)
                    rt = df.SDS(renders, text_embeds, controller=None)
            else:
                if prompt_cfg.perpneg:
                    raise ValueError(
                        "prompt.perpneg requires view-dependent prompts "
                        "(prompt.view_dependent: true)."
                    )
                rt = df.SDS(renders, text_embeds, controller=None)
        else:
            with torch.no_grad():
                deltas = self.model.model.centroid - torch.stack(
                    [dc.location for rc, dc in cameras], dim=0
                )
                attn_alphas = self.get_prompt_basis(alpha_basis, deltas)
                if isinstance(text_embeds, ViewPromptSet):
                    # Concept branches get per-view composite embeddings;
                    # static branches (base, blank) keep fixed embeddings.
                    if prompt_cfg.perpneg:
                        if prompt_cfg.perpneg_mode != "embed":
                            raise ValueError(
                                "Perp-Neg 'score' mode requires the 'sds' "
                                "diffusion loss; use perpneg_mode 'embed' "
                                "with 'bsd'."
                            )
                        branches = text_embeds.bsd_perpneg_branches(
                            self.view_directions(cameras),
                            weighting=prompt_cfg.perpneg_weighting,
                            scale=prompt_cfg.perpneg_scale,
                        )
                    else:
                        branches = None
                    text_embeds = text_embeds.bsd_embeds(
                        self.view_directions(cameras),
                        attn_alphas,
                        alpha_basis.num_funcs,
                        branches=branches,
                    )
            assert renders.shape[0] * (num_prompts + 1) == text_embeds.shape[0], (
                f"render batch {renders.shape[0]} x {num_prompts + 1} branches "
                f"!= embed rows {text_embeds.shape[0]}"
            )
            rt = df.ActvnReplace(
                torch.cat([renders] * (num_prompts + 1), dim=0),
                text_embeds,
                prompt_num=num_prompts,
                controller=None,
                attn_ctrl_alphas=attn_alphas.tolist(),
            )
        return rt["loss_sds"]

    def get_training_renders(
        self, cameras: list[tuple[Camera, Camera]]
    ) -> Float[Tensor, "B 3 H W"]:
        cfg = self.config
        renders = []
        for i, (render_cam, deform_cam) in enumerate(cameras):
            light = self.randomized_light(render_cam)
            render = self.renderer(self.model.deformed(deform_cam), render_cam, light)[
                "render"
            ]
            renders.append(render)
        return torch.cat(renders, dim=0)

    def random_cam(self) -> Camera:
        cfg = self.config.camera
        radius = (
            random.random() * (self._radius_max - self._radius_min) + self._radius_min
        )
        F = random.random() * (cfg.F_max - cfg.F_min) + cfg.F_min
        if cfg.view_source == "random":
            return Camera.random_rot(
                H=cfg.H,
                W=cfg.W,
                F=F,
                Zn=cfg.Zn,
                Zf=cfg.Zf,
                radius=radius,
                point_upwards=cfg.point_upwards,
            ).to(self.device)
        if cfg.view_source == "random":
            return Camera.random_rot(
                H=cfg.H,
                W=cfg.W,
                F=F,
                Zn=cfg.Zn,
                Zf=cfg.Zf,
                radius=radius,
                point_upwards=cfg.point_upwards,
            ).to(self.device)
        elif cfg.view_source == "orbit":
            # With a deform_range, sample only inside the gate so the SDS
            # gradients act where the deformation is allowed; the orbit
            # angle is the negated camera-position azimuth (empirical
            # mapping: orbit angle +pi/2 puts the camera at -X).
            dr = getattr(self.model, "deform_range", None)
            if dr is None:
                angle = torch.rand((), device=self.device) * 2 * torch.pi
            elif torch.is_tensor(dr) or isinstance(dr, (list, tuple)):
                a, b = float(dr[0]), float(dr[1])
                theta = torch.rand((), device=self.device) * (b - a) + a
                angle = -theta
            else:
                theta = (torch.rand((), device=self.device) * 2 - 1) * (
                    self.model.deform_range_sigma
                ) + float(dr)
                angle = -theta
            Q_orbit = Quaternion.from_axis_angle(
                CameraCoordinates._up.to(self.device), angle
            ).to(self.device)
            cam = Camera(
                H=cfg.H,
                W=cfg.W,
                F=F,
                Zn=cfg.Zn,
                Zf=cfg.Zf,
                co=CameraCoordinates(radius=radius, Q=Q_orbit),
                orthographic=cfg.orthographic,
                ortho_scale=cfg.ortho_scale or 1.5,
            ).to(self.device)
            e_angle = (
                torch.rand((), device=self.device)
                * (cfg.elevation_max - cfg.elevation_min)
                + cfg.elevation_min
            )
            cam.rotate_from_image_space(dx=0, dy=1.0, deg=e_angle)
            return cam

    def jitter_cam(self, camera: Camera) -> Camera:
        cfg = self.config.camera
        cam = camera.copy()
        device = cam.device
        angle_range = torch.pi if cfg.aug_type == "random" else cfg.jitter_range
        angle = (torch.rand((), device=device) * 2 - 1) * angle_range
        if cfg.view_source == "random":
            axis = torch.rand((3,), device=device) - 0.5
            axis /= axis.norm().clamp(min=1e-8)
            Q_rot = Quaternion.from_axis_angle(axis, angle).to(device)
            cam.co.Q *= Q_rot
            if cfg.point_upwards:
                cam = cam.point_upwards()
        elif cfg.view_source == "orbit":
            axis = cam.co._up.to(cam.device)
            Q_rot = Quaternion.from_axis_angle(axis, angle).to(device)
            cam.co.Q *= Q_rot
        return cam

    def camera_batch(self) -> list[tuple[Camera, Camera]]:
        cfg = self.config.camera
        base_cams = [self.random_cam() for _ in range(cfg.views)]
        cameras = []
        jittered_views = cfg.aug_views
        if not cfg.force_deformation_alignment:
            jittered_views += 1
        for cam in base_cams:
            if cfg.force_deformation_alignment:
                cameras.append((cam, cam))
            for _ in range(jittered_views):
                cameras.append((self.jitter_cam(cam), cam))
        return cameras

    def log(self, epoch: int, data: dict[str, any]):
        cfg = self.config.log
        if cfg.save:
            if not hasattr(self, "_logs"):
                self._logs = {}
            self._logs[str(epoch)] = data
        if cfg.print:
            printlog = f"[Epoch {epoch}]:\n"
            for k, v in data.items():
                printlog += f"\t{k}: {v}\n"
            print(printlog)

    def finish(self):
        cfg = self.config
        run_dir = Path(cfg.path.run_dir)
        run_dir.mkdir(exist_ok=True, parents=True)
        deformation_file = run_dir / "deformation.vd3d"
        self.model.save(deformation_file)
        if cfg.log.save and hasattr(self, "_logs"):
            logs_file = run_dir / "logs.yaml"
            config_file = run_dir / "config.yaml"
            cfg.save(config_file)
            Config(self._logs).save(logs_file)
        bv = cfg.post.check_batch_views
        if bv > 0:
            batch_dir = run_dir / "batch_test"
            batch_dir.mkdir(exist_ok=True, parents=True)
            for b in range(bv):
                renders = Splimage(
                    self.get_training_renders(self.camera_batch())
                ).to_pil()
                if not isinstance(renders, list):
                    renders = [renders]
                for i, r in enumerate(renders):
                    Splimage(r).save(batch_dir / f"batch_{(i + b * bv):05}.png")

        if cfg.post.orbit:
            orbit_cfg = {
                "model": cfg.model,
                # Softer half-Lambert lighting for end-of-run orbit videos.
                "shading": "half",
                "camera": {
                    "orthographic": cfg.camera.orthographic,
                    "ortho_scale": cfg.camera.ortho_scale,
                },
                "path": {
                    "model": deformation_file,
                    "out_dir": run_dir,
                    "file_name": "orbit",
                },
            }
            orbit_script = OrbitFrames(self.device, config=Config(orbit_cfg))
            orbit_script.run()
            orbit_script.finish()
        if cfg.post.analyze:
            analyze_cfg = {
                "model": cfg.model,
                "path": {
                    "model": deformation_file,
                    "out_dir": run_dir,
                },
            }
            analyze_script = AnalyzeDeformation(self.device, config=Config(analyze_cfg))
            analyze_script.run()
            analyze_script.finish()

    def jacobian_loss(self) -> torch.Tensor:
        J_def = self.model.J_deform
        if hasattr(J_def, "weights"):
            return (self.model.J_deform.weights**2).mean()
        return (self.model.J_deform**2).mean()

    def composed_jacobian_loss(
        self, cameras: list[tuple[Camera, Camera]]
    ) -> Float[Tensor, ""]:
        """Mean squared deformation jacobian at the rendered view directions.

        Evaluates the deformation part of the composed field
        J = (I + J_delta) @ J_src at every deformation camera of the
        current batch and penalizes its squared entries. Unlike
        :meth:`jacobian_loss`, the mean is taken over composed per-view
        jacobian entries (B, F, 3, 3) instead of the num_funcs basis
        weights, so the pull per jacobian entry is independent of the
        number of basis functions (no basis dilution; directly comparable
        to a per-entry identity pull on a plain jacobian field).

        Args:
            cameras: Camera pairs (render, deformation) of this epoch.

        Returns:
            out: Scalar loss.
        """
        deltas = self.model.model.centroid - torch.stack(
            [dc.location for rc, dc in cameras], dim=0
        )
        return (self.model.delta_jacobians(deltas) ** 2).mean()

    def view_dependence_loss(self) -> Float[Tensor, ""]:
        """Per-parameter variance of the deformation weights.

        For every deformation weight (face, dim), the variance is taken
        over the N view basis functions: (F, N, D) -> var(dim=1) -> (F, D).
        Encourages the interpolated jacobian field to stay constant over
        view directions, bounding view dependence. Only valid for the
        view-dependent deformations ('vd_full', 'vd_restrained').

        Returns:
            out: Scalar loss, mean of the per-parameter variances.
        """
        return self.model.J_deform.weights.var(dim=1).mean()  # (F, N, D) -> ()

    def volume_loss(self) -> Float[Tensor, ""]:
        cams = [
            Camera.random_rot().to(self.device)
            for _ in range(self.config.loss.volume_eval_points)
        ]
        new_vols = torch.stack([self.model.deformed(cam).volume for cam in cams])
        return ((new_vols - self.model.model.volume[None]) ** 2).mean()

    def laplacian_loss(self) -> torch.Tensor:
        J = torch.einsum("bfij,cfjk->bfik", self.model.jacobians_3d(), self.model.J_src)
        V_disps = self.model.poisson.solve_poisson(J) - self.model.model.V[None]
        B, N, C = V_disps.shape
        Y = (
            torch.sparse.mm(
                self.model.model.L_cotan_csr, V_disps.permute(1, 0, 2).reshape(N, B * C)
            )
            .reshape(N, B, C)
            .permute(1, 0, 2)
        )
        return (Y**2).mean()

    def deformed_laplacian_loss(self) -> Float[Tensor, ""]:
        """Region-level Laplacian difference against the base mesh.

        For each camera direction sampled around the sphere, the
        displacement field (deformed minus source vertices) is first
        smoothed over the mesh with `loss.laplacian_smooth`
        neighbor-averaging steps, then the source mesh's cotan-Laplacian
        is applied and penalized. Smoothing first means the penalty
        targets region-level deviation of the surface quality from the
        base mesh ("maintain similarish Laplacian values in general
        regions") while local detail ridges pass through.

        Uses the 'deformed' Laplacian mode: the composed deformation is
        measured directly. The 'functions' mode (:meth:`laplacian_loss`)
        penalizes each basis function's Poisson-solved field instead, but
        those fields start affine and its magnitude stays negligible.

        Returns:
            out: Scalar loss, mean over the sampled directions.
        """
        n = self.config.loss.laplacian_eval_points
        steps = int(self.config.loss.laplacian_smooth)
        V_src = self.model.model.V
        L = self.model.model.L_cotan_csr  # (V, V), fetched once per call
        dinv = _cotan_degree_inv(self.model.model)[:, None]
        loss = torch.zeros((), device=V_src.device)
        for _ in range(n):
            cam = Camera.random_rot().to(self.device)
            D = self.model.deformed(cam).V - V_src  # (N, 3) displacement
            # Smooth the displacement field over the mesh FIRST, then take
            # its Laplacian: a localized spike spreads into a low bump
            # whose Laplacian is small, so the penalty sees only
            # region-level deviation. (Smoothing the Laplacian residual
            # itself does not damp its peaks.)
            for _ in range(steps):
                D = D + dinv * torch.sparse.mm(L, D)
            Y = torch.sparse.mm(L, D)  # (N, 3)
            loss = loss + (Y**2).mean()
        return loss / n

    def _smooth_hook(self, optimizer: torch.optim.Optimizer, epoch: int) -> dict:
        """Periodic Taubin-smoothing projection entry point.

        Runs :meth:`smooth_projection` every ``loss.smooth_every`` epochs
        (counted like the checkpoints: at the end of epoch N-1 for
        ``smooth_every == N``). No-op without a view-dependent deformation
        (the projection fits ``J_deform.weights``).

        Args:
            optimizer: The outer training optimizer (its Adam moments for
                the deformation weights are cleared after the projection).
            epoch: Index of the epoch that just completed.

        Returns:
            out: Log entries ('smooth_residual', 'smooth_fit') or empty.
        """
        every = self.config.loss.get("smooth_every", 0)
        if not every or every <= 0 or (epoch + 1) % every != 0:
            return {}
        if not hasattr(self.model, "J_deform"):
            print("Smoothing projection requires a view-dependent deformation; skipped.")
            return {}
        if not self.model.J_deform.weights.requires_grad:
            print(
                "Smoothing projection fits the deformation weights, but "
                "'optim.train_weights' is false; skipped."
            )
            return {}
        if int(self.config.loss.smooth_fit_loops) <= 0:
            print("Smoothing projection needs 'loss.smooth_fit_loops' >= 1; skipped.")
            return {}
        return self.smooth_projection(optimizer)

    def smooth_projection(self, optimizer: torch.optim.Optimizer) -> dict:
        """Projects the VD deformation onto Taubin-smoothed versions of
        its own deformed meshes.

        The view-dependent deformation has no single mesh to smooth --
        ``deformed(camera)`` is a per-direction Poisson solve of the
        view-conditioned jacobian field -- so smoothing happens in
        deformation space: 'smooth_meshes' (M) directions are sampled
        around the view sphere (Fibonacci, filtered to the active
        deform-range gate when one is set), each deformed mesh is
        Taubin-smoothed in place ('smooth_taubin_steps' cotan lambda|mu
        iterations), and the deformation weights are then fit to the
        smoothed meshes by 'smooth_fit_loops' (L) Adam loops over
        ``J_deform.weights`` only, minimizing the mean per-vertex squared
        distance between the deformed meshes and their smoothed targets.

        This runs under ``no_grad`` for the targets; the fit loops are
        ordinary autograd through the (differentiable) Poisson solve. The
        outer optimizer's Adam moments for the weights are cleared
        afterwards ('loss.smooth_reset_optim') since they refer to the
        pre-projection parameter neighborhood.

        Args:
            optimizer: The outer training optimizer.

        Returns:
            out: {'smooth_residual': mean fit loss before the loops,
                'smooth_fit': mean fit loss after them}.
        """
        cfg = self.config.loss
        device = self.device
        center = self.model.model.centroid
        sampling = str(cfg.get("smooth_sampling", "random"))
        if sampling == "random":
            # Fresh uniform directions per event; renormalized gaussians.
            dirs = torch.randn(int(cfg.smooth_meshes), 3, device=device)
            dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        elif sampling == "fibonacci":
            dirs = _fibonacci_directions(int(cfg.smooth_meshes), device)
        else:
            raise ValueError(
                f"Smoothing sampling '{sampling}' is invalid; "
                "choose from 'random', 'fibonacci'."
            )
        gate = getattr(self.model, "view_mask", None)
        if gate is not None and getattr(self.model, "deform_range", None) is not None:
            # Gate is defined on camera-position directions (= -delta);
            # keep the sampled directions the deformation actually
            # deforms at, falling back to all of them when too few pass.
            keep = gate(-dirs)[:, 0] > 0.5
            if int(keep.sum()) >= 4:
                dirs = dirs[keep]
            else:
                print(
                    "Smoothing projection: deform-range gate leaves < 4 "
                    "sampled directions; using the full sphere."
                )
        cams, targets = [], []
        with torch.no_grad():
            for u in dirs:
                cam = _camera_at_direction(u, radius=2.0, device=device)
                data = self.model.deformed(cam)
                data.taubin_smooth(
                    steps=int(cfg.smooth_taubin_steps),
                    lam=float(cfg.smooth_taubin_lambda),
                    k=float(cfg.smooth_taubin_k),
                    in_place=True,
                )
                cams.append(cam)
                targets.append(data.V)
        weights = self.model.J_deform.weights
        # Nothing to project: the deformed meshes already match their
        # smoothed versions. Skip the fit -- Adam's normalized steps would
        # wander on a ~zero gradient.
        residual = (
            torch.stack(
                [
                    ((self.model.deformed(cam).V - t) ** 2).sum(dim=-1).mean()
                    for cam, t in zip(cams, targets)
                ]
            )
            .mean()
            .item()
        )
        fit = residual
        if residual > 1e-10:
            fit_opt = torch.optim.Adam([weights], lr=float(cfg.smooth_fit_lr))
            for _ in range(int(cfg.smooth_fit_loops)):
                fit_opt.zero_grad()
                losses = []
                for cam, target in zip(cams, targets):
                    V = self.model.deformed(cam).V
                    losses.append(((V - target) ** 2).sum(dim=-1).mean())
                loss = torch.stack(losses).mean()
                loss.backward()
                fit_opt.step()
                fit = loss.item()
        if bool(cfg.smooth_reset_optim):
            optimizer.state.pop(weights, None)
        return {"smooth_residual": residual, "smooth_fit": fit}

    def _adapt_dist(self, epoch: int):
        """Rescales the camera radius range to the current mesh bounding box.

        Port of MeshUp's `adapt_dist`: after the first epoch, the camera
        distance range is multiplied by ``max(|bbox min|, |bbox max|)`` of
        the currently deformed mesh, so the framing follows the shape as
        it deforms.

        Args:
            epoch: Current epoch index (no-op for epoch 0, matching the
                original behavior).
        """
        if epoch == 0:
            return
        with torch.no_grad():
            cam = self.random_cam()
            V = self.model.deformed(cam).V
        mult = torch.cat([V.amin(0), V.amax(0)]).abs().amax()
        self._radius_min = self.config.camera.radius_min * mult
        self._radius_max = self.config.camera.radius_max * mult

    def randomized_light(self, camera: Camera) -> LightSource:
        cfg = self.config.lighting
        align = cfg.alignment
        jitter = cfg.jitter_sigma
        device = camera.device
        strength = torch.tensor(cfg.strength, device=device)
        if align == "camera":
            origin = LightSource.from_camera(camera, strength=strength).origin
        elif align == "cosine_camera":
            # MeshUp aug_light: cosine-hemisphere sample around the camera
            # direction, placed at the camera distance. The camera direction
            # must be expressed in the rendered-mesh world frame (the same
            # swizzle/negation from_camera applies to the camera position),
            # otherwise the light lands on the opposite/behind axis.
            origin = (
                cosine_sample_hemisphere(LightSource.from_camera(camera).origin)
                * camera.location.norm()
            )
        elif align == "up":
            origin = torch.tensor(LightSource._up, device=device, dtype=torch.float32)
        else:
            raise ValueError(
                f"Alignment '{align}' is invalid for lighting alignment config."
            )
        if jitter != 0.0:
            axis = torch.rand((3,), device=device) - 0.5
            angle = torch.randn((), device=device) * jitter
            Q_rot = Quaternion.from_axis_angle(axis, angle)
            origin = Q_rot.rotate_vector(origin)
        return LightSource(origin=origin)

    def get_renderer(self) -> Renderer:
        cfg = self.config.shader
        shading = cfg.shading
        if shading == "soft":
            lambert = SoftLambertShader(apply_to={"render"}, beta=cfg.shading_beta)
        elif shading == "hard":
            lambert = HardLambertShader(apply_to={"render"})
        else:
            raise ValueError(f"Shading mode '{shading}' is invalid.")
        shaders = [
            Albedo(),
            Normal(),
            lambert,
            Alpha(apply_to={"render"}),
        ]
        if cfg.crop_fit:
            shaders.append(
                LambdaShader(
                    lambda ctx, i: ImgUtils.crop_alpha(
                        i.permute(0, 3, 1, 2),
                        border=16,
                        keep_aspect=True,
                        preserve_size=True,
                    ).permute(0, 2, 3, 1),
                    apply_to={"render"},
                )
            )
        shaders += [
            BackgroundColor(
                color=torch.tensor(cfg.bg_color, device=self.device),
                apply_to={"render"},
            ),
            Clamp(apply_to={"render"}),
        ]
        if cfg.antialias:
            shaders.append(Antialias(apply_to={"render"}))
        if cfg.resize:
            shaders.append(
                LambdaShader(
                    lambda ctx, i: resize(
                        i.permute(0, 3, 1, 2),
                        out_shape=(cfg.down_H, cfg.down_W),
                    ).permute(0, 2, 3, 1),
                    apply_to={"render"},
                )
            )
        return Renderer(shaders, self.device)
