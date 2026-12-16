"""Basic static wrapper around Qwen-Image-Edit-2511 for prompt-driven edits.

BCHW image tensors in, edited BCHW RGBA tensors out. The model is never
cached across calls: loading and unloading happen inside a single inference
function, so the pipeline is only resident on the device for the duration
of one inference over a set of images. Import of ``diffusers`` and the
checkpoint download are both lazy (the weights are fetched from the
HuggingFace hub on first load and cached there). The default checkpoint
is an SDNQ uint4 quantization that fits a 24 GB GPU without offload.
Checkpoints that quantize the VAE (e.g. the bnb-nf4 one) produce static
in the decoded images and must not be used.

The pipeline preserves the input aspect ratio but may change the pixel
resolution; outputs are resampled back to each input's (H, W) so the result
stays aligned with the source camera frame. Alpha comes back fully opaque --
consumers that need a silhouette should matte the RGB separately (e.g. with
:class:`vdsds.utils.rmbg.BackgroundRemover`).

License note: the Qwen-Image weights are Apache 2.0. The model id is a
class attribute, so a different (e.g. quantized or LoRA-merged) checkpoint
can be swapped in without touching call sites.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from jaxtyping import Float
from PIL import Image
from torch import Tensor

from .img import ImgUtils


class ImageEditor:
    """Prompt-driven image editing over Qwen-Image-Edit-2511.

    Loaded fresh for each inference call and unloaded afterwards; no state
    is kept between calls.
    """

    # SDNQ uint4 quantization of Qwen-Image-Edit-2511 in diffusers format.
    # Transformer/text encoder are quantized, the VAE is left in full
    # precision (VAE quantization produces static in the output).
    # ~22 GB peak VRAM on a 24 GB card, no CPU offload needed.
    _model_id: str = "Disty0/Qwen-Image-Edit-2511-SDNQ-uint4-svd-r32"

    @staticmethod
    def default_device() -> torch.device:
        """Default inference device: cuda when available, else cpu."""
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @classmethod
    def _load_model(
        cls,
        device: torch.device | str | None = None,
        model_id: str | None = None,
        dtype: torch.dtype = torch.bfloat16,
        cpu_offload: bool = False,
    ):
        """Load the edit pipeline as a fresh instance.

        Args:
            device: Target inference device; defaults to
                :meth:`default_device`.
            model_id: Checkpoint id; defaults to :attr:`_model_id`.
            dtype: Pipeline weight dtype (bfloat16 by default).
            cpu_offload: Layer-by-layer CPU offload, only needed for the
                full bf16 checkpoint; off by default for the NF4 one.

        Returns:
            out: The loaded pipeline on the target device.
        """
        try:
            # Register SDNQConfig with diffusers/transformers before loading
            # the quantized checkpoint.
            import sdnq  # noqa: F401
            from diffusers import QwenImageEditPlusPipeline
        except ImportError as e:
            raise ImportError(
                "Image editing requires a recent 'diffusers' with "
                "QwenImageEditPlusPipeline plus 'sdnq' for the quantized "
                "checkpoint (pip install -U diffusers transformers "
                "accelerate sdnq)."
            ) from e
        device = torch.device(device) if isinstance(device, str) else device
        device = device or cls.default_device()
        # 'dtype' is the modern argument; older diffusers used 'torch_dtype'.
        try:
            pipe = QwenImageEditPlusPipeline.from_pretrained(
                model_id or cls._model_id, dtype=dtype
            )
        except TypeError:
            pipe = QwenImageEditPlusPipeline.from_pretrained(
                model_id or cls._model_id, torch_dtype=dtype
            )
        if cpu_offload and device.type == "cuda":
            # Escape hatch for the full bf16 checkpoint: its transformer
            # alone is ~41 GB, so it needs layer-by-layer offload (which
            # is very slow). The NF4 default fits without any offload.
            pipe.enable_sequential_cpu_offload(device=device)
        else:
            pipe = pipe.to(device)
        pipe.set_progress_bar_config(disable=None)
        return pipe

    @classmethod
    def _fit(cls, img: Float[Tensor, "C H W"], max_side: int) -> Float[Tensor, "C H W"]:
        """Rescale an image so its longer side is at most ``max_side``.

        The edit pipeline works best near square and at moderate resolution;
        the result is resampled back to the original frame by :meth:`edit`.
        """
        _, h, w = img.shape
        if max(h, w) <= max_side:
            return img
        scale = max_side / max(h, w)
        return ImgUtils.resize(img[None], max(1, round(h * scale)), max(1, round(w * scale)))[0]

    @classmethod
    def _run_inference(
        cls,
        imgs: Sequence[Image.Image],
        prompts: Sequence[str],
        device: torch.device | str | None = None,
        model_id: str | None = None,
        dtype: torch.dtype = torch.bfloat16,
        cpu_offload: bool = False,
        num_inference_steps: int = 40,
        true_cfg_scale: float = 4.0,
        guidance_scale: float = 1.0,
        negative_prompt: str = " ",
        seed: int | None = 0,
    ) -> list[Image.Image]:
        """Single load-infer-unload cycle over a set of RGB images.

        Args:
            imgs: One PIL RGB image per edit, already at the working size.
            prompts: One edit instruction per image.
            device: Inference device; defaults to :meth:`default_device`.
            model_id: Checkpoint id; defaults to :attr:`_model_id`.
            dtype: Pipeline weight dtype.
            cpu_offload: Layer-by-layer CPU offload (off by default; only
                needed for the full bf16 checkpoint).
            num_inference_steps: Denoising steps.
            true_cfg_scale: True classifier-free guidance scale.
            guidance_scale: Classifier-free guidance scale.
            negative_prompt: Negative text guidance (the model card uses
                a single blank space).
            seed: Generator seed; None leaves the generator unset.

        Returns:
            out: One edited PIL image per input, in input order.
        """
        if len(imgs) != len(prompts):
            raise ValueError(
                f"Image editing needs one prompt per image; got "
                f"{len(imgs)} images and {len(prompts)} prompts."
            )
        pipe = cls._load_model(
            device=device, model_id=model_id, dtype=dtype, cpu_offload=cpu_offload
        )
        try:
            device = torch.device(device) if isinstance(device, str) else device
            device = device or cls.default_device()
            gen_device = "cuda" if device.type == "cuda" else "cpu"
            generator = (
                torch.Generator(device=gen_device).manual_seed(int(seed))
                if seed is not None
                else None
            )
            outputs = []
            with torch.inference_mode():
                for img, prompt in zip(imgs, prompts):
                    result = pipe(
                        image=[img],
                        prompt=prompt,
                        generator=generator,
                        negative_prompt=negative_prompt,
                        num_inference_steps=num_inference_steps,
                        guidance_scale=guidance_scale,
                        true_cfg_scale=true_cfg_scale,
                        num_images_per_prompt=1,
                    )
                    outputs.append(result.images[0])
            return outputs
        finally:
            del pipe
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    @classmethod
    def edit(
        cls,
        imgs: Float[Tensor, "B C H W"],
        prompts: str | Sequence[str],
        device: torch.device | str | None = None,
        max_side: int = 1024,
        **kwargs,
    ) -> Float[Tensor, "B 4 H W"]:
        """Edit a batch of images with one instruction per image.

        Args:
            imgs: Image batch (B, C, H, W) in [0, 1]; gray, RGB and RGBA
                inputs follow the repo's Splimage channel conventions.
            prompts: One instruction, or one per image.
            device: Inference device; defaults to :meth:`default_device`.
            max_side: Working resolution cap on the longer image side;
                outputs are resampled to the original input size.
            **kwargs: Forwarded to :meth:`_run_inference` (model_id, dtype,
                cpu_offload, num_inference_steps, true_cfg_scale,
                guidance_scale, negative_prompt, seed).

        Returns:
            out: Edited RGBA batch (B, 4, H, W) float32 on CPU, at the
                original input resolution. Alpha is fully opaque.
        """
        assert isinstance(imgs, Tensor) and imgs.ndim == 4, (
            "Image editing expects a BCHW tensor (B, C, H, W); "
            f"got shape {tuple(imgs.shape)}."
        )
        if isinstance(prompts, str):
            prompts = [prompts] * imgs.shape[0]
        prompts = list(prompts)
        if len(prompts) != imgs.shape[0]:
            raise ValueError(
                f"Image editing needs one prompt per image; got "
                f"{imgs.shape[0]} images and {len(prompts)} prompts."
            )
        pil, shapes = [], []
        for img in imgs:
            shapes.append(tuple(img.shape[-2:]))
            rgb = img[:3]
            if rgb.shape[0] == 1:
                rgb = rgb.repeat(3, 1, 1)
            pil.append(ImgUtils.tensor2pil(cls._fit(rgb, max_side)[None]))
        outputs = cls._run_inference(pil, prompts, device=device, **kwargs)
        edited = ImgUtils.pil2tensor(outputs)  # (B, 4, H', W')
        return torch.stack(
            [
                ImgUtils.resize(e[None], h, w)[0]
                for e, (h, w) in zip(edited, shapes)
            ]
        )
