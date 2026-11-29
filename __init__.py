"""ComfyUI node for SANA-Video / LongSANA (LongLive): minute-long text-to-video from NVIDIA's SANA-Video 2B 480p.

There is no native ComfyUI support and no other custom-node pack for SANA-Video / LongSANA, so this wraps the
`LongSanaVideoPipeline` (diffusers) in one node that returns an IMAGE batch. Wire it into CreateVideo / SaveVideo
or VHS_VideoCombine like any other video node.

`LongSanaVideoPipeline` is NOT in released diffusers (0.43.0) or in diffusers main: it lives in the open PR
huggingface/diffusers#12723 (branch lawrence-cj/diffusers feat/longsana). Install it with

    pip install "git+https://github.com/lawrence-cj/diffusers@437cc9d734dbab9cd3a2aa4aa56e1cd4612b6ade"

Weights (staged by the workflow's concept_mapping, ~14 GB) go under <models>/sana_longlive/ :
    model_index.json, scheduler/scheduler_config.json
    text_encoder/  (Gemma2 2B, 2 safetensors shards + index + config)
    tokenizer/     (tokenizer.json, tokenizer.model, tokenizer_config.json, special_tokens_map.json, chat_template.jinja)
    transformer/   (2 safetensors shards + index + config)
    vae/           (Wan VAE, config + safetensors; run in float32)
from Efficient-Large-Model/SANA-Video_2B_480p_LongLive_diffusers (Apache-2.0).
"""
import gc
import os

import numpy as np
import torch

import folder_paths

REPO_DIR = "sana_longlive"
# NVIDIA's 4-step distilled per-chunk denoising schedule (model card). Fewer steps = faster, softer.
SCHEDULES = {
    4: [1000, 960, 889, 727, 0],
    3: [1000, 889, 727, 0],
    2: [1000, 727, 0],
}


MAX_PIXELS = int(832 * 480 * 1.25)  # ~0.5 MP; larger requests are scaled down to this area (same aspect)


def _snap_frames(n):
    """VAE temporal stride is 4, so valid pixel-frame counts are 4k+1 (the model card uses 16*seconds+1)."""
    return max(5, int(round((int(n) - 1) / 4)) * 4 + 1)


class SanaLongLiveTextToVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default":
                    "A red fox trots through fresh snow at dawn, soft backlight, the camera tracks alongside it."}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**31 - 1}),
                "width": ("INT", {"default": 0, "min": 0, "max": 1920, "step": 32}),
                "height": ("INT", {"default": 0, "min": 0, "max": 1920, "step": 32}),
                "num_frames": ("INT", {"default": 81, "min": 5, "max": 961, "step": 4}),
                "denoise_steps": ("INT", {"default": 4, "min": 2, "max": 4}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "generate"
    CATEGORY = "SANA-Video"

    def generate(self, prompt, seed, width, height, num_frames, denoise_steps):
        if not torch.cuda.is_available():
            raise RuntimeError("SANA-Video LongLive needs a CUDA GPU")
        try:
            from diffusers import FlowMatchEulerDiscreteScheduler, LongSanaVideoPipeline
        except ImportError as e:
            raise RuntimeError(
                "LongSanaVideoPipeline is not in this diffusers build. It exists only in huggingface/diffusers PR #12723 "
                "(lawrence-cj/diffusers, branch feat/longsana); pip-install that commit. Original error: %s" % e)

        print(f"SanaLongLive: requested size {width}x{height}, frames {num_frames}, steps {denoise_steps}", flush=True)
        w, h = (width or 832), (height or 480)
        if (w, h) == (512, 512):  # Graydient sends its default 512x512 when the user gave no /size: use the trained 832x480
            w, h = 832, 480
        if w * h > MAX_PIXELS:  # keep 480p-class cost whatever default size the caller sends
            s = (MAX_PIXELS / (w * h)) ** 0.5
            w, h = w * s, h * s
        w = max(256, int(round(w / 32)) * 32)
        h = max(256, int(round(h / 32)) * 32)
        frames = _snap_frames(num_frames)
        steps = min(4, max(2, int(denoise_steps)))
        root = os.path.join(folder_paths.models_dir, REPO_DIR)
        if not os.path.isfile(os.path.join(root, "model_index.json")):
            raise RuntimeError("SANA LongLive weights missing under %s (concept_mapping did not stage them)" % root)

        pipe = LongSanaVideoPipeline.from_pretrained(
            root, torch_dtype=torch.bfloat16,
            scheduler=FlowMatchEulerDiscreteScheduler(),  # the pipeline calls scheduler.scale_noise(); matches the LongSANA docs
        )
        pipe.vae.to(torch.float32)               # model card: VAE in fp32, text encoder bf16
        pipe.text_encoder.to(torch.bfloat16)
        pipe.to("cuda")
        pipe.set_progress_bar_config(disable=True)

        try:
            with torch.no_grad():
                out = pipe(
                    prompt=prompt,
                    negative_prompt="",
                    height=h, width=w, frames=frames,
                    guidance_scale=1.0,           # distilled: no CFG
                    # The PR's 480p aspect-ratio bin has 624x624 etc. (not multiples of 32) which its own check_inputs
                    # then rejects, so bin ourselves: we snap to /32 above.
                    use_resolution_binning=False,
                    timesteps=SCHEDULES[steps],
                    generator=torch.Generator(device="cuda").manual_seed(int(seed)),
                    output_type="np",
                ).frames
        finally:
            del pipe
            gc.collect()
            torch.cuda.empty_cache()

        video = np.asarray(out[0] if isinstance(out, (list, tuple)) else out)
        if video.ndim == 5:                       # [B,T,H,W,C]
            video = video[0]
        images = torch.from_numpy(np.clip(video, 0.0, 1.0)).float().contiguous()
        return (images,)


NODE_CLASS_MAPPINGS = {"SanaLongLiveTextToVideo": SanaLongLiveTextToVideo}
NODE_DISPLAY_NAME_MAPPINGS = {"SanaLongLiveTextToVideo": "SANA-Video LongLive Text to Video (2B 480p)"}
