# ComfyUI SANA-Video / LongSANA (LongLive) node

**A ComfyUI custom node for NVIDIA SANA-Video and LongSANA ("LongLive")**: text-to-video, minute-long clips, 480p, from the
2B linear-attention diffusion transformer `Efficient-Large-Model/SANA-Video_2B_480p_LongLive_diffusers`.

If you searched for *"ComfyUI SANA video"*, *"SANA-Video ComfyUI node"*, *"LongSANA ComfyUI"*, *"LongLive ComfyUI"*,
*"Sana Video custom node"* or *"does ComfyUI support SANA-Video"*: as of 2026-11 there was **no native ComfyUI support and no
other node pack** for SANA-Video / LongSANA (NVlabs' ComfyUI docs cover the SANA *image* models only), so this one wraps the
diffusers `LongSanaVideoPipeline` in a single node.

Keywords: ComfyUI, SANA-Video, Sana Video, LongSANA, LongSana, LongLive, NVlabs Sana, block linear attention, constant-memory
KV cache, text-to-video, t2v, minute-long video, real-time video generation, Gemma2 text encoder, Wan VAE, diffusers.

## Status

Tested end to end on Graydient (RTX 5090, 2026-11-29): 5 s (81 frames) at 832x480 in 23 s, 10 s (161 frames) in 41 s, and 15 s (241 frames,
RTX 4090) in 86 s of ComfyUI run time, with a coherent subject and motion across the whole clip. 15 s is the tested maximum; longer is untested.

## Node

`SANA-Video LongLive Text to Video (2B 480p)` (`SanaLongLiveTextToVideo`, category `SANA-Video`) returns an `IMAGE` batch.

| input | meaning |
|---|---|
| `prompt` | Detailed caption: subject, action, setting, light, camera. English or Chinese. |
| `seed` | Random seed. |
| `width` / `height` | Pixels, snapped to a multiple of 32. `0` (or exactly 512x512) = 832x480, the trained 480p size. Areas above ~0.5 MP are scaled down. |
| `num_frames` | Snapped to 4k+1. The model card uses `16 x seconds + 1` (81 = 5 s, 161 = 10 s, 961 = 60 s) at 16 fps. |
| `denoise_steps` | 4 (default, NVIDIA's schedule `[1000, 960, 889, 727, 0]` per chunk), or 3 / 2 for faster, softer output. |

No negative prompt and no guidance setting: the model is distilled and runs at `guidance_scale=1.0`.
Connect `images` to `CreateVideo` (fps 16) then `SaveVideo`, or to `VHS_VideoCombine`.

## Install

1. `LongSanaVideoPipeline` is **not in released diffusers or diffusers main**. It is in the open PR
   [huggingface/diffusers#12723](https://github.com/huggingface/diffusers/pull/12723). Install that commit:
   `pip install "git+https://github.com/lawrence-cj/diffusers@437cc9d734dbab9cd3a2aa4aa56e1cd4612b6ade"`
2. Clone this repo into `ComfyUI/custom_nodes/`.
3. Download the diffusers-format weights (about 14 GB, Apache-2.0) to `ComfyUI/models/sana_longlive/`:
   `model_index.json`, `scheduler/`, `text_encoder/`, `tokenizer/`, `transformer/`, `vae/` from
   [Efficient-Large-Model/SANA-Video_2B_480p_LongLive_diffusers](https://huggingface.co/Efficient-Large-Model/SANA-Video_2B_480p_LongLive_diffusers)
   (use the top-level folders; the `longsana/` copy is identical).
4. A CUDA GPU with about 24 GB is comfortable (bf16 transformer ~8 GB, Gemma2 text encoder ~5 GB, fp32 VAE).

## Graydient

Runs as the `video-sana-longlive` workflow on [Graydient](https://graydient.ai); the builder script is `gen_sana_longlive.py` in the
Graydient pipeline project.

## Credits and licence

Model and paper: NVIDIA / NVlabs, [SANA-Video](https://arxiv.org/abs/2509.24695), [Sana](https://github.com/NVlabs/Sana),
[LongLive](https://github.com/NVlabs/LongLive). Weights are Apache-2.0. This glue is MIT.
