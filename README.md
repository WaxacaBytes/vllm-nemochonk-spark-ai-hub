# Mistral 5 Nano (NemoChonk) vLLM engine for Spark AI Hub

Mistral's [NemoChonk vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview) with
[tonyd2wild's DGX Spark patches](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark), for
**Mistral 5 Nano Preview** ([`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview))
on one NVIDIA DGX Spark (aarch64, GB10 `sm_121`), as a pre-built image for [Spark AI Hub](https://github.com/WaxacaBytes/spark-ai-hub).

tonyd2wild's `scripts/install.sh` (commit `340d87d`, 2026-12-17) sets up the engine at runtime inside a long-lived
container. The Hub launches offline, so the `Dockerfile` here does the same steps once, at build time, with the same pins:

- base image `vllm/vllm-omni:nightly-f6e0087788a977e906200deb77e2605f5a9ca5d1`, pinned by digest (torch 2.14.0+cu132,
  FlashInfer 0.7.6.post1 with the sm121a JIT cache, humming-kernels 0.1.20);
- Mistral's fork at `16916ca8d880553d3fa46e40715654c1b6d2f2c3` with `tonyd2wild/patches/all_patches.diff` applied
  (GB10 takes the Hopper MoE route on Humming's SM12x kernels, sparse MQA on Triton, fused MTP draft CUDA graph, and the
  opt-in online MXFP8 / INT4 / NVFP4 trunk switches);
- a venv with `--system-site-packages` at `/opt/nemochonk/venv`, and the fork installed editable from `/opt/nemochonk/src`
  on vLLM's precompiled aarch64 CUDA 13.2 kernels for `5443de9e975463966b139b7d0432f074b3f0cfc2`
  (`VLLM_USE_PRECOMPILED=1`, `VLLM_MAIN_CUDA_VERSION=13.2`), under tonyd2wild's `scripts/constraints.txt`.

Nothing is configured in the image beyond that. At run time set what their `scripts/serve.sh` and `scripts/start.sh` set:
`PYTHONPATH=/opt/nemochonk/src`, `VLLM_PLUGINS=""`, the `VLLM_ML5_*` / `VLLM_DISABLED_KERNELS` switches of the variant you
want, and run `/opt/nemochonk/venv/bin/vllm serve` with their flags (`--tokenizer-mode mistral --config-format mistral
--load-format mistral`, `--mm-encoder-attn-backend TORCH_SDPA`, …). The Spark AI Hub recipes do exactly that in their
`docker-compose.yml`.

| Tag | |
|---|---|
| `340d87d-16916ca` | tonyd2wild `340d87d` + Mistral's fork `16916ca8` |
| `latest` | the newest build from `main` |

**No weights in this image.** The Hub's recipes mount the checkpoint from the Hub's Repos store, read-only.

## Files

- `Dockerfile`, `.github/workflows/docker-image.yml`, this README and `NOTICE`: written for this repository.
- `tonyd2wild/`: tonyd2wild's files at commit `340d87d`, unchanged (`LICENSE`, `NOTICE`, `patches/all_patches.diff`,
  `patches/README.md`, `patches/BASE_COMMIT`, and `scripts/constraints.txt`; `scripts/install.sh`, `serve.sh`,
  `start.sh` and `common.sh` are kept for reference: they are what the Dockerfile and the Hub recipes follow).

## Licenses

tonyd2wild's patches and scripts are Apache-2.0 (`tonyd2wild/LICENSE`, `tonyd2wild/NOTICE`); Mistral's fork and vLLM are
Apache-2.0. This repository's own files are Apache-2.0 (`LICENSE`). The base image carries its components' own licenses.
The model weights are not here; they are under the Mistral 5 Ecosystem Open-Weight License (a modified MIT license) on
the model's Hugging Face page.

Changes to tonyd2wild's files (Apache-2.0 section 4): none. Their runtime install steps are done at build time as described above.

Unofficial. Not affiliated with Mistral AI, NVIDIA, tonyd2wild or the vLLM project.

## Weight-edit image (`340d87d-16916ca-edit1`)

`Dockerfile.edit` adds one patch, `patches/weight_edit.diff`, on top of the main image (pinned by digest), built by
`.github/workflows/weight-edit-image.yml`. With `VLLM_ML5_WEIGHT_EDIT=/model/abliteration_edit.safetensors` the
server applies a published low-rank edit to the stock checkpoint as it loads: `W' = W - B diag(s) B^T W` on the dense
residual writers of the blocks the file names (`B.<block>`, `s.<block>`; block b is the b-th `attention.wo` layer of
`consolidated.safetensors.index.json`). A block whose edited values would pass the FP8 maximum gets its MXFP8 scale
doubled. Unset, the image serves the stock model exactly like the main one.

This is how the Hub serves OpenUncensored's NemoChonk-Nano-95B-A7B-Uncensored from Mistral's checkpoint plus their
1 MB `abliteration_edit.safetensors`. Checked against their published 63 GB checkpoint: the same 72 tensors change,
all MXFP8 scales are identical, BF16 writers agree to the last bit of rounding, and FP8-grid writers are 95% identical
(their release also fed rounding error back along the refusal direction).
