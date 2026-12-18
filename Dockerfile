# Mistral's NemoChonk vLLM fork with tonyd2wild's DGX Spark (GB10, sm_121) patches, for the Spark AI Hub.
#
# tonyd2wild's recipe (https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark, commit 340d87d) builds this
# environment at runtime with scripts/install.sh: a long-lived vllm-omni nightly container, a venv inside it that
# reuses the image's packages, and Mistral's fork installed editable on the precompiled aarch64 CUDA 13.2 kernels with
# patches/all_patches.diff applied. The Hub launches offline, so this image does those same steps once, at build time,
# with the same pins. Nothing is compiled: the fork's _C comes from vLLM's precompiled wheel for the pinned commit.
#
#   /opt/nemochonk/src    the fork at 16916ca8 + all_patches.diff (editable install, put first on PYTHONPATH)
#   /opt/nemochonk/venv   venv with --system-site-packages (the image's torch 2.14.0+cu132, FlashInfer 0.7.6.post1,
#                         humming-kernels 0.1.20, cutlass-dsl 4.8.0 stay; constraints.txt pins them for pip)
#
# The runtime settings (PYTHONPATH, VLLM_PLUGINS, the VLLM_ML5_* variant switches and every vllm flag) are not
# baked in: the Hub recipe's docker-compose.yml sets them, in the open.
# No weights here: the recipe mounts mistralai/NemoChonk-Nano-95B-A7B-Preview from the Hub's Repos store.

# vllm-omni nightly f6e0087 (torch 2.14.0+cu132, flashinfer 0.7.6.post1 with the sm121a JIT cache), the image
# tonyd2wild's scripts/common.sh names, pinned by its manifest-list digest.
ARG BASE_IMAGE=vllm/vllm-omni:nightly-f6e0087788a977e906200deb77e2605f5a9ca5d1@sha256:83ed4af2c538c67cb594874f64ab6eec0dcdde577f084cc99193a55d3d2c8c71
FROM ${BASE_IMAGE}

# scripts/common.sh pins
ARG FORK_URL=https://github.com/mistral/Mistral5-NemoChonk-Preview.git
ARG FORK_COMMIT=16916ca8d880553d3fa46e40715654c1b6d2f2c3
ARG PRECOMPILED_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2

COPY tonyd2wild/patches/all_patches.diff tonyd2wild/scripts/constraints.txt /opt/nemochonk/recipe/

# install.sh steps 1 and 2: the fork at the pinned commit (a full clone, as theirs, so setuptools-scm finds its
# version the same way), then their patch.
RUN set -eux; \
    git clone -q "$FORK_URL" /opt/nemochonk/src; \
    git -C /opt/nemochonk/src checkout -q "$FORK_COMMIT"; \
    test "$(git -C /opt/nemochonk/src rev-parse HEAD)" = "$FORK_COMMIT"; \
    git -C /opt/nemochonk/src apply /opt/nemochonk/recipe/all_patches.diff; \
    git -C /opt/nemochonk/src apply --reverse --check /opt/nemochonk/recipe/all_patches.diff; \
    git config --system --add safe.directory /opt/nemochonk/src

# install.sh step 3: the venv that sees the image's packages (their exact command).
RUN set -eux; \
    if command -v uv >/dev/null; then uv venv --seed --system-site-packages --python /usr/bin/python3 /opt/nemochonk/venv; \
    else python3 -m venv --system-site-packages /opt/nemochonk/venv; fi

# install.sh step 4: the fork, editable, on the precompiled kernels; constraints keep the image's versions.
RUN set -eux; \
    cd /opt/nemochonk/src; \
    export VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_COMMIT="$PRECOMPILED_COMMIT" VLLM_MAIN_CUDA_VERSION=13.2 \
           PIP_NO_CACHE_DIR=1; \
    /opt/nemochonk/venv/bin/pip install "setuptools>=78.1.1,<81.0.0" "setuptools-rust>=1.9.0,<1.14" "setuptools-scm>=8"; \
    /opt/nemochonk/venv/bin/pip install -e . --no-build-isolation -c /opt/nemochonk/recipe/constraints.txt; \
    rm -rf /root/.cache/pip /root/.cache/uv

# The same import the server does: the patched fork must win over the image's own vLLM 0.35, on the image's torch.
RUN set -eux; \
    cd /; \
    PYTHONPATH=/opt/nemochonk/src VLLM_PLUGINS= /opt/nemochonk/venv/bin/python -c "\
import torch, vllm, flashinfer; \
print('vllm', vllm.__version__, vllm.__file__); print('torch', torch.__version__, 'flashinfer', flashinfer.__version__); \
assert vllm.__file__.startswith('/opt/nemochonk/src/'), vllm.__file__; \
assert torch.__version__ == '2.14.0+cu132', torch.__version__; \
import vllm.models.mistral.mistral_large5.nvidia.fp8_scales as f; assert hasattr(f, 'online_mxfp8_enabled')"; \
    ls /opt/nemochonk/src/vllm/_C*.so

LABEL org.opencontainers.image.description="Mistral's NemoChonk vLLM fork (16916ca8) + tonyd2wild's DGX Spark patches (340d87d) on vllm-omni nightly f6e0087, for Spark AI Hub"
