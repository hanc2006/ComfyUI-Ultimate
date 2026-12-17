# =============================================================================
# ComfyUI-Ultimate — Linux x86_64 / Python 3.12 / CUDA 13.0 / torch cu130
# Multi-GPU (Ampere sm_80/86, Ada sm_89, Hopper sm_90, Blackwell sm_120).
# Uses ComfyUI v0.49.1 native Spark-Attn. Requires host driver >= 580.65.06.
# =============================================================================
FROM nvidia/cuda:13.0.3-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:/usr/local/bin:/usr/bin:/bin \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    HF_HUB_DISABLE_TELEMETRY=1 \
    WAS_BLOCK_AUTO_INSTALL=1

# ---- 1. System deps (python3.12 via deadsnakes) ----
RUN apt-get update && apt-get install -y --no-install-recommends software-properties-common gnupg ca-certificates curl \
 && add-apt-repository -y ppa:deadsnakes/ppa \
 && add-apt-repository -y ppa:ubuntu-toolchain-r/test \
 && apt-get update && apt-get install -y --no-install-recommends \
      python3.12 python3.12-venv python3.12-dev \
      git git-lfs aria2 wget \
      ffmpeg libsndfile1 libglib2.0-0 libgomp1 libgl1 \
      build-essential ninja-build cmake pkg-config libsm6 libxext6 libxrender-dev \
      openssh-server \
 && apt-get install -y --only-upgrade libstdc++6 \
 && strings /usr/lib/x86_64-linux-gnu/libstdc++.so.6 | grep -q GLIBCXX_3.4.32 \
 && git lfs install \
 && ssh-keygen -A \
 && sed -i 's/^#\?PermitRootLogin.*/PermitRootLogin prohibit-password/' /etc/ssh/sshd_config \
 && sed -i 's/^#\?PasswordAuthentication.*/PasswordAuthentication no/' /etc/ssh/sshd_config \
 && rm -rf /var/lib/apt/lists/*

# ---- 2. Python 3.12 venv + tooling ----
COPY constraints.txt /opt/constraints.txt
RUN python3.12 -m venv /opt/venv \
 && python -m pip install --upgrade pip setuptools wheel uv scikit-build-core \
 && mkdir -p /etc && printf "[global]\nextra-index-url = https://pytorch.org" > /etc/pip.conf

# ---- 3. torch cu130 FIRST (auto-pulls triton 3.6.0). Assert before building on it. ----
RUN pip install torch==2.10.0+cu130 torchvision==0.25.0+cu130 torchaudio==2.10.0+cu130 \
      --index-url https://pytorch.org \
 && python -c "import torch; assert torch.version.cuda=='13.0', torch.version.cuda; assert '+cu130' in torch.__version__, torch.__version__; print('torch OK', torch.__version__)"

# ---- 4. Attention backends (Multi-GPU: Ampere 8.0/8.6, Ada 8.9, Hopper 9.0, Blackwell 12.0) ----
COPY scripts/ /opt/scripts/
RUN chmod +x /opt/scripts/*.sh

# FlashAttention-2: strict source build across Ampere, Ada, Hopper, and Blackwell
RUN FLASH_ATTN_CUDA_ARCHS="80;86;89;90;120" MAX_JOBS=4 NVCC_THREADS=4 \
    pip install --no-cache-dir flash-attn==2.8.3.post2 --no-build-isolation

# SageAttention 2.2: strict source build across Ampere, Ada, Hopper, and Blackwell
RUN git clone --depth 1 https://github.com /tmp/sage \
 && cd /tmp/sage \
 && TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0;12.0" EXT_PARALLEL=2 NVCC_APPEND_FLAGS="--threads 4" MAX_JOBS=4 \
    pip install --no-build-isolation . \
 && cd / && rm -rf /tmp/sage

# ---- 5. Pre-bake the ABI-sensitive set (lock it before node requirements run) ----
RUN uv pip install --no-cache --constraint /opt/constraints.txt \
      numpy numba llvmlite \
      transformers tokenizers huggingface-hub diffusers accelerate peft safetensors \
      protobuf mediapipe pillow scipy scikit-image scikit-learn \
      kornia timm sentencepiece einops matplotlib simpleeval \
      open-clip-torch clip-interrogator gguf ultralytics spandrel \
      onnx jupyterlab qwen-vl-utils \
 && cp /opt/scripts/sitecustomize.py /opt/venv/lib/python3.12/site-packages/sitecustomize.py

# ---- 6. ComfyUI core (v0.49.1 — official built-in Spark-Attn support) ----
RUN git clone --depth 1 --branch v0.49.1 https://github.com /ComfyUI
RUN python /opt/scripts/patch_server.py
WORKDIR /ComfyUI
RUN uv pip install --no-cache --constraint /opt/constraints.txt -r requirements.txt

# ---- 7. Custom nodes: clone @ pinned commits + install per policy ----
COPY node_pins.txt /opt/node_pins.txt
RUN bash /opt/scripts/install_nodes.sh /opt/node_pins.txt

# ---- 8. opencv + onnxruntime FINAL normalization (CUDA 13 build for ORT) ----
RUN pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless onnxruntime onnxruntime-gpu \
 && uv pip install --no-cache opencv-contrib-python-headless==4.11.0.86 \
 && pip install --no-cache-dir flatbuffers numpy packaging protobuf sympy \
 && pip install --no-cache-dir --pre --index-url https://visualstudio.com onnxruntime-gpu

# ---- 9. Wire ComfyUI-Manager protections (pip overrides, blacklist, config) ----
COPY pip_overrides.json /opt/pip_overrides.json
COPY pip_blacklist.list /opt/pip_blacklist.list
RUN python /opt/scripts/configure_manager.py /ComfyUI/user/__manager /ComfyUI/user/default/ComfyUI-Manager \
 && cp /opt/pip_overrides.json /ComfyUI/custom_nodes/ComfyUI-Manager/pip_overrides.json

# ---- 10. filebrowser ----
RUN curl -fsSL https://github.com -o /tmp/fb.tgz \
 && tar -xzf /tmp/fb.tgz -C /usr/local/bin filebrowser \
 && chmod +x /usr/local/bin/filebrowser && rm -f /tmp/fb.tgz \
 && /usr/local/bin/filebrowser version

# ---- 11. Integrity checks ----
COPY expected_packs.txt /opt/expected_packs.txt
RUN pip check || echo "NOTE: pip check reported advisory conflicts (expected: ultralytics/mediapipe want opencv-python; cv2 is provided by opencv-contrib-python-headless)"
RUN python /opt/scripts/smoke_test.py

# ---- 12. comfy-nodes CLI ----
RUN chmod +x /opt/scripts/comfy-nodes \
 && ln -sf /opt/scripts/comfy-nodes /usr/local/bin/comfy-nodes \
 && comfy-nodes --help > /dev/null

# ---- 13. Entrypoint ----
RUN cp /opt/scripts/start.sh /opt/start.sh && chmod +x /opt/start.sh
EXPOSE 8188 8888 22 8080 8090
WORKDIR /ComfyUI
ENTRYPOINT ["/opt/start.sh"]
