# Spike 環境（issue #31 路線 A）：PyTorch 參考 + ONNX 匯出 + ONNX Runtime（CUDA/TensorRT EP）+ Rust。
# GPU 走 WSL2 的 /dev/dxg（由 justfile 掛載），容器內不裝驅動。
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential pkg-config curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# (1) conda env：PyTorch 參考值 + ONNX 匯出（seggpt 的 Python 依賴；detectron2 以 stub 取代）
RUN pip install --no-cache-dir \
      "onnx==1.19.1" "opencv-python-headless==4.10.0.84" "yacs==0.1.8" "timm==0.9.7" \
      fvcore fairscale "pytest==9.2.0"

# (2) 獨立 venv：ONNX Runtime 1.31（CUDA 13 build）+ TensorRT（cu13）。與 torch 的 cu128 函式庫隔離。
RUN python -m venv /opt/ort \
 && /opt/ort/bin/pip install --no-cache-dir \
      "onnxruntime-gpu[cuda,cudnn]==1.31.1" "tensorrt-cu13-libs" numpy "opencv-python-headless==4.10.0.84"

# (3) Rust toolchain
ENV RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo PATH=/opt/cargo/bin:$PATH
RUN curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.91.1 \
 && rustc --version
