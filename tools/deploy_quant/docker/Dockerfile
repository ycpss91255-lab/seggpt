ARG SPIKE_IMAGE=seggpt-rust-spike:local
ARG PYTHON_IMAGE=pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime
ARG RUST_IMAGE=ubuntu:24.04
FROM ${SPIKE_IMAGE} AS native
RUN set -eu; site=/opt/ort/lib/python3.11/site-packages; \
    mkdir -p /runtime/ort /runtime/cuda; \
    cp -a "$site"/onnxruntime/capi/libonnxruntime*.so* /runtime/ort/; \
    for lib in "$site"/nvidia/*/lib; do cp -a "$lib"/lib*.so* /runtime/cuda/; done

FROM ${PYTHON_IMAGE} AS python-runtime
RUN python -m pip install --no-cache-dir \
    opencv-python-headless==4.10.0.84 yacs==0.1.8 timm==0.9.7 fairscale==0.4.13 fvcore==0.1.5.post20221221
ENV PYTHONPATH=/app/src LD_LIBRARY_PATH=/usr/lib/wsl/lib
COPY src /app/src
COPY model/seggpt_vit_large.yaml /app/model/
COPY tools/deploy_quant/worker.py /app/
ENTRYPOINT ["python", "-u", "/app/worker.py"]

FROM ${RUST_IMAGE} AS rust-runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libstdc++6 && \
    rm -rf /var/lib/apt/lists/*
COPY --from=native /runtime/ort /opt/ort
COPY --from=native /runtime/cuda /opt/cuda
# ORT 1.31.1 連結 TRT 10。只攜帶 Linux sm_120 建置所需的資源。
COPY --from=trt10 /tensorrt_libs/libnvinfer.so.10 \
    /tensorrt_libs/libnvinfer_plugin.so.10 /tensorrt_libs/libnvonnxparser.so.10 \
    /tensorrt_libs/libnvinfer_builder_resource_ptx.so.10.16.1 \
    /tensorrt_libs/libnvinfer_builder_resource_sm120.so.10.16.1 /opt/trt/
COPY --from=binaries /deploy_quant /usr/local/bin/deploy_quant
ENV LD_LIBRARY_PATH=/usr/lib/wsl/lib:/opt/ort:/opt/cuda:/opt/trt \
    ORT_DYLIB_PATH=/opt/ort/libonnxruntime.so.1.31.1
ENTRYPOINT ["/usr/local/bin/deploy_quant"]
