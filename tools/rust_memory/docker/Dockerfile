FROM seggpt-i44-rust:local AS baseline

FROM baseline AS jemalloc
RUN apt-get update && apt-get install -y --no-install-recommends libjemalloc2 && \
    rm -rf /var/lib/apt/lists/*

# 這些目標用於驗證缺少函式庫時的執行行為。
FROM baseline AS cuda-only
RUN rm /opt/ort/libonnxruntime_providers_tensorrt.so /opt/trt/lib*.so*

FROM baseline AS no-builder-resource
RUN rm /opt/trt/libnvinfer_builder_resource*.so*

FROM no-builder-resource AS no-cuda-provider
RUN rm /opt/ort/libonnxruntime_providers_cuda.so
