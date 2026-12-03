FROM seggpt-i40-runtime:local AS original

FROM original AS filtered
ARG TRT_BUILDER_RESOURCES=linux
COPY copy-trt-runtime.sh /tmp/copy-trt-runtime.sh
RUN bash /tmp/copy-trt-runtime.sh /opt/seggpt/trt /opt/seggpt/trt-selected "$TRT_BUILDER_RESOURCES" && \
    rm -rf /opt/seggpt/trt /tmp/copy-trt-runtime.sh && \
    mv /opt/seggpt/trt-selected /opt/seggpt/trt

# 從篩選後的檔案系統重建，讓被剔除的檔案也離開發布圖層。
FROM scratch AS runtime
COPY --from=filtered / /
ENV ORT_DYLIB_PATH=/opt/seggpt/ort/libonnxruntime.so.1.31.1 \
    LD_LIBRARY_PATH=/usr/lib/wsl/lib:/opt/seggpt/ort:/opt/seggpt/cuda:/opt/seggpt/trt
ENTRYPOINT ["/usr/local/bin/seggpt-infer"]
