# Rust 執行映像

`rust/Dockerfile` 使用 Rust 1.92.0 編譯 CLI，並將 ONNX Runtime GPU 1.31.1、CUDA 13、cuDNN 9 與 TensorRT 10.16 的動態程式庫放入 Ubuntu 24.04 執行階段。使用 `seggpt-infer` 執行 `SegGpt::infer` 的 CUDA FP32 instance 推論。既有的 `seggpt_rs` 也在映像內，可用 `--entrypoint seggpt_rs` 選擇其 TensorRT 執行模式。

模型與 engine 由呼叫端在執行期掛載。CLI 以 PNG 讀取目標圖、參考圖及參考遮罩，並輸出單通道 PNG。每組 prompt 指定一張參考圖與遮罩，模型目錄須含對應 prompt 數量的 `instance_nN.onnx`。

```bash
export SEGGPT_WORKSPACE=/path/to/workspace
just rust-runtime-image --no-cache
just rust-runtime-test --no-cache

# 工作區需含本 checkout 與 model/seggpt_vit_large.pth。
# 已有 instance_n2.onnx 時，直接將其所在目錄傳給冒煙測試。
just --justfile tools/spike/justfile onnx-build-image
just --justfile rust/justfile api-model instance 2
just rust-runtime-smoke "$SEGGPT_WORKSPACE/output/i39/models"
```

```bash
docker run --rm seggpt-i40-runtime:local --help
docker run --rm --network none --device /dev/dxg -v /usr/lib/wsl:/usr/lib/wsl:ro \
  -v "$SEGGPT_WORKSPACE:/ws" seggpt-i40-runtime:local \
  /ws/output/i39/models /ws/target.png /ws/output/mask.png \
  /ws/ref1.png /ws/ref1_mask.png /ws/ref2.png /ws/ref2_mask.png
```

CPU 測試容器關閉網路，並使用 repo 內的 golden fixture。額外需要 DAVIS 與 OpenCV 的前處理比對仍可用 `just --justfile rust/justfile test` 執行。GPU 冒煙測試使用 repo 內的 hmbb 圖片及預期遮罩，確認輸出遮罩的尺寸、PNG 格式及二值像素後，計算前景 IoU 與像素一致率。通過門檻為 mIoU > 0.9。
