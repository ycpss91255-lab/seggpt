# SegGPT Rust ORT 推論

在 workspace 根目錄執行以下指令。若 workspace 的 justfile 尚未載入模組，加入 `mod rust ".worktrees/i36-rust-ort/rust/justfile"`。也可以在 worktree 根目錄執行 `just --justfile rust/justfile <recipe>`。模組預設使用 `/home/cyc/seggpt_ws`，其他 workspace 路徑可用 `SEGGPT_WORKSPACE` 指定。

```sh
just rust test
just rust test-gpu
just rust build
just rust dump
just rust run cuda
just rust run cuda-tf32
just rust run tensorrt
just rust sweep cuda
just rust sweep cuda-tf32
just rust sweep tensorrt
just rust compare
```

`test` 執行前後處理的 golden 測試及 DAVIS 和 hmbb 的完整資料集比對。`test-gpu` 使用第一個 DAVIS N=1 案例確認 CUDA 推論輸出與計時樣本。只跑指定案例時可傳入 `just rust run cuda --case bike-packing-n1`。

使用 `seggpt-rust-spike:local`。第一次執行 Cargo 時，容器會在 workspace 的 `.cache/rustup` 快取 Rust 1.92.0。ORT 動態函式庫由 `rust/ort-env.sh` 從容器的 `/opt/ort` 環境載入。

TensorRT EP 需要 `libnvinfer.so.10`。已驗證 CUDA 13 的 TensorRT 10.16.1.11 可從 [NVIDIA 套件索引](https://pypi.nvidia.com/tensorrt-cu13-libs/) 安裝。以下指令在 workspace 根目錄執行，套件與 engine 分別存入 `.cache/trt10` 與 `.cache/trt`。

```sh
docker run --rm -v "$PWD:/ws" --device /dev/dxg -v /usr/lib/wsl:/usr/lib/wsl:ro \
  seggpt-rust-spike:local env TMPDIR=/ws/.cache /opt/ort/bin/python -m pip install \
  --index-url https://pypi.nvidia.com --only-binary=:all: --no-deps --no-cache-dir \
  --target /ws/.cache/trt10 'tensorrt-cu13-libs==10.16.1.11'
export SEGGPT_TRT10_LIB_DIR=/ws/.cache/trt10/tensorrt_libs
just rust test-tensorrt
just rust run tensorrt
just rust sweep tensorrt
```

`test-tensorrt` 讀取 ORT profile，確認至少一個節點實際在 TensorRT 執行。若要記錄各 provider 的執行分布，可單獨執行下方指令。將 N 換成 1、2、4、8 各跑一次。正式延遲則使用已建好的 engine，並關閉 profiling。

```sh
ORT_LOG=info SEGGPT_ORT_PROFILE_PREFIX=/ws/output/rust-tensorrt/ort \
  just rust run tensorrt --sweep --n 4 --output /ws/.cache/trt-probe
```

從 #35 取得 `data/testset`、`output/onnx/seggpt_n{1,2,4,8}.onnx`、`output/torch-fp32`、`output/torch-tf32` 以及現有的 `output/ort-py`。請依序在同一張 GPU 執行各 EP 與 sweep。可用 `just rust sweep cuda 4` 單獨量測 N=4，並將日誌保存為 `sweep-n4.log`。TensorRT 若發生錯誤，保留 `output/rust-tensorrt/run.log` 或對應的 sweep 日誌。

正式推論將二值遮罩、little-endian 的 raw f32 預測及 10 次延遲寫到 `output/rust-<EP>/<case-id>/`。計時前暖機 3 次，端到端時間從已解碼的影像開始，測到二值遮罩完成。另有 `session.run` 計時，不含建立 tensor view 的時間。

CUDA 的 N=4、8 sweep 與 #35 的 Python ORT 採用相同的配置，使用 `kSameAsRequested` arena 及 cuDNN heuristic 搜尋。N=8 另將 CUDA arena 上限設為 15 GiB，並關閉 cuDNN 最大 workspace。

前處理 dump 使用以列優先排列的 RGB 與單通道二值 uint8，以及 little-endian NCHW f32。`dump` 將所有案例寫到 `output/rust-preproc/`。`run` 會將 dump 與推論結果放在一起。摘要寫到 `output/rust-compare/summary.json` 及 `summary.md`。
