# SegGPT 的 TensorRT FP16 與混合精度

## 結論

本輪在 WSL2 的 RTX 5070 Ti 上，TensorRT FP16 與混合精度配置均未同時達成 **36/36 案例一致率 ≥ 0.999** 和明顯低於 105 ms 的 N=1 端到端延遲。Rust TensorRT 部署精度建議採用 FP32。本輪 FP32 通過 36/36，N=1 端到端中位數為 100.64 ms。

最接近精度門檻的是 `last4-fp32`，通過 34/36，最低一致率 0.993970，距門檻 0.005030（0.503 個百分點）。未達標案例為 `india-n1`（0.993970）和 `breakdance-n1`（0.998963）。其 N=1 端到端中位數為 66.78 ms，較 issue 的 105 ms 基準少 36.4%，較本輪 FP32 少 33.6%。

PyTorch CUDA autocast 通過 36/36，最低一致率 0.999517。這組結果證明此模型在本次測試集上可使用 PyTorch 的 FP16 混合精度通過驗收。TensorRT 從相似的運算精度分工出發，實測仍需逐一驗證。全圖開放 FP16 與 LayerNorm 回退組均為 0/36。將 FP16 範圍縮到前 12 個 block 的 MLP 也只通過 30/36，說明本輪精度與 FP16 算子數沒有單調關係。

Jetson AGX Orin 的一致率、延遲、engine 建置時間與記憶體需實機量測。 [#41 實機驗證](https://github.com/ycpss91255-lab/seggpt/issues/41)

## 結果

| 配置 | N | 最低一致率（全測試集） | 達標（全測試集） | 端到端 ms（p10 / p90） | Session ms（p10 / p90） | Engine 建置 s |
|---|---:|---:|---:|---:|---:|---:|
| torch-autocast | 1 | 0.999517 | 36/36 | 95.33 (92.75 / 110.82) | 94.75 (92.21 / 110.19) | — |
| torch-autocast | 2 | 0.999517 | 36/36 | 165.04 (160.56 / 179.66) | 164.13 (160.02 / 178.97) | — |
| tensorrt | 1 | 0.999998 | 36/36 | 100.64 (99.98 / 102.39) | 91.94 (91.62 / 92.46) | 42.25 |
| tensorrt | 2 | 0.999998 | 36/36 | 198.47 (197.37 / 200.02) | 184.57 (184.15 / 185.24) | 50.17 |
| tensorrt-fp16 | 1 | 0.050788 | 0/36 | 51.87 (51.33 / 52.74) | 43.55 (43.20 / 44.00) | 51.81 |
| tensorrt-fp16 | 2 | 0.050788 | 0/36 | 97.73 (96.92 / 98.79) | 84.44 (84.09 / 85.24) | 52.03 |
| tensorrt-fp16-layernorm | 1 | 0.754630 | 0/36 | 51.84 (51.26 / 52.83) | 43.49 (43.14 / 44.00) | 49.92 |
| tensorrt-fp16-layernorm | 2 | 0.754630 | 0/36 | 97.35 (96.75 / 98.81) | 84.21 (83.98 / 85.09) | 53.28 |
| autocast | 1 | 0.990701 | 34/36 | 61.96 (61.05 / 63.14) | 47.21 (46.97 / 47.63) | 59.52 |
| autocast | 2 | 0.990701 | 34/36 | 118.87 (118.05 / 120.35) | 94.44 (94.22 / 95.31) | 44.80 |
| attention-fp32 | 1 | 0.993901 | 34/36 | 53.23 (52.60 / 54.46) | 39.03 (38.83 / 39.45) | 60.66 |
| attention-fp32 | 2 | 0.993901 | 34/36 | 102.72 (101.94 / 103.48) | 78.30 (78.15 / 78.63) | 43.45 |
| decoder-fp32 | 1 | 0.993889 | 34/36 | 59.79 (58.93 / 61.26) | 45.69 (45.51 / 46.12) | 55.97 |
| decoder-fp32 | 2 | 0.993889 | 34/36 | 115.63 (114.56 / 116.98) | 90.97 (90.72 / 91.98) | 46.85 |
| last4-fp32 | 1 | 0.993970 | 34/36 | 66.78 (66.03 / 68.14) | 52.59 (52.34 / 53.13) | 66.09 |
| last4-fp32 | 2 | 0.993970 | 34/36 | 129.23 (128.30 / 130.61) | 104.70 (104.42 / 105.69) | 50.16 |
| early-mlp-fp16 | 1 | 0.842791 | 30/36 | 97.08 (95.91 / 100.18) | 82.28 (81.96 / 82.72) | 54.77 |
| early-mlp-fp16 | 2 | 0.842791 | 30/36 | 188.62 (187.52 / 190.43) | 163.80 (163.43 / 164.60) | 50.12 |

## 量測方法

- 測試集沿用 #36 的 36 個案例，包含 30 個 N=1 與 6 個 N=2。逐案例用 PyTorch 純 FP32 的輸出遮罩計算像素一致率。達標條件為每個案例皆 ≥ 0.999。
- 每個案例暖機 3 次並記錄 10 次。依 N 合併同組樣本，以線性插值回報中位數、p10 與 p90。各配置串行量測。端到端包含前處理、推論及後處理，排除影像讀取與寫檔。Rust session 計時範圍是 `session.run`，包含預設的 CPU／GPU 資料搬移。PyTorch 對應欄採用既有 API 的 `prompt()` 壁鐘時間，計時邊界與 Rust session 有差異。
- TensorRT 對照組使用 ORT TensorRT EP 的冷快取建置時間，取自 TensorRT EP 日誌。強型別組計時範圍為 TensorRT API 的 `build_serialized_network`。正式延遲樣本使用已建妥的 engine。
- 環境為 WSL2、GeForce RTX 5070 Ti、PyTorch 2.7.1+cu128、ORT 1.31.1、TensorRT 10.16.1.11。量測前以 `nvidia-smi` 確認 GPU 空閒。TensorRT 關閉 TF32，PyTorch 純 FP32 基準也關閉 TF32。

## 精度配置

| 配置 | FP16 範圍 |
|---|---|
| `torch-autocast` | PyTorch CUDA autocast，作用範圍為模型 forward，模型返回的預測轉為 FP32 後沿用既有後處理。 |
| `tensorrt` | FP32 對照，TensorRT EP 不啟用 FP16。 |
| `tensorrt-fp16` | 全圖開放 TensorRT 選用 FP16。 |
| `tensorrt-fp16-layernorm` | 同全圖 FP16，啟用 ORT 的 LayerNorm FP32 fallback。此選項保留 LayerNorm 分解中的 Pow／Reduce 為 FP32。 |
| `autocast` | 啟發自 PyTorch autocast。在 ONNX 為 MatMul、Gemm、Conv 指定 FP16 輸入與輸出型別，其餘運算以原值型別執行。 |
| `attention-fp32` | 在上組基礎上保留 QK 與 AV 的 MatMul 為 FP32。 |
| `decoder-fp32` | 再保留整個 decoder head 為 FP32。 |
| `last4-fp32` | 再保留 encoder 最後 4 個 block 為 FP32。 |
| `early-mlp-fp16` | 僅 encoder 前 12 個 block 的 MLP MatMul 使用 FP16。整個 attention、patch embedding 和 decoder 保留 FP32。 |

兩種 N 的 PyTorch forward dtype 追蹤都觀察到 52 次 `native_layer_norm` 為 FP32，24 次 Softmax 的輸出為 FP32。decoder LayerNorm 的通道平均仍是 FP16，平方與後續的變異數平均為 FP32。N=2 的 feature ensemble 另有 24 次 FP16 平均。線性層的 `addmm`、attention 的 `bmm` 與卷積使用 FP16 輸入及輸出。追蹤原始資料在 `autocast-ops.json`，計時執行不掛追蹤。

混合配置在 TensorRT 10 的 strongly typed network 使用顯式 Cast。FP16 運算的輸出以 Cast 恢復 FP32 後再接入後續節點，因此 Softmax、LayerNorm、reduction 與殘差加法保留原圖的 FP32 張量型別。這是從 PyTorch autocast 的運算分工推導的配置。PyTorch 與 TensorRT 各自決定 kernel、累加精度與融合方式。Rust 透過 TensorRT EP 的 EPContext 讀取序列化 engine，沿用既有前後處理及延遲迴圈。

## 重現

先備妥 #35 的 `data/testset`、`output/onnx/seggpt_n{1,2}.onnx`、`output/torch-fp32`、模型權重、`seggpt-rust-spike:local` 及 TensorRT 10.16.1.11 動態函式庫。從 repo 根目錄執行以下命令。預設從 checkout 往上尋找測試集，也可設定 `SEGGPT_WORKSPACE`。若 TensorRT 函式庫目錄與 recipe 預設不同，設定 `SEGGPT_TRT10_LIB_DIR` 為容器內含 `libnvinfer.so.10` 的路徑。

```bash
j() { just --justfile tools/fp16_mixed/justfile "$@"; }
j test
j bindings
j build
j torch
j torch --trace
j trt autocast
j trt tensorrt
j trt tensorrt-fp16
j trt tensorrt-fp16-layernorm
j trt attention-fp32
j trt decoder-fp32
j trt last4-fp32
j trt early-mlp-fp16
j summary torch-autocast tensorrt tensorrt-fp16 tensorrt-fp16-layernorm autocast attention-fp32 decoder-fp32 last4-fp32 early-mlp-fp16
```

原始結果、逐案例一致率、建置紀錄、精度清單及彙整表位於 `output/fp16-mixed/`。序列化 engine 保留在工作區的 `.cache/fp16-mixed/`。
