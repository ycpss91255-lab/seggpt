# SegGPT 的 TensorRT FP16 與混合精度

## 結論

在 WSL2 的 RTX 5070 Ti 上，本輪 TensorRT 混合配置皆未同時達成 **36/36 案例一致率 ≥ 0.999** 和 N=1 端到端延遲明顯低於 105 ms 的目標。建議目前 Rust 部署採用 ORT TensorRT EP FP32。它通過 36/36，N=1 端到端中位數為 100.61 ms。

最接近驗收的混合配置是 `last4-fp32`，通過 34/36，最低一致率 0.993970，距門檻 0.005030（0.503 個百分點）。未達標案例為 `india-n1`（0.993970）及 `breakdance-n1`（0.998963）。其 N=1 端到端中位數為 68.19 ms，較同路徑 `strong-fp32` 的 106.44 ms 低 35.9%。此差距包含 engine tactic 與融合的影響。`strong-fp32` 的 N=2 一致率出現退化，N=2 耗時只報告實測值。

PyTorch FP16 autocast 通過 36/36，最低一致率 0.999517。追蹤顯示 autocast 在本模型中也會讓部分加法、GELU 與通道平均使用 FP16。TensorRT 的逐節點 Cast 配置採相近的分工，其數值行為仍須驗證。全 FP32 的自建控制組重現了 `early-mlp-fp16` 的六個 N=2 失敗，顯示較差的結果有建置／執行路徑因素。

Jetson AGX Orin 的一致率、延遲、engine 建置時間與記憶體需實機量測。 [#41 實機驗證](https://github.com/ycpss91255-lab/seggpt/issues/41)

## 結果

| 配置 | N | 最低一致率（全測試集） | 達標（全測試集） | 端到端 ms（p10 / p90） | Session ms（p10 / p90） | Engine 建置 s |
|---|---:|---:|---:|---:|---:|---:|
| torch-autocast | 1 | 0.999517 | 36/36 | 95.54 (93.19 / 110.92) | 94.85 (92.66 / 110.29) | — |
| torch-autocast | 2 | 0.999517 | 36/36 | 163.65 (161.47 / 165.88) | 163.04 (160.89 / 165.22) | — |
| tensorrt | 1 | 0.999998 | 36/36 | 100.61 (99.94 / 101.79) | 91.93 (91.59 / 92.57) | 45.40 |
| tensorrt | 2 | 0.999998 | 36/36 | 198.98 (197.67 / 201.34) | 184.60 (184.14 / 185.54) | 51.76 |
| tensorrt-fp16 | 1 | 0.050759 | 0/36 | 51.99 (51.40 / 52.94) | 43.59 (43.31 / 44.10) | 52.98 |
| tensorrt-fp16 | 2 | 0.050759 | 0/36 | 97.72 (96.96 / 99.45) | 84.40 (84.08 / 85.43) | 53.14 |
| tensorrt-fp16-layernorm | 1 | 0.753906 | 0/36 | 51.50 (50.93 / 52.25) | 43.19 (42.90 / 43.66) | 49.72 |
| tensorrt-fp16-layernorm | 2 | 0.753906 | 0/36 | 98.27 (97.42 / 99.46) | 84.76 (84.24 / 85.49) | 51.76 |
| strong-fp32 | 1 | 0.842795 | 30/36 | 106.44 (105.47 / 108.40) | 91.76 (91.43 / 92.25) | 43.74 |
| strong-fp32 | 2 | 0.842795 | 30/36 | 208.85 (207.76 / 210.18) | 183.75 (183.46 / 184.62) | 51.23 |
| autocast | 1 | 0.990701 | 34/36 | 61.09 (60.51 / 61.94) | 47.03 (46.86 / 47.52) | 65.64 |
| autocast | 2 | 0.990701 | 34/36 | 118.46 (117.71 / 119.60) | 94.39 (94.21 / 95.16) | 44.54 |
| attention-fp32 | 1 | 0.993901 | 34/36 | 53.81 (52.65 / 54.89) | 39.32 (38.92 / 39.74) | 64.27 |
| attention-fp32 | 2 | 0.993901 | 34/36 | 102.20 (101.39 / 103.33) | 77.88 (77.60 / 78.58) | 43.96 |
| decoder-fp32 | 1 | 0.993889 | 34/36 | 60.63 (59.77 / 61.61) | 45.80 (45.55 / 46.28) | 55.51 |
| decoder-fp32 | 2 | 0.993889 | 34/36 | 115.14 (114.42 / 116.62) | 90.94 (90.73 / 91.78) | 48.05 |
| last4-fp32 | 1 | 0.993970 | 34/36 | 68.19 (67.40 / 69.19) | 53.10 (52.88 / 53.57) | 63.53 |
| last4-fp32 | 2 | 0.993970 | 34/36 | 129.81 (128.70 / 133.16) | 104.96 (104.61 / 106.05) | 51.50 |
| early-mlp-fp16 | 1 | 0.842791 | 30/36 | 97.23 (96.27 / 99.12) | 82.23 (81.88 / 82.66) | 60.90 |
| early-mlp-fp16 | 2 | 0.842791 | 30/36 | 190.84 (188.63 / 193.37) | 164.36 (163.69 / 165.29) | 51.21 |

## TensorRT engine 精度查核

`layer-info-n{1,2}.json` 保留 IEngineInspector 原始逐層 JSON，另列 engine 的 profiling 詳細度及輸入輸出型別。`layer-audit-n{1,2}.json` 以 ONNX metadata 對應指定算子、記下實際層名稱及可見精度。FP16／FP32 層數依可見的浮點輸入輸出格式計算。兩種精度都出現時列為混合。無浮點格式資料時列為未知。

自建 engine 使用 `DETAILED`，可查核張量格式與 tactic。融合層可顯示邊界格式，內部算子與累加器的精度仍可能無法逐一判定。以 `early-mlp-fp16` 的 N=2 為例，`/model/blocks.0/mlp/fc1/MatMul` 對應 `gemm`，可見張量格式皆為 `Half`，tactic 名稱含 `f16f16`。這是指定精度在執行 engine 中可觀察的證據。

`autocast` 的 N=1 engine 中，decoder 的 `/model/decoder_pred/decoder_pred.1/Pow` 與前後 Cast、通道平均等算子融合進 `__myl_CastMeanSubMulMeanAddSqrtDivMulMulAddDivErfAddMulMulCast_myl0_351`。此層的外部張量皆顯示 `Half`，原本要求保留 FP32 的 Pow 沒有可單獨查核的層。此處的 FP16 統計描述融合邊界，Pow 的實際算術精度未能判定。第一個 attention Softmax 也被拆入兩個具有混合格式邊界的融合 kernel。

ORT 1.31.1 TensorRT EP 的對照組使用預建 provider。即使開啟 `trt_detailed_build_log`，其序列化 engine 的 Inspector 詳細度仍為 `LAYER_NAMES_ONLY`。這些 engine 的原始 JSON 會列出層名，層精度標為未知。這份資料無法給出 ORT EP 對照組的 FP16／FP32 層數。

| 配置 | N | FP16 邊界層 | FP32 邊界層 | 混合邊界層 | 未知 | 有 FP16 邊界的指定算子 |
|---|---:|---:|---:|---:|---:|---:|
| tensorrt | 1 | — | — | — | 377 | — |
| tensorrt | 2 | — | — | — | 419 | — |
| tensorrt-fp16 | 1 | — | — | — | 350 | — |
| tensorrt-fp16 | 2 | — | — | — | 392 | — |
| tensorrt-fp16-layernorm | 1 | — | — | — | 350 | — |
| tensorrt-fp16-layernorm | 2 | — | — | — | 392 | — |
| strong-fp32 | 1 | 0 | 379 | 0 | 2 | — |
| strong-fp32 | 2 | 0 | 400 | 0 | 2 | — |
| autocast | 1 | 112 | 50 | 191 | 2 | 149/149 |
| autocast | 2 | 175 | 52 | 170 | 2 | 149/149 |
| attention-fp32 | 1 | 64 | 167 | 122 | 2 | 101/101 |
| attention-fp32 | 2 | 127 | 168 | 122 | 2 | 101/101 |
| decoder-fp32 | 1 | 59 | 177 | 120 | 2 | 98/98 |
| decoder-fp32 | 2 | 122 | 177 | 120 | 2 | 98/98 |
| last4-fp32 | 1 | 51 | 209 | 100 | 2 | 82/82 |
| last4-fp32 | 2 | 102 | 213 | 100 | 2 | 82/82 |
| early-mlp-fp16 | 1 | 27 | 319 | 24 | 2 | 24/24 |
| early-mlp-fp16 | 2 | 36 | 340 | 24 | 2 | 24/24 |

表格採用 audit 的可見張量邊界分類，包含融合層可見的格式。`layer-info` 也保留另外計數的融合類別。所有自建混合組指定的 MatMul／Conv 都在對應 metadata 中找到 FP16 邊界。這些證據覆蓋可見的執行格式，融合內部仍以上述限制為準。

## early-mlp-fp16 的 N=2 退化

`strong-fp32` 與 `early-mlp-fp16` 都透過相同的自建 TensorRT engine／Rust EPContext 讀取同一份 ONNX，前者不插入縮窄精度的 Cast。兩組 30 個 N=1 案例皆達標，同一批 6 個 N=2 案例皆未達標。最差的 `bike-packing-n2` 在全 FP32 為 0.842795，在 early MLP 為 0.842791。此案例兩組未反正規化的原始預測，逐值絕對差平均為 0.000559。另一個案例 `breakdance-n2` 的遮罩一致率在兩組皆為 0.927701，原始預測的逐值絕對差平均為 0.00000782。

Inspector 在 early MLP 的兩顆 engine 都找到所有 24 個指定 MatMul 的 FP16 張量邊界，也在 `strong-fp32` 的兩顆 engine 都觀察到零個 FP16 張量邊界。大幅退化已發生在全 FP32 的自建路徑，early MLP 沒有新增未達標案例。相同模型和測試集在 ORT TensorRT EP FP32 路徑為 36/36。這次比較把問題定位到建置／執行路徑的差異，尚不足以判定是 parser、圖最佳化、tactic 或融合中的哪一環。逐案例差值與非有限值統計在 `early-mlp-fp16/vs-strong-fp32.json`。

## 量測方法

- 測試集沿用 #36 的 36 個案例，包含 30 個 N=1 與 6 個 N=2。逐案例用 PyTorch 純 FP32 的輸出遮罩計算像素一致率。達標條件為每個案例皆 ≥ 0.999。
- 每個案例暖機 3 次並記錄 10 次。依 N 合併同組樣本，以線性插值回報中位數、p10 與 p90。各配置串行量測。端到端包含前處理、推論及後處理，排除影像讀取與寫檔。Rust session 計時範圍是 `session.run`，包含預設的 CPU／GPU 資料搬移。PyTorch 對應欄採用既有 API 的 `prompt()` 壁鐘時間，計時邊界與 Rust session 有差異。PyTorch 與 Rust 的端到端耗時也分別來自不同 API，表中的 PyTorch 延遲僅作該管線的基準。TensorRT 混合精度的速度差異以同為自建 engine／EPContext 的 `strong-fp32` 為對照。
- TensorRT 對照組使用 ORT TensorRT EP 的冷快取建置時間，取自 TensorRT EP 日誌。強型別組計時範圍為 TensorRT API 的 `build_serialized_network`。正式延遲樣本使用已建妥的 engine。
- 環境為 WSL2、GeForce RTX 5070 Ti、PyTorch 2.7.1+cu128、ORT 1.31.1、TensorRT 10.16.1.11。每組啟動前以 `nvidia-smi` 確認 GPU 空閒，完整快照保存在各配置的 `nvidia-smi.log`。TensorRT 關閉 TF32，PyTorch 純 FP32 基準也關閉 TF32。

## 精度配置

| 配置 | FP16 範圍 |
|---|---|
| `torch-autocast` | PyTorch CUDA autocast，作用範圍為模型 forward，模型返回的預測轉為 FP32 後沿用既有後處理。 |
| `tensorrt` | FP32 對照，TensorRT EP 不啟用 FP16。 |
| `strong-fp32` | 使用與混合組相同的強型別 parser、builder 與 Rust EPContext，原圖的 FP32 浮點張量維持 FP32。 |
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
j trt strong-fp32
j trt early-mlp-fp16
j trt tensorrt
j trt tensorrt-fp16
j trt tensorrt-fp16-layernorm
j trt autocast
j trt attention-fp32
j trt decoder-fp32
j trt last4-fp32
j torch
j torch --trace
j summary torch-autocast tensorrt tensorrt-fp16 tensorrt-fp16-layernorm strong-fp32 autocast attention-fp32 decoder-fp32 last4-fp32 early-mlp-fp16
j diagnose
j audit tensorrt tensorrt-fp16 tensorrt-fp16-layernorm strong-fp32 autocast attention-fp32 decoder-fp32 last4-fp32 early-mlp-fp16
```

原始結果、逐案例一致率、建置紀錄、`layer-info-n{1,2}.json`、`layer-audit-n{1,2}.json`、精度清單及彙整表位於 `output/fp16-mixed/`。序列化 engine 保存在固定的 `.cache/fp16-mixed/engines/<config>/`。重跑同一組時，該配置的 engine 會冷建置。
