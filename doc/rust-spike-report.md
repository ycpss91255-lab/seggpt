# SegGPT Rust 推論可行性報告

**可以將 SegGPT 的推論後端重構為 Rust，建議以固定 prompt 數的 ONNX 與 ORT TensorRT EP FP32 部署。** RTX 5070 Ti／WSL2 上的單一二值遮罩管線已通過對 PyTorch FP32 的逐案例驗證。上線前須補齊既有 API 與多類別行為、驗證映像與 CI，並在目標 Jetson 上確認 ORT／CUDA／TensorRT 相容性、精度、延遲與記憶體預算。[Rust ORT](rust-ort.md)、[混合精度](fp16-mixed.md)、[#41 實機驗證](https://github.com/ycpss91255-lab/seggpt/issues/41)

在 #44 的基線中，Rust 受測配置的閒置 RSS 高於精簡 Python，TensorRT 空 cache 也拉長冷啟動。#54 的實驗顯示，閒置 RSS 差額主要來自 ORT 建立 session 時使用的暫存權重副本，其釋放後的頁面仍駐留在 heap。正式 Rust runtime 在 Linux glibc 上預設於 session 載入後呼叫 `malloc_trim` 回收頁面，TensorRT 部署則採用離線預建的 EPContext engine。正式 CUDA 與預建 TensorRT 的閒置及觀測峰值 RSS 均低於同輪精簡 Python。[Rust 記憶體與冷啟動](rust-memory.md)

## ONNX 匯出與遮罩一致率

#35 依 prompt 數分別匯出 N=1、2、4、8 的 ONNX。多 prompt 圖保留 feature ensemble。精度集為 DAVIS 2017 val 的 35 個案例（30 個 N=1、5 個 N=2），加上 1 個 N=2 的 hmbb 回歸案例，共 36 個。原本 35 張私有基準在此環境不可取得。輸入統一存為 PNG。像素一致率以每個案例相同遮罩像素的比例計算，逐案例門檻為 ≥ 0.999。來源為 `output/compare/summary.md`、`output/gh/testset.md`、`output/rust-compare/summary.md` 與 [#38](https://github.com/ycpss91255-lab/seggpt/issues/38)。

下表每對數值依 N=1／N=2 排列。IoU 先逐案例計算，再在各組取平均。來源為 `output/compare/summary.md`（#35 Python ORT 驗證）與 `output/rust-compare/summary.md`（#36 完整比對）。

| 路徑 | 達標數 | 最低像素一致率 | 對 FP32 平均 IoU | 對 GT 平均 IoU |
| --- | --- | --- | --- | --- |
| PyTorch FP32 | 30/30 ／ 6/6 | 1 ／ 1 | 1 ／ 1 | 0.65403955 ／ 0.73050268 |
| PyTorch TF32 | 30/30 ／ 6/6 | 0.99914374 ／ 0.99993169 | 0.99869128 ／ 0.9996636 | 0.65418398 ／ 0.73039564 |
| Python ORT CUDA FP32 | 30/30 ／ 6/6 | 0.99999756 ／ 1 | 0.99999972 ／ 1 | 0.65403955 ／ 0.73050268 |
| Rust CUDA FP32 | 30/30 ／ 6/6 | 0.99999756 ／ 1 | 0.99999972 ／ 1 | 0.65403955 ／ 0.73050268 |
| Rust CUDA-TF32 | 30/30 ／ 6/6 | 0.99986583 ／ 0.99987802 | 0.9994232 ／ 0.9996573 | 0.65390349 ／ 0.73036661 |
| Rust TensorRT EP FP32 | 30/30 ／ 6/6 | 0.99999756 ／ 1 | 0.99999972 ／ 1 | 0.65403955 ／ 0.73050268 |

各路徑皆通過 36/36，hmbb 的 GT IoU 皆為 0.93838305，通過 > 0.9 門檻。三條 Rust 路徑的前處理皆與 Python 一致（30/30、6/6）。Python ORT 的原始預測最大絕對差為 0.0005491972／0.00035643578。逐案例數值見 `output/compare/summary.json` 與 `output/rust-compare/summary.json`，組別數值見各自的 Markdown 摘要。

## 桌機推論延遲

RTX 5070 Ti／WSL2 的 #36 交錯 sweep 以同一案例重複 prompt，採用預建 TensorRT engine。每案例每輪暖機 3 次、記錄 10 次，再依 N 合併樣本取中位數。端到端涵蓋前處理、推論與後處理，排除檔案 I/O、模型與 session 載入。PyTorch 計時來自 `SegGPTBackend.infer()`，Rust 從已解碼影像開始。下表單位為 ms，精度沿用摘要的小數位。來源為 `output/rust-compare/summary.md` 的「Prompt 數量 sweep」及 [量測方法](rust-ort.md)。

| N | PyTorch FP32 | PyTorch TF32 | Rust CUDA FP32 | Rust CUDA-TF32 | Rust TensorRT EP FP32 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 203.64373 | 109.27239 | 121.24663 | 101.01804 | 104.81914 |
| 2 | 456.58774 | 202.96988 | 239.03203 | 199.71373 | 204.75874 |
| 4 | 896.72011 | 383.36414 | 474.58425 | 399.19689 | 404.51485 |
| 8 | 1720.4242 | 751.43452 | 1036.1283 | 884.83619 | 799.4768 |

同為 ORT CUDA FP32 時，Python 與 Rust 在正式案例組的 `session.run` 分別為 113.43079／113.77448 ms（N=1）與 225.78754／225.6516 ms（N=2），兩組的 p10–p90 都重疊。切換至 TensorRT 後，Rust FP32 的端到端 sweep 在各 N 均縮短。與 PyTorch TF32 的相對表現則隨 N 改變。來源為 `output/rust-compare/summary.md`。

## FP16 與混合精度（#48）

PyTorch CUDA autocast 僅包住模型 forward，輸出恢復 FP32 後沿用既有後處理。它通過 36/36，最低一致率 0.999517。TensorRT 全圖開放 FP16、以及加上 LayerNorm FP32 fallback 的版本，均為 0/36。強型別 TensorRT 以顯式 Cast 指定算子張量精度，透過 EPContext 載入序列化 engine。TensorRT 的融合層可由 Inspector 查核可見的張量精度，融合內部算術仍有觀測限制。仿 autocast、attention-fp32、decoder-fp32、last4-fp32 各通過 34/36。來源為 [混合精度實驗](fp16-mixed.md) 與 `output/fp16-mixed/summary.md`。

下表為 #48 正式案例端到端中位數（ms），採同一份實驗摘要中的對照組。來源為 `output/fp16-mixed/summary.md`。

| 路徑 | 達標數 | 最低一致率 | N=1 | N=2 |
| --- | ---: | ---: | ---: | ---: |
| PyTorch autocast | 36/36 | 0.999517 | 95.54 | 163.65 |
| ORT TensorRT EP FP32 | 36/36 | 0.999998 | 100.61 | 198.98 |
| strong-fp32 | 36/36 | 0.999998 | 108.71 | 214.80 |
| early-mlp-fp16 | 36/36 | 0.999114 | 96.39 | 188.78 |

`early-mlp-fp16` 只將 encoder 前 12 個 block 的 MLP 線性層降為 FP16，attention、patch embedding 與 decoder 保留 FP32。它對現行 ORT TensorRT EP FP32 的端到端改善為 4.2%／5.1%，最低一致率距門檻僅 0.000114。**部署維持 ORT TensorRT EP FP32**，混合配置可留作桌機選項並在目標硬體重驗。來源為 [混合精度實驗](fp16-mixed.md)。

## 部署比較（#44）

冷啟動是新程序啟動至首次推論及後處理完成，扣除閒置採樣的握手等待。RSS 在模型初始化後、送入請求前取樣。採同一個 DAVIS N=1 FP32 案例，各模式取 3 輪中位數。上游 Conda 為參考，精簡 Python 於另一時段採相同規則量測。三者掛載模型與資料。來源為 [部署量測](deploy-quant.md)、`output/i44/summary.md` 與 `output/i44/runtime{,-python-slim}.json`。

| 指標 | 上游 Conda | 精簡 Python | Rust |
| --- | ---: | ---: | --- |
| Docker 本機占用（GB） | 12.249 | 10.579 | 6.149 |
| Docker 壓縮內容（GB） | 4.29 | 3.9 | 2.37 |
| 語言層依賴盤點 | 134 個 pip 可見套件 | 48 個 pip 可見套件 | 26 個唯一 normal crate，含本體 |
| 冷啟動（秒） | 24.95 | 24.94 | CUDA 9.24／TensorRT 空 cache 58.96／有 cache 16.42 |
| 閒置 host RSS（MiB） | 812.07 | 767.98 | CUDA 1625.45／TensorRT 空 cache 7497.45／有 cache 5677.50 |
| Trivy CVE／公告 | 7642／7645 | 246／264 | 24／24 |
| pip-audit 或 cargo-audit CVE／公告 | 98／100 | 0／0 | 0／0 |

依賴數的盤點單位不同。Trivy 使用同一快照，Python 映像涵蓋可辨識的 OS 和語言套件，Rust 命中來自 OS 套件。手動複製的 ORT、CUDA、cuDNN、TensorRT 函式庫有辨識缺口。pip-audit 分別覆蓋 Conda 的 126/134 與精簡 Python 的 46/48，後者跳過 CUDA 版 torch 與 torchvision。cargo-audit 涵蓋 46 筆 lockfile 依賴。來源為 [部署掃描口徑](deploy-quant.md) 與 `output/i44/summary.md`。

離線模型載入 PoC 以本地標記為觀測值。一般 pickle 模式的 `torch.load` 產生標記 1/1，`weights_only=True` 拒絕 callback（0/1），`onnx.load` 加模型檢查也為 0/1。Rust runtime 可移除 Python，應用 crate 的 `src/**/*.rs` 掃描有 0 行命中 `unsafe`；其相依 crate、ORT、CUDA、cuDNN 與 TensorRT 仍有各自的原生程式碼與安全邊界。來源為 [模型載入與記憶體安全量測](deploy-quant.md)、`output/i44/model-load.json` 與 `output/i44/project-unsafe.txt`。

## 阻礙與處理

- #35 無法取得舊私有測試圖，改採可重現的 DAVIS val 與 hmbb。Rust 前處理對齊 OpenCV 的 resize 與最近鄰規則，後處理對齊 PyTorch 的截斷、resize 與遮罩閾值。以 golden 與 preproc dump 驗證。[Rust ORT](rust-ort.md)、`output/gh/testset.md`、`output/gh/i36-supervisor-summary-review.md`
- WSL2 的 rootless GPU 路徑使用 `/dev/dxg` 及 WSL 函式庫。原 image 的 TensorRT EP 曾因缺少 `libnvinfer.so.10` 載入失敗，改用 NVIDIA 官方 CUDA 13 TensorRT 10.16.1.11 wheel。Rust 釘版工具鏈存於 workspace cache，停用 CPU EP fallback，另以 ORT profile 驗證 TensorRT 確有節點執行。[Rust ORT](rust-ort.md)、`output/rust-tensorrt/profiles/summary.json`
- 大 N 的 CUDA workspace 壓力以按需擴張 arena 和 cuDNN heuristic 處理。N=8 使用 15 GiB arena 上限並關閉最大 cuDNN workspace。正式量測採交錯排程，以 GPU 閒置、engine 已建好、關閉 profiling 的條件採樣。[Rust ORT](rust-ort.md)
- TensorRT 10.16.1.11 直接建置 N=2 原圖時，舊強型別 FP32 engine 的 6 個案例皆未達標，最低 0.842795。ORT CPU 原圖結果正確，直接執行 engine 與 EPContext 結果相同。修正是在強型別 builder 前對 N=2 先做 ORT CPU `ORT_ENABLE_BASIC`。消融顯示停用常數摺疊仍重現，保留常數摺疊即恢復，具體觸發節點尚未定位。修正後 6 個 N=2 案例皆為 1.0，並加入硬體回歸檢查。[N=2 建置修正](fp16-mixed.md#n2-強型別建置修正)、`output/fp16-mixed/n2-diagnostic/ablation.log`

## 後續與 Jetson 驗收

- [Rust 推論 API 與雙模式驗收](rust-api-parity.md) 記錄 #39 的多類別、`class_id`、忽略類別、固定 N 選圖及 PyTorch FP32 逐案例比對。
- [#40 Rust image 與 CI](https://github.com/ycpss91255-lab/seggpt/issues/40) 固定 runtime 函式庫組合，建立容器與 CI 驗證，將 engine cache 策略納入部署。
- **需實機**。Jetson AGX Orin／JetPack 上驗證 aarch64 ORT GPU（CUDA EP、TensorRT EP）與 Rust `load-dynamic`、L4T 容器與驅動相容性，並以 profiling 確認 GPU provider 執行。依 #37 調查選擇相容的 ORT 原始碼建置或套件。[#37 路徑調查](https://github.com/ycpss91255-lab/seggpt/issues/37)、[#41 實機驗證](https://github.com/ycpss91255-lab/seggpt/issues/41)
- **需實機**。同台 Jetson 跑 PyTorch FP32／TF32、ORT CUDA／TensorRT 的遮罩一致率、GT IoU、端到端延遲及 prompt 數 sweep。逐案例要求對 FP32 ≥ 0.999；歷史 TF32 516 ms 來自不同測試集，供參考。重驗 FP16、混合精度及常數摺疊回歸。[#41 實機驗證](https://github.com/ycpss91255-lab/seggpt/issues/41)、[混合精度實驗](fp16-mixed.md)
- **需實機**。記錄 ORT 建置資源、TensorRT engine 建置時間與大小、有無 cache 的首推時間、閒置及推論峰值記憶體、原生 Linux GPU／統一記憶體採樣。Jetson 及原生 Linux 的數值留待目標環境量測。[#37 路徑調查](https://github.com/ycpss91255-lab/seggpt/issues/37)、[#41 實機驗證](https://github.com/ycpss91255-lab/seggpt/issues/41)

## 重現

從 repo 根目錄執行。備妥 workspace 資料、模型權重、`seggpt-rust-spike:local` 及容器內 TensorRT 動態函式庫。依 [Rust ORT](rust-ort.md) 設定 `SEGGPT_WORKSPACE`、`SEGGPT_TRT10_LIB_DIR` 與 `ONNX_CHECKOUT`。重跑前保留舊輸出，並確認 GPU 閒置。#35 指令來源為 `output/compare/summary.md`。

```sh
spike() { just -f tools/spike/justfile "$@"; }
spike onnx-test
spike onnx-testset
for n in 1 2 4 8; do spike onnx-export "$n"; done
spike onnx-torch-ref fp32
spike onnx-torch-ref tf32
spike onnx-ort-py
for n in 1 2 4 8; do
  spike onnx-torch-ref fp32 --sweep --n "$n"
  spike onnx-torch-ref tf32 --sweep --n "$n"
  spike onnx-ort-py --sweep --n "$n"
done
spike onnx-compare

just -f rust/justfile test
just -f rust/justfile test-gpu
just -f rust/justfile test-tensorrt
just -f rust/justfile bench "$ONNX_CHECKOUT"
SEGGPT_BENCH_ROUNDS=/ws/output/rust-interleaved just -f rust/justfile compare
```

#48 重現入口見 [混合精度實驗](fp16-mixed.md)。

```sh
mixed() { just -f tools/fp16_mixed/justfile "$@"; }
mixed test
mixed build
mixed torch
for mode in tensorrt tensorrt-fp16 tensorrt-fp16-layernorm strong-fp32 autocast attention-fp32 decoder-fp32 last4-fp32 early-mlp-fp16; do
  mixed trt "$mode"
done
mixed strong-fp32-check
mixed summary torch-autocast tensorrt tensorrt-fp16 tensorrt-fp16-layernorm strong-fp32 autocast attention-fp32 decoder-fp32 last4-fp32 early-mlp-fp16
```

#44 的完整重現見 [部署與安全量測](deploy-quant.md)。建置及冷啟動 recipe 會產生或運行部署比較用映像，掃描步驟也需要原量測工具環境。用既有產物重新製表的入口如下。

```sh
just deploy-quant-report
```
