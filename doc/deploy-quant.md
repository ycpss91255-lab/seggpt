# SegGPT 部署與安全量測

2026-12-03（臺北時間）於 WSL2、RTX 5070 Ti 16 GiB、linux/amd64 執行。Python 使用 PyTorch 2.7.1+cu128 的 `SegGPTBackend`。repo 的 FastAPI runtime stage 尚未啟用，本次映像直接啟動 backend，未包含 HTTP 服務。Rust 使用 #43 的 `857095f93e440d23160f073ec117834131214219`、`ort 2.0.0-rc.15` 和 ONNX Runtime 1.31.1。

## 映像大小與依賴（基線不對等）

| 量測項目 | Python 上游 PyTorch／Conda | Rust Ubuntu／手選函式庫 |
| --- | ---: | ---: |
| Docker 本機映像大小（`docker image inspect` 的 Size） | 12.249 GB | 6.149 GB |
| Docker 回報的壓縮內容大小（`docker image ls`，四捨五入） | 4.29 GB | 2.37 GB |
| 語言套件盤點（範圍不同，不可直接比值） | 134 個 pip 可見套件，含 Conda 工具與遷移依賴 | 26 個唯一 normal crate，含本體與 25 個依賴，排除 dev/build |

兩個大小分別衡量上游含 Conda 的 runtime 與手工裁切的 runtime，無法用來推算等效最小映像的大小差距。模型權重與影像以相同的 workspace 掛載提供。Python 使用上游 PyTorch CUDA runtime，保留其 Conda 環境和隨附套件。Rust 映像以 Ubuntu 24.04 為底，包含已 strip 的執行檔及推論所需的共享函式庫，TensorRT engine 建置資源限定本次 GPU 的 Linux sm_120 與 PTX。

| 非零圖層（`docker history` 四捨五入值，十進位 GB） | Python | Rust |
| --- | ---: | ---: |
| OS 基底 | 0.0875 | 0.0877 |
| 系統原生套件 | 0.0314 | 0.000885 |
| 上游 Conda（含 PyTorch、CUDA、cuDNN） | 7.65 | — |
| 追加 Python 推論套件 | 0.190 | — |
| ORT | — | 0.314 |
| CUDA 13 與 cuDNN 9 | — | 2.16 |
| TensorRT 10 函式庫與 engine 建置資源 | — | 1.21 |
| 應用程式、設定、量測入口與上游其他小層 | <0.001 | 0.001 |

`docker history` 的圖層大小與 `docker image inspect` 的本機映像大小是不同欄位，分別照 Docker 回報列出。Python 需要 PyTorch/ATen、CUDA 12.8 和 cuDNN 9.7.1。Rust 需要 ORT、CUDA 13、cuDNN 9、TensorRT 10.16.1.11 和 Ubuntu 的 C/C++ runtime。兩邊都使用 WSL 掛載提供的 GPU 驅動。Rust crate 以 `cargo tree --edges normal` 的唯一名稱及版本計數，排除 dev/build 依賴。Python 計數是整個映像內 pip 可見的套件，包含 Conda 工具，未單獨計算推論依賴閉包。這列的兩個數字均未加上 apt/dpkg 系統套件或原生函式庫。

指令為 `just deploy-quant-build-rust`、`just deploy-quant-image python`、`just deploy-quant-image rust` 和 `just deploy-quant-inventory`。產物為 `output/i44/{python,rust}-image.json`、`{python,rust}-layers.jsonl`、`pip-list.json`、`cargo-tree.txt`、`python-native-versions.txt` 和 `*-native-libraries.txt`。

## 已知漏洞

2026-12-03 臺北時間的稽核以 `pip-audit 2.10.1` 和 `cargo-audit 0.23.0` 執行。

| 語言層稽核 | 唯一 CVE／去重公告 | 覆蓋範圍（均排除 OS 與原生函式庫） | 資料庫與嚴重度 |
| --- | ---: | --- | --- |
| pip-audit（PyPI） | 98／100 | 126/134 個 pip 可見套件，含整包 Conda 環境的套件管理工具。跳過 8 個：`torch`、`torchvision`、`torchaudio`（CUDA builds），以及 `conda`、`conda-build`、`conda-libmamba-solver`、`libmambapy`、`menuinst` | API 未提供快照版本或分級。98 個 CVE 與 100 筆公告均未分級，結果隨掃描時間變動 |
| cargo audit（RustSec） | 0／0 | 掃描 46 筆 lockfile 依賴，涵蓋此目標的 25 個 normal 依賴 crate。0 僅適用於本次 RustSec 掃描 | `95ffa3a6ea9f8b8b614bc6c85eff2937f9cc758b`，共 1,596 筆公告，各級 0，另有 `pin-project-lite 0.2.18` 的 yanked 警告 |

Python 的公告含 `pip`、`setuptools`、`wheel` 等套件管理或打包工具。日誌記錄的兩組 CVE 數適用於各自的語言層覆蓋範圍。

指令為 `just deploy-quant-audit`。產物為 `output/i44/{pip,cargo}-audit.json`、`audit-date.txt`、`rustsec-revision.txt` 和對應日誌。

### Trivy 映像掃描

Trivy 0.68.2 掃描同一對映像，映像 ID 已與 Docker inventory 核對。兩次掃描共用 DB schema 2，更新時間為 2026-12-02 19:16:36 UTC，掃描期間固定該資料庫。

| Trivy 可辨識範圍 | 唯一 CVE／去重公告 | 公告嚴重度 |
| --- | ---: | --- |
| Python 上游 PyTorch／Conda 映像，Ubuntu 22.04 與 Python 套件 | 7,642／7,645 | Critical 113、High 1,731、Medium 2,599、Low 3,202 |
| Rust Ubuntu 24.04／手選函式庫映像，Ubuntu 套件 | 24／24 | Critical 0、High 0、Medium 21、Low 3 |

Python 的 OS 套件層有 7,538 個唯一 CVE，其中 `linux-libc-dev` 產生 7,346 筆套件命中。這個套件提供 Linux userspace headers，命中數不能據以判定 WSL 正在執行的核心漏洞。這份掃描也沒有涵蓋 WSL 掛載驅動，手動複製且缺少可辨識套件資料的 ORT、CUDA、cuDNN、TensorRT 共享函式庫沒有完整覆蓋。Trivy 的結果依映像、可辨識的套件與資料庫版本而變動。

指令為 `bash tools/deploy_quant/scan-images.sh`。原始資料位於 `output/i44/trivy-{python,rust}.json`、`trivy-{python,rust}-image.txt`、`trivy-version.txt`、`trivy-date.txt` 和 `trivy-run.log`。映像封存檔與資料庫快取位於 workspace 的 `.cache/i44-trivy/`。

## 模型載入

在停用網路的容器內，以固定的本地 callback 寫入測試標記。把含 callback 的完整 `.pth` 位元組編碼後存入 ONNX metadata，再用 ONNX 1.19.1 載入並做模型檢查。

| 載入方式 | 本次建立標記 |
| --- | ---: |
| `torch.load(weights_only=False)` | 1/1 |
| `torch.load(weights_only=True)` | 0/1，拒絕 callback |
| `onnx.load` 與 `onnx.checker.check_model` | 0/1 |

結果描述兩種格式在這個載入案例的行為。ONNX 仍經由原生解析器及推論核心處理，原生函式庫涵蓋範圍見下一節。指令為 `just deploy-quant-load`，產物為 `output/i44/model-load.json`。

## 記憶體安全面

Rust crate 的 `src/**/*.rs` 有 **0 行**命中 `unsafe` 字詞。Cargo Geiger 0.13.0 掃描 25 個依賴 crate（另掃描本體），在其 `used` 分類中回報 609 個 unsafe functions、13,377 個 unsafe expressions、213 個 unsafe impl、10 個 unsafe traits、232 個 unsafe methods。這些是 Rust AST 節點數。工具另列 4 個使用過但未掃描的檔案，包括一個產生的 Rust 檔、兩份 README 及一個 ORT 資料檔，詳見 `used_but_not_scanned_files`。

ORT 的 session 和 operator、CUDA 與 cuDNN kernels、TensorRT parser/builder/runtime、系統 C/C++ runtime 仍在原生程式碼中。動態函式庫清單可以確認個別元件，但無法由清單推得執行指令占比。這次的 wall-clock、RSS 和 GPU 記憶體採樣沒有 CPU/GPU 指令對應資料，所以無法量出原生程式碼的執行占比。指令為 `just deploy-quant-audit` 和 `just deploy-quant-inventory`，產物為 `output/i44/project-unsafe.{txt,exit}`、`cargo-geiger.json`、`cargo-geiger-install.log`、`cargo-geiger.log` 和 `rust-native-libraries.txt`。

## 冷啟動與常駐記憶體

兩邊使用 DAVIS `bike-packing-n1`、N=1、FP32、關閉 TF32，從全新的容器程序載入模型並執行一次推論。量測用 Linux `/proc/<pid>/stat` 的工作程序啟動時間到首次推論及後處理完成，扣除閒置採樣時的握手等待。模型初始化後、送入請求前取閒置值。推論期間輪詢核心的 `statm` 與 WSL 可回報的 `nvidia-smi memory.used`，GPU 記憶體是全卡讀值。量測期間執行 `nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv` 只得到標頭，沒有可用的每程序數值。計時或採樣無法觀察到的瞬時記憶體峰值可能更高。TensorRT 空 cache 每輪新建專用目錄，再由新的程序重用該輪產出的 engine。磁碟與驅動的其他快取採執行時自然狀態。

| 中位數（每模式 3 輪） | Python | Rust CUDA | TensorRT 空 cache | TensorRT 有 cache |
| --- | ---: | ---: | ---: | ---: |
| 啟動到首推完成（秒） | 24.95 | 9.24 | 58.96 | 16.42 |
| 閒置 host RSS（MiB） | 812.1 | 1625.4 | 7497.4 | 5677.5 |
| 推論期間觀測到的峰值 host RSS（MiB） | 1510.4 | 1725.7 | 7497.7 | 5677.5 |

開始前全卡已使用 1,874 MiB，GPU-Util 為 3%。各輪容器啟動前基準介於 1,790–2,175 MiB。下表的全卡採樣包含桌面與其他程序的用量，背景用量也可能在同輪內改變。全卡峰值及其差異無法歸因到個別推論程序。

| 全卡 GPU 指標（MiB） | Python | Rust CUDA | TensorRT 空 cache | TensorRT 有 cache |
| --- | ---: | ---: | ---: | ---: |
| 容器啟動前基準，依第 1／2／3 輪排序 | 1874／1815／1790（極差 84） | 1852／1816／1790（極差 62） | 1851／1826／1790（極差 61） | 1815／2175／1790（極差 385） |
| 閒置全卡，中位數（最小–最大） | 3506（3481–3586） | 4152（4131–4187） | 4857（4829–5214） | 4271（4271–4296） |
| 推論峰值全卡，中位數（最小–最大） | 4590（4565–4627） | 6277（6245–6300） | 4955（4927–5312） | 4369（4369–4394） |

指令為 `just deploy-quant-runtime`。產物為 `output/i44/gpu-preflight.txt`、`gpu-process-query.csv`、`runtime.json`、各模式日誌及首次 ABI 問題的 `tensorrt11-abi.log`。原始 spike 映像的 TensorRT 11 缺少 ORT 需要的 `libnvinfer.so.10`，修正後 runtime 明確採用 TensorRT 10.16.1.11。

## 重現

在 repo 根目錄執行。需要 `seggpt-rust-spike:local`、#35 的 `data/testset` 與 `output/onnx/seggpt_n1.onnx`、`model/seggpt_vit_large.pth`，及本機 git 物件中的 #43 固定 commit。主機的系統 Python 只使用標準函式庫，負責採集主機 `/proc`、呼叫 Docker 和製表。Rust 建置把該版本解開到本 worktree 的 `.cache`，並另加一個單次推論入口。可以用 `SEGGPT_WORKSPACE` 指定含資料的 workspace。

```sh
just deploy-quant-test
just deploy-quant-build-rust
just deploy-quant-image python
just deploy-quant-image rust
just deploy-quant-inventory
just deploy-quant-audit
just deploy-quant-load
just deploy-quant-runtime
just deploy-quant-report
```

報表入口把完成的指標彙整為 `output/i44/rows.json`，報表位於 `output/i44/summary.md`。
