# SegGPT Rust 推論 API

`SegGpt::infer(target, refs, masks, mode, class_id)` 接收 HWC RGB 影像與 CHW 或 HW 遮罩。影像可用 `u8` 或 [0, 1] 的 `f32`，遮罩另支援 `bool`。Rust 型別限制可傳入的 dtype，執行時檢查陣列長度、解析度、非空維度、浮點值域與 prompt 配對。

```rust
use seggpt_rs::{Input, Mode, Pixels, SegGpt};

fn example() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let mut model = SegGpt::new("output/i39/models");
    let target = Input { shape: &[1, 2, 3], data: Pixels::U8(&[0; 6]) };
    let refs = [target];
    let masks = [Input { shape: &[1, 2], data: Pixels::Bool(&[true, false]) }];
    let result = model.infer(target, &refs, &masks, Mode::Instance, None)?;
    assert_eq!(result.shape, [1, 1, 2]);
    assert_eq!(result.class_id, [0]);
    Ok(())
}
```

`mask` 是按 `shape = [C, H, W]` 展平的布林陣列，類別軸依 `class_id` 排列。省略 ID 時，各 ref 的通道數必須一致。指定 ID 時，每張 ref 都要提供與遮罩通道數相同的 ID 陣列。負 ID 的通道會忽略，輸出類別為 0 到最大非負 ID，全部忽略時回傳零個通道。每次呼叫都從傳入的 prompt 建構輸入。

Instance 對每個輸出類別執行一次 forward。Semantic 依面積及輸入順序為 prompt 著色，再執行一次 forward，使用顏色表前 C 項作 argmin。同距離取最先出現的類別。Python 在 `np.abs` 之前以 `uint8` 相減，Rust 保留相同的 8 位元溢位語意。

## 依 N 選擇固定模型

模型檔名為 `instance_n{N}.onnx` 或 `semantic_n{N}.onnx`。任一正整數 N 皆可傳入，需先匯出對應的模型並受匯出環境與 GPU 容量限制。N=1 用單 prompt 圖，N>1 保留 feature ensemble。固定圖沿用 [spike 的逐案例與 N sweep 驗證](rust-spike-report.md)，每個 N 都能以完整的 prompt 組合直接量測。此作法每種模式、每個 N 都會各存一份約 1.4 GB 的模型。每個 `SegGpt` 保留最近使用的 session，切換模式或 N 時重新載入。

`inference_latency_ms` 的計時涵蓋 prompt 前處理、forward、後處理及 allocator 統計查詢。切換模型時包含 session 冷載入。下表的 sweep 採每組 3 次暖機及 5 次記錄，記載中位數，排除圖片解碼、target resize 與 session 冷載入。Instance sweep 採單一類別，兩種模式均執行一次 forward。

`gpu_mem_mb` 以 MiB 表示同一固定模型 session 的 ORT CUDA arena `MaxInUse`。它涵蓋該 allocator 的峰值，量測口徑與 PyTorch allocator 的逐請求峰值不同。全部類別忽略時無需載入模型，兩項計量均為 0。

## 重現

在 repo 根目錄執行。沿用 spike 的 workspace、資料集、權重、Rust 1.92 cache 和 `seggpt-rust-spike:local` 映像。可用 `SEGGPT_WORKSPACE` 指定工作區。CUDA FP32 關閉 TF32。

```sh
just -f rust/justfile test-api
for mode in instance semantic; do
  for n in 1 2 3; do
    just -f rust/justfile api-model "$mode" "$n"
  done
done
just -f rust/justfile api-reference
just -f rust/justfile test-api-gpu
```

CPU recipe 重新產生 fixture 並用 `cmp` 檢查位元一致。兩個 GPU recipe 都先執行 `nvidia-smi`，請確認 GPU 閒置。PyTorch 參考遮罩與 ONNX 存於工作區 `output/i39/`，逐案例驗收表也寫到同一目錄的 `summary.md`。

## RTX 5070 Ti／WSL2 驗收

DAVIS 使用 spike 的 35 個案例。Semantic 明確提供前景與背景兩個類別，instance 用單一前景類別。額外的 N=3 案例重複第一組 prompt，兩種模式均驗證雙類別輸出。像素一致率按案例在全 CHW 遮罩取平均。hmbb 使用 repo 整合測試的期望遮罩和 > 0.9 門檻。

| 模式 | DAVIS 達標案例 | DAVIS 最低一致率 | N=3 雙類別一致率 |
| --- | ---: | ---: | ---: |
| Instance | 35/35 | 0.999997560 | 1.000000000 |
| Semantic | 35/35 | 0.999975605 | 0.999990842 |

hmbb 的 instance mIoU 為 **0.938383046**。兩種模式的 hmbb 遮罩對 PyTorch FP32 均為 1.000000000。

### 逐案例結果


| 案例 | 模式 | N | C | 像素一致率 | hmbb mIoU | 延遲 ms | GPU MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bike-packing-n1 | instance | 1 | 1 | 1.000000000 | — | 115.449 | 2758.67 |
| blackswan-n1 | instance | 1 | 1 | 1.000000000 | — | 114.885 | 2758.67 |
| bmx-trees-n1 | instance | 1 | 1 | 1.000000000 | — | 115.101 | 2758.67 |
| breakdance-n1 | instance | 1 | 1 | 1.000000000 | — | 114.919 | 2758.67 |
| camel-n1 | instance | 1 | 1 | 1.000000000 | — | 115.630 | 2758.67 |
| car-roundabout-n1 | instance | 1 | 1 | 1.000000000 | — | 115.654 | 2758.67 |
| car-shadow-n1 | instance | 1 | 1 | 1.000000000 | — | 115.179 | 2758.67 |
| cows-n1 | instance | 1 | 1 | 1.000000000 | — | 114.921 | 2758.67 |
| dance-twirl-n1 | instance | 1 | 1 | 1.000000000 | — | 114.689 | 2758.67 |
| dog-n1 | instance | 1 | 1 | 1.000000000 | — | 114.762 | 2758.67 |
| dogs-jump-n1 | instance | 1 | 1 | 1.000000000 | — | 114.511 | 2758.67 |
| drift-chicane-n1 | instance | 1 | 1 | 1.000000000 | — | 114.800 | 2758.67 |
| drift-straight-n1 | instance | 1 | 1 | 1.000000000 | — | 114.667 | 2758.67 |
| goat-n1 | instance | 1 | 1 | 1.000000000 | — | 114.869 | 2758.67 |
| gold-fish-n1 | instance | 1 | 1 | 1.000000000 | — | 115.403 | 2758.67 |
| horsejump-high-n1 | instance | 1 | 1 | 1.000000000 | — | 115.713 | 2758.67 |
| india-n1 | instance | 1 | 1 | 0.999997560 | — | 115.936 | 2758.67 |
| judo-n1 | instance | 1 | 1 | 1.000000000 | — | 115.150 | 2758.67 |
| kite-surf-n1 | instance | 1 | 1 | 1.000000000 | — | 115.336 | 2758.67 |
| lab-coat-n1 | instance | 1 | 1 | 1.000000000 | — | 116.420 | 2758.67 |
| libby-n1 | instance | 1 | 1 | 1.000000000 | — | 116.030 | 2758.67 |
| loading-n1 | instance | 1 | 1 | 1.000000000 | — | 119.765 | 2758.67 |
| mbike-trick-n1 | instance | 1 | 1 | 1.000000000 | — | 116.141 | 2758.67 |
| motocross-jump-n1 | instance | 1 | 1 | 1.000000000 | — | 115.204 | 2758.67 |
| paragliding-launch-n1 | instance | 1 | 1 | 1.000000000 | — | 115.517 | 2758.67 |
| parkour-n1 | instance | 1 | 1 | 1.000000000 | — | 115.300 | 2758.67 |
| pigs-n1 | instance | 1 | 1 | 1.000000000 | — | 114.987 | 2758.67 |
| scooter-black-n1 | instance | 1 | 1 | 1.000000000 | — | 115.211 | 2758.67 |
| shooting-n1 | instance | 1 | 1 | 1.000000000 | — | 115.532 | 2758.67 |
| soapbox-n1 | instance | 1 | 1 | 1.000000000 | — | 114.976 | 2758.67 |
| bike-packing-n2 | instance | 2 | 1 | 1.000000000 | — | 229.020 | 4084.63 |
| blackswan-n2 | instance | 2 | 1 | 1.000000000 | — | 228.163 | 4084.63 |
| bmx-trees-n2 | instance | 2 | 1 | 1.000000000 | — | 228.429 | 4084.63 |
| breakdance-n2 | instance | 2 | 1 | 1.000000000 | — | 228.055 | 4084.63 |
| camel-n2 | instance | 2 | 1 | 1.000000000 | — | 228.411 | 4084.63 |
| hmbb | instance | 2 | 1 | 1.000000000 | 0.938383046 | 228.137 | 4084.63 |
| sweep-n3 | instance | 3 | 2 | 1.000000000 | — | 682.018 | 5506.45 |
| bike-packing-n1 | semantic | 1 | 2 | 0.999986264 | — | 119.218 | 2753.48 |
| blackswan-n1 | semantic | 1 | 2 | 1.000000000 | — | 121.099 | 2753.48 |
| bmx-trees-n1 | semantic | 1 | 2 | 0.999980484 | — | 118.852 | 2753.48 |
| breakdance-n1 | semantic | 1 | 2 | 1.000000000 | — | 119.154 | 2753.48 |
| camel-n1 | semantic | 1 | 2 | 0.999997560 | — | 118.818 | 2753.48 |
| car-roundabout-n1 | semantic | 1 | 2 | 0.999995121 | — | 117.815 | 2753.48 |
| car-shadow-n1 | semantic | 1 | 2 | 0.999995121 | — | 118.061 | 2753.48 |
| cows-n1 | semantic | 1 | 2 | 0.999985363 | — | 117.930 | 2753.48 |
| dance-twirl-n1 | semantic | 1 | 2 | 0.999995121 | — | 118.437 | 2753.48 |
| dog-n1 | semantic | 1 | 2 | 1.000000000 | — | 118.245 | 2753.48 |
| dogs-jump-n1 | semantic | 1 | 2 | 0.999975605 | — | 118.092 | 2753.48 |
| drift-chicane-n1 | semantic | 1 | 2 | 1.000000000 | — | 118.105 | 2753.48 |
| drift-straight-n1 | semantic | 1 | 2 | 1.000000000 | — | 117.852 | 2753.48 |
| goat-n1 | semantic | 1 | 2 | 0.999995121 | — | 117.769 | 2753.48 |
| gold-fish-n1 | semantic | 1 | 2 | 1.000000000 | — | 118.207 | 2753.48 |
| horsejump-high-n1 | semantic | 1 | 2 | 1.000000000 | — | 118.309 | 2753.48 |
| india-n1 | semantic | 1 | 2 | 0.999997560 | — | 117.670 | 2753.48 |
| judo-n1 | semantic | 1 | 2 | 1.000000000 | — | 118.010 | 2753.48 |
| kite-surf-n1 | semantic | 1 | 2 | 1.000000000 | — | 118.005 | 2753.48 |
| lab-coat-n1 | semantic | 1 | 2 | 1.000000000 | — | 118.151 | 2753.48 |
| libby-n1 | semantic | 1 | 2 | 0.999995121 | — | 117.890 | 2753.48 |
| loading-n1 | semantic | 1 | 2 | 1.000000000 | — | 119.041 | 2753.48 |
| mbike-trick-n1 | semantic | 1 | 2 | 0.999995121 | — | 118.924 | 2753.48 |
| motocross-jump-n1 | semantic | 1 | 2 | 1.000000000 | — | 118.201 | 2753.48 |
| paragliding-launch-n1 | semantic | 1 | 2 | 0.999978044 | — | 118.905 | 2753.48 |
| parkour-n1 | semantic | 1 | 2 | 0.999995121 | — | 118.575 | 2753.48 |
| pigs-n1 | semantic | 1 | 2 | 0.999990242 | — | 118.747 | 2753.48 |
| scooter-black-n1 | semantic | 1 | 2 | 0.999990242 | — | 118.699 | 2753.48 |
| shooting-n1 | semantic | 1 | 2 | 0.999994575 | — | 120.313 | 2753.48 |
| soapbox-n1 | semantic | 1 | 2 | 0.999990242 | — | 118.482 | 2753.48 |
| bike-packing-n2 | semantic | 2 | 2 | 1.000000000 | — | 233.851 | 4093.24 |
| blackswan-n2 | semantic | 2 | 2 | 1.000000000 | — | 233.609 | 4093.24 |
| bmx-trees-n2 | semantic | 2 | 2 | 0.999995121 | — | 233.039 | 4093.24 |
| breakdance-n2 | semantic | 2 | 2 | 1.000000000 | — | 233.191 | 4093.24 |
| camel-n2 | semantic | 2 | 2 | 0.999995121 | — | 232.342 | 4093.24 |
| hmbb | semantic | 2 | 2 | 1.000000000 | — | 231.836 | 4093.24 |
| sweep-n3 | semantic | 3 | 2 | 0.999990842 | — | 347.461 | 5515.45 |

### 同一案例的 N sweep

| 模式 | N | forward 次數 | 延遲中位數 ms | GPU MiB |
| --- | ---: | ---: | ---: | ---: |
| instance | 1 | 1 | 115.307 | 2758.67 |
| instance | 2 | 1 | 231.482 | 4084.63 |
| instance | 3 | 1 | 342.568 | 5506.45 |
| semantic | 1 | 1 | 118.475 | 2753.48 |
| semantic | 2 | 1 | 232.883 | 4093.24 |
| semantic | 3 | 1 | 346.522 | 5515.45 |
