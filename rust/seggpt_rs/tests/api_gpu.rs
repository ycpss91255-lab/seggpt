use image::{GrayImage, RgbImage};
use seggpt_rs::{resize_mask, Input, Mode, Pixels, SegGpt};
use serde_json::Value;
use std::{env, fmt::Write, fs, path::Path};

fn rgb_shape(image: &RgbImage) -> [usize; 3] {
    [image.height() as usize, image.width() as usize, 3]
}

fn agreement(actual: &[bool], expected: &GrayImage) -> f64 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected.as_raw())
        .filter(|&(a, b)| *a == (*b != 0))
        .count() as f64
        / actual.len() as f64
}

fn hmbb_iou(actual: &[bool], shape: [usize; 3]) -> f64 {
    let expected = image::open(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../test/assets/expected/output_hmbb_3.png"),
    )
    .unwrap()
    .into_luma8();
    let [_, h, w] = shape;
    let bytes: Vec<_> = actual.iter().map(|&value| u8::from(value)).collect();
    let actual = resize_mask(
        &bytes,
        w,
        h,
        expected.width() as usize,
        expected.height() as usize,
    );
    let (intersection, union) =
        actual
            .iter()
            .zip(expected.as_raw())
            .fold((0, 0), |(intersection, union), (&a, &b)| {
                (
                    intersection + usize::from(a != 0 && b != 0),
                    union + usize::from(a != 0 || b != 0),
                )
            });
    intersection as f64 / union as f64
}

#[test]
#[ignore = "需要 RTX CUDA、ORT 動態程式庫及 #39 模型與 golden"]
fn api_golden_gpu() {
    let workspace = env::var_os("SEGGPT_WORKSPACE").expect("請設定 SEGGPT_WORKSPACE");
    let data = Path::new(&workspace).join("data/testset");
    let output = Path::new(&workspace).join("output/i39");
    let mut cases: Vec<Value> =
        serde_json::from_slice(&fs::read(output.join("cases.json")).unwrap()).unwrap();
    for n in [3, 4, 8] {
        assert!(
            cases.iter().any(|case| {
                case["id"] == format!("sweep-n{n}") && case["refs"].as_array().unwrap().len() == n
            }),
            "缺少 N={n} 的 PyTorch FP32 驗收案例"
        );
    }
    cases.sort_by_key(|case| case["refs"].as_array().unwrap().len());

    let mut model = SegGpt::new(output.join("models"));
    let mut report = String::from(
        "# Rust API 對 PyTorch FP32

| 案例 | 模式 | N | C | 像素一致率 | hmbb mIoU | 延遲 ms | GPU MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
",
    );
    let mut sweep = String::from(
        "
## 同一案例的 N sweep

| 模式 | N | forward 次數 | 延遲中位數 ms | GPU MiB |
| --- | ---: | ---: | ---: | ---: |
",
    );
    let mut failures = Vec::new();
    for (mode, name) in [(Mode::Instance, "instance"), (Mode::Semantic, "semantic")] {
        let mut previous_n = 0;
        for case in &cases {
            let id = case["id"].as_str().unwrap();
            let target = image::open(data.join(case["target"].as_str().unwrap()))
                .unwrap()
                .into_rgb8();
            let target = Input {
                shape: &rgb_shape(&target),
                data: Pixels::U8(target.as_raw()),
            };
            let refs = case["refs"].as_array().unwrap();
            let n = refs.len();
            let ids: Option<Vec<Vec<i64>>> =
                serde_json::from_value(case["class_id"].clone()).unwrap();
            let class_ids: Option<Vec<&[i64]>> = ids
                .as_ref()
                .map(|ids| ids.iter().map(Vec::as_slice).collect());
            let channels = if let Some(ids) = &ids {
                ids[0].len()
            } else if mode == Mode::Semantic || case["multiclass"] == true {
                2
            } else {
                1
            };
            let classes = ids.as_ref().map_or(channels, |ids| {
                (*ids.iter().flatten().max().unwrap() + 1) as usize
            });
            let images: Vec<_> = refs
                .iter()
                .map(|reference| {
                    image::open(data.join(reference["image"].as_str().unwrap()))
                        .unwrap()
                        .into_rgb8()
                })
                .collect();
            let masks: Vec<_> = refs
                .iter()
                .map(|reference| {
                    image::open(data.join(reference["mask"].as_str().unwrap()))
                        .unwrap()
                        .into_luma8()
                })
                .collect();
            let shapes: Vec<_> = images.iter().map(rgb_shape).collect();
            let mask_shapes: Vec<_> = shapes.iter().map(|&[h, w, _]| [channels, h, w]).collect();
            let mask_values: Vec<Vec<u8>> = masks
                .iter()
                .map(|mask| {
                    let mut data = mask.as_raw().clone();
                    if channels >= 2 {
                        data.extend(
                            mask.as_raw()
                                .iter()
                                .map(|&value| if value == 0 { 255 } else { 0 }),
                        );
                    }
                    if ids.is_some() {
                        data.extend(std::iter::repeat_n(255, mask.len()));
                    }
                    data
                })
                .collect();
            let refs: Vec<_> = images
                .iter()
                .zip(&shapes)
                .map(|(image, shape)| Input {
                    shape,
                    data: Pixels::U8(image.as_raw()),
                })
                .collect();
            let masks: Vec<_> = mask_values
                .iter()
                .zip(&mask_shapes)
                .map(|(mask, shape)| Input {
                    shape,
                    data: Pixels::U8(mask),
                })
                .collect();

            if n != previous_n {
                // 固定同一張 target 與第一張 ref，重複 prompt 測量 N 的影響。
                let base = &cases[0];
                let base_target = image::open(data.join(base["target"].as_str().unwrap()))
                    .unwrap()
                    .into_rgb8();
                let base_ref = image::open(data.join(base["refs"][0]["image"].as_str().unwrap()))
                    .unwrap()
                    .into_rgb8();
                let base_mask = image::open(data.join(base["refs"][0]["mask"].as_str().unwrap()))
                    .unwrap()
                    .into_luma8();
                let target_shape = rgb_shape(&base_target);
                let ref_shape = rgb_shape(&base_ref);
                let channels = if mode == Mode::Semantic { 2 } else { 1 };
                let mask_shape = [channels, ref_shape[0], ref_shape[1]];
                let mut mask = base_mask.as_raw().clone();
                if channels == 2 {
                    mask.extend(
                        base_mask
                            .as_raw()
                            .iter()
                            .map(|&value| if value == 0 { 255 } else { 0 }),
                    );
                }
                let base_target = Input {
                    shape: &target_shape,
                    data: Pixels::U8(base_target.as_raw()),
                };
                let repeated = vec![
                    Input {
                        shape: &ref_shape,
                        data: Pixels::U8(base_ref.as_raw())
                    };
                    n
                ];
                let repeated_masks = vec![
                    Input {
                        shape: &mask_shape,
                        data: Pixels::U8(&mask)
                    };
                    n
                ];
                let mut samples = Vec::new();
                let mut gpu = 0.0_f64;
                for run in 0..8 {
                    let result = model
                        .infer(base_target, &repeated, &repeated_masks, mode, None)
                        .unwrap_or_else(|error| panic!("{name} N={n}：{error}"));
                    if run >= 3 {
                        samples.push(result.inference_latency_ms);
                        gpu = gpu.max(result.gpu_mem_mb);
                    }
                }
                samples.sort_by(f64::total_cmp);
                writeln!(sweep, "| {name} | {n} | 1 | {:.3} | {gpu:.2} |", samples[2]).unwrap();
                previous_n = n;
            }

            let result = model
                .infer(target, &refs, &masks, mode, class_ids.as_deref())
                .unwrap();
            assert_eq!(result.shape, [classes, target.shape[0], target.shape[1]]);
            assert_eq!(result.class_id, (0..classes as i64).collect::<Vec<_>>());
            assert!(result.gpu_mem_mb > 0.0);
            let pixels = result.shape[1] * result.shape[2];
            let mut score = 0.0;
            for (id_class, plane) in result.mask.chunks_exact(pixels).enumerate() {
                let expected = image::open(
                    output
                        .join("torch")
                        .join(name)
                        .join(id)
                        .join(format!("{id_class}.png")),
                )
                .unwrap()
                .into_luma8();
                assert_eq!(
                    expected.dimensions(),
                    (result.shape[2] as u32, result.shape[1] as u32)
                );
                score += agreement(plane, &expected);
            }
            score /= classes as f64;
            if score < 0.999 {
                failures.push(format!("{name}/{id}：像素一致率 {score:.9}"));
            }
            let iou = if id == "hmbb" && mode == Mode::Instance {
                let iou = hmbb_iou(&result.mask[..pixels], result.shape);
                if iou <= 0.9 {
                    failures.push(format!("hmbb instance mIoU {iou:.9}"));
                }
                format!("{iou:.9}")
            } else {
                "—".to_owned()
            };
            writeln!(
                report,
                "| {id} | {name} | {n} | {classes} | {score:.9} | {iou} | {:.3} | {:.2} |",
                result.inference_latency_ms, result.gpu_mem_mb
            )
            .unwrap();
        }
    }
    report.push_str(&sweep);
    fs::write(output.join("summary.md"), report).unwrap();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
