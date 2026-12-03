use serde_json::Value;
use std::{fs, path::PathBuf, process::Command};

#[test]
#[ignore = "需要 TensorRT 10、GPU 與 #35 的 N=1 模型"]
fn tensorrt_executes_at_least_one_partition() {
    let out = PathBuf::from(format!("/ws/.cache/i36-trt-test-{}", std::process::id()));
    fs::create_dir_all(&out).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_seggpt_rs"))
        .args(["--ep", "tensorrt", "--case", "bike-packing-n1", "--output"])
        .arg(&out)
        .env("SEGGPT_ORT_PROFILE_PREFIX", out.join("profile"))
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(
        result.status.success(),
        "TensorRT session 或推論失敗：{stderr}"
    );
    assert!(
        stderr.contains("session.disable_cpu_ep_fallback: 1"),
        "ORT session 未禁止 CPU EP fallback"
    );
    let profile = fs::read_dir(&out)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("profile") && name.ends_with(".json"))
        })
        .expect("找不到 ORT profile");
    let events: Vec<Value> = serde_json::from_slice(&fs::read(profile).unwrap()).unwrap();
    assert!(
        events.iter().any(|event| {
            event["cat"] == "Node" && event["args"]["provider"] == "TensorrtExecutionProvider"
        }),
        "ORT profile 沒有任何實際在 TensorRT 執行的節點"
    );
    fs::remove_dir_all(out).unwrap();
}

#[test]
#[ignore = "需要已建置的 strong-fp32 N=2 engine、TensorRT 10、GPU 與 PyTorch FP32 參考遮罩"]
fn strong_fp32_n2_matches_pytorch() {
    let workspace = PathBuf::from("/ws");
    let output = workspace.join("output/fp16-mixed/strong-fp32-regression");
    let model_dir = workspace.join(".cache/fp16-mixed/engines/strong-fp32");
    let status = Command::new(env!("CARGO_BIN_EXE_seggpt_rs"))
        .args(["--ep", "tensorrt-mixed", "--n", "2", "--model-dir"])
        .arg(&model_dir)
        .arg("--engine-cache")
        .arg(&model_dir)
        .arg("--output")
        .arg(&output)
        .status()
        .unwrap();
    assert!(status.success(), "強型別 N=2 engine 推論失敗");
    let cases: Vec<Value> =
        serde_json::from_slice(&fs::read(workspace.join("data/testset/cases.json")).unwrap())
            .unwrap();
    let failures: Vec<_> = cases
        .iter()
        .filter(|case| case["refs"].as_array().unwrap().len() == 2)
        .filter_map(|case| {
            let id = case["id"].as_str().unwrap();
            let reference = image::open(
                workspace
                    .join("output/torch-fp32")
                    .join(id)
                    .join("mask.png"),
            )
            .unwrap()
            .into_luma8();
            let got = image::open(output.join(id).join("mask.png"))
                .unwrap()
                .into_luma8();
            assert_eq!(reference.dimensions(), got.dimensions(), "{id}");
            let same = reference
                .as_raw()
                .iter()
                .zip(got.as_raw())
                .filter(|(expected, actual)| (**expected > 0) == (**actual > 0))
                .count();
            let agreement = same as f64 / reference.as_raw().len() as f64;
            (agreement < 0.999).then_some((id, agreement))
        })
        .collect();
    assert!(failures.is_empty(), "N=2 遮罩未達 0.999：{failures:?}");
}
