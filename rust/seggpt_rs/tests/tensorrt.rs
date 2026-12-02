use serde_json::Value;
use std::{fs, path::PathBuf, process::Command};

#[test]
#[ignore = "需要 TensorRT 10、GPU 與 #35 的 N=1 模型"]
fn tensorrt_executes_at_least_one_partition() {
    let out = PathBuf::from(format!("/ws/.cache/i36-trt-test-{}", std::process::id()));
    fs::create_dir_all(&out).unwrap();
    let status = Command::new(env!("CARGO_BIN_EXE_seggpt_rs"))
        .args(["--ep", "tensorrt", "--case", "bike-packing-n1", "--output"])
        .arg(&out)
        .env("SEGGPT_ORT_PROFILE_PREFIX", out.join("profile"))
        .status()
        .unwrap();
    assert!(status.success(), "TensorRT session 或推論失敗：{status}");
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
