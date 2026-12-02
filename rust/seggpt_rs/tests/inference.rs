use std::{fs, path::PathBuf, process::Command};

#[test]
#[ignore = "需要 CUDA、ORT 動態程式庫與 #35 的 N=1 模型"]
fn cuda_n1_writes_prediction_mask_and_ten_samples() {
    let out = PathBuf::from(format!("/ws/.cache/i36-cuda-test-{}", std::process::id()));
    let status = Command::new(env!("CARGO_BIN_EXE_seggpt_rs"))
        .args(["--ep", "cuda", "--case", "bike-packing-n1", "--output"])
        .arg(&out)
        .status()
        .unwrap();
    assert!(status.success());
    let case = out.join("bike-packing-n1");
    let mask = image::open(case.join("mask.png")).unwrap().into_luma8();
    let target = image::open("/ws/data/testset/davis/bike-packing/00034.png").unwrap();
    assert_eq!(mask.dimensions(), (target.width(), target.height()));
    assert!(mask.as_raw().iter().all(|&v| v == 0 || v == 255));
    assert_eq!(
        fs::metadata(case.join("pred.f32")).unwrap().len(),
        4 * 3 * 448 * 448
    );
    let timings: serde_json::Value =
        serde_json::from_slice(&fs::read(case.join("latency.json")).unwrap()).unwrap();
    for key in ["session_ms", "end_to_end_ms"] {
        let samples = timings[key].as_array().unwrap();
        assert_eq!(samples.len(), 10);
        assert!(samples.iter().all(|v| v.as_f64().is_some_and(|n| n > 0.0)));
    }
    fs::remove_dir_all(out).unwrap();
}
