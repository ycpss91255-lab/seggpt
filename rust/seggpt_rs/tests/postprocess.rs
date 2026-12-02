use seggpt_rs::{denormalize, postprocess};
use serde_json::Value;

#[test]
fn golden_records_opencv_dispatch_and_torch_version() {
    let fixture: Value = serde_json::from_str(include_str!("fixtures/golden.json")).unwrap();
    for key in [
        "opencv_version",
        "opencv_build",
        "opencv_cpu_features",
        "torch_version",
    ] {
        assert!(
            fixture["metadata"][key]
                .as_str()
                .is_some_and(|s| !s.is_empty()),
            "golden 缺少 {key}"
        );
    }
}

#[test]
fn truncation_nearest_and_threshold_match_torch() {
    let fixture: Value = serde_json::from_str(include_str!("fixtures/golden.json")).unwrap();
    let case = &fixture["postprocess"];
    let bits: Vec<u32> = serde_json::from_value(case["pred"].clone()).unwrap();
    let pred: Vec<f32> = bits.into_iter().map(f32::from_bits).collect();
    let rgb: Vec<u8> = serde_json::from_value(case["rgb"].clone()).unwrap();
    assert_eq!(denormalize(&pred), rgb);
    for (width, height) in [(2, 2), (4, 4), (9, 7)] {
        let key = format!("{width}x{height}");
        let value = &case["masks"][&key];
        assert!(value.is_array(), "golden 缺少 {key} 後處理案例");
        let mask: Vec<u8> = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(postprocess(&pred, 2, 2, width, height), mask, "{key}");
    }
}
