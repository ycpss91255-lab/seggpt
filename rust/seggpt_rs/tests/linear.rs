use seggpt_rs::resize_linear;
use serde_json::Value;

#[test]
fn opencv_linear_matches_each_byte() {
    let fixture: Value = serde_json::from_str(include_str!("fixtures/golden.json")).unwrap();
    for case in fixture["linear"].as_array().unwrap() {
        let dim = |key| case[key].as_u64().unwrap() as usize;
        let pixels: Vec<u8> = serde_json::from_value(case["pixels"].clone()).unwrap();
        let expected: Vec<u8> = serde_json::from_value(case["expected"].clone()).unwrap();
        assert_eq!(
            resize_linear(
                &pixels,
                dim("width"),
                dim("height"),
                dim("out_width"),
                dim("out_height")
            ),
            expected,
            "來源尺寸 {}×{}",
            dim("width"),
            dim("height"),
        );
    }
}

#[test]
fn linear_rejects_widths_without_full_simd_rows() {
    let unsupported = std::panic::catch_unwind(|| resize_linear(&[0; 12], 2, 2, 5, 3));
    assert!(unsupported.is_err(), "未對齊的輸出寬度須拒絕");
}
