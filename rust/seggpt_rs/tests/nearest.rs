use seggpt_rs::resize_mask;
use serde_json::Value;

#[test]
fn opencv_nearest_binarizes_masks_at_multiple_resolutions() {
    let fixture: Value = serde_json::from_str(include_str!("fixtures/golden.json")).unwrap();
    let cases = fixture["nearest"].as_array();
    assert!(
        cases.is_some_and(|cases| cases.len() >= 5),
        "golden 須包含多個最近鄰縮放尺寸"
    );
    for case in cases.unwrap() {
        let dim = |key| case[key].as_u64().unwrap() as usize;
        let pixels: Vec<u8> = serde_json::from_value(case["pixels"].clone()).unwrap();
        let expected: Vec<u8> = serde_json::from_value(case["expected"].clone()).unwrap();
        assert_eq!(
            resize_mask(
                &pixels,
                dim("width"),
                dim("height"),
                dim("out_width"),
                dim("out_height"),
            ),
            expected,
            "來源 {}×{}，輸出 {}×{}",
            dim("width"),
            dim("height"),
            dim("out_width"),
            dim("out_height"),
        );
    }
}
