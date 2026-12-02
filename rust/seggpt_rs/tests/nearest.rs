use seggpt_rs::resize_mask;
use serde_json::Value;

#[test]
fn opencv_nearest_binarizes_and_matches_each_byte() {
    let fixture: Value = serde_json::from_str(include_str!("fixtures/golden.json")).unwrap();
    let case = &fixture["nearest"];
    let mask: Vec<u8> = serde_json::from_value(case["pixels"].clone()).unwrap();
    let expected: Vec<u8> = serde_json::from_value(case["expected"].clone()).unwrap();
    assert_eq!(resize_mask(&mask, 5, 3, 8, 2), expected);
}
