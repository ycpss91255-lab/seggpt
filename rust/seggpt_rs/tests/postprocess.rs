use seggpt_rs::{denormalize, postprocess};
use serde_json::Value;

#[test]
fn truncation_nearest_and_threshold_match_torch() {
    let fixture: Value = serde_json::from_str(include_str!("fixtures/golden.json")).unwrap();
    let case = &fixture["postprocess"];
    let bits: Vec<u32> = serde_json::from_value(case["pred"].clone()).unwrap();
    let pred: Vec<f32> = bits.into_iter().map(f32::from_bits).collect();
    let rgb: Vec<u8> = serde_json::from_value(case["rgb"].clone()).unwrap();
    let mask: Vec<u8> = serde_json::from_value(case["mask"].clone()).unwrap();
    assert_eq!(denormalize(&pred), rgb);
    assert_eq!(postprocess(&pred, 2, 2, 9, 7), mask);
}
