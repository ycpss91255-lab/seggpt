use seggpt_rs::normalize_pairs;
use serde_json::Value;

#[test]
fn concatenation_and_normalization_match_float_bits() {
    let fixture: Value = serde_json::from_str(include_str!("fixtures/golden.json")).unwrap();
    let case = &fixture["normalize"];
    let target: Vec<u8> = serde_json::from_value(case["target"].clone()).unwrap();
    let refs: Vec<Vec<u8>> = serde_json::from_value(case["refs"].clone()).unwrap();
    let masks: Vec<Vec<u8>> = serde_json::from_value(case["masks"].clone()).unwrap();
    let (images, labels) = normalize_pairs(&target, &refs, &masks);
    for (actual, key) in [(images, "images"), (labels, "labels")] {
        let expected: Vec<u32> = serde_json::from_value(case[key].clone()).unwrap();
        assert_eq!(
            actual.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
            expected
        );
    }
}
