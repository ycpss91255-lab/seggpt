use crate::api::*;
use serde_json::{json, Value};

fn fixture() -> Value {
    serde_json::from_str(include_str!("../tests/fixtures/api.json")).unwrap()
}

#[test]
fn python_palette() {
    assert_eq!(json!(palette(2)), fixture()["palette"]);
    assert_eq!(palette(1), [[255; 3], [0; 3]]);
}
