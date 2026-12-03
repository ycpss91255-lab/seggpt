use seggpt_rs::{Input, Mode, Pixels, SegGpt};

#[test]
fn infer_selects_mode_and_exact_prompt_count() {
    let mut model = SegGpt::new(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures"));
    let rgb = Input {
        shape: &[1, 1, 3],
        data: Pixels::U8(&[0; 3]),
    };
    let mask = Input {
        shape: &[1, 1],
        data: Pixels::Bool(&[true]),
    };
    let err = model
        .infer(rgb, &[rgb; 3], &[mask; 3], Mode::Semantic, None)
        .unwrap_err();
    assert!(err.to_string().contains("semantic_n3.onnx"));
    let err = model
        .infer(rgb, &[rgb; 3], &[mask; 3], Mode::Instance, None)
        .unwrap_err();
    assert!(err.to_string().contains("instance_n3.onnx"));
    let ignored = model
        .infer(rgb, &[rgb], &[mask], Mode::Semantic, Some(&[&[-1]]))
        .unwrap();
    assert_eq!(ignored.shape, [0, 1, 1]);
    assert_eq!(ignored.gpu_mem_mb, 0.0);
}
