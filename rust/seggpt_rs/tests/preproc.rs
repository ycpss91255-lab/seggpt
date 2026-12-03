use std::process::Command;

#[test]
#[ignore = "需要 DAVIS、hmbb testset 與 Python OpenCV；請用 rust/justfile 的 test"]
fn testset_dump_matches_python() {
    let status = Command::new("python")
        .arg(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/check_preproc.py"
        ))
        .arg(env!("CARGO_BIN_EXE_seggpt_rs"))
        .status()
        .expect("無法啟動 Python 前處理比對");
    assert!(status.success());
}
