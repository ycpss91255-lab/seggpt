use std::{fs, path::PathBuf, process::Command};

#[test]
fn one_prompt_count_limits_sweep_cases() {
    let output = PathBuf::from(format!("/ws/.cache/i36-select-n-{}", std::process::id()));
    let status = Command::new(env!("CARGO_BIN_EXE_seggpt_rs"))
        .args(["--dump-preproc", "--sweep", "--n", "2", "--output"])
        .arg(&output)
        .status()
        .unwrap();
    assert!(status.success());
    let cases: Vec<_> = fs::read_dir(&output)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert_eq!(cases, ["sweep-n2"]);
    assert!(output.join("sweep-n2/images.f32").is_file());
    fs::remove_dir_all(output).unwrap();
}
