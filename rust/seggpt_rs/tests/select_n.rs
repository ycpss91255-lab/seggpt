use image::{GrayImage, RgbImage};
use std::{env, fs, process::Command};

#[test]
fn one_prompt_count_limits_sweep_cases() {
    let fixture = env::temp_dir().join(format!("seggpt-select-n-{}", std::process::id()));
    fs::create_dir_all(&fixture).unwrap();
    RgbImage::new(16, 16).save(fixture.join("rgb.png")).unwrap();
    GrayImage::new(16, 16)
        .save(fixture.join("mask.png"))
        .unwrap();
    fs::write(
        fixture.join("cases.json"),
        r#"[{"id":"example","target":"rgb.png","refs":[{"image":"rgb.png","mask":"mask.png"}]}]"#,
    )
    .unwrap();

    let output = fixture.join("output");
    let status = Command::new(env!("CARGO_BIN_EXE_seggpt_rs"))
        .env("SEGGPT_TESTSET", &fixture)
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
    fs::remove_dir_all(fixture).unwrap();
}
