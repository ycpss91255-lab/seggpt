use ort::{session::Session, AsPointer};
use seggpt_rs::MemoryExperiment;
use std::ffi::CStr;

#[test]
fn default_trims_only_on_linux_glibc() {
    let expected = if cfg!(all(target_os = "linux", target_env = "gnu")) {
        MemoryExperiment::Trim
    } else {
        MemoryExperiment::Baseline
    };
    assert_eq!(MemoryExperiment::parse(None).unwrap(), expected);
    assert_eq!(
        MemoryExperiment::parse(Some("baseline")).unwrap(),
        MemoryExperiment::Baseline
    );
}

#[test]
#[ignore = "需要 ONNX Runtime 動態函式庫，不需 GPU"]
fn sets_expected_ort_initializer_options() {
    let environment = ort::init().build().unwrap();
    let settings = [
        (
            "device-initializers",
            c"session.use_device_allocator_for_initializers",
        ),
        ("no-prepacking", c"session.disable_prepacking"),
        (
            "external-direct",
            c"session.use_external_initializer_file_buffers_directly",
        ),
    ];
    for (name, expected) in settings {
        let experiment = MemoryExperiment::parse(Some(name));
        assert!(experiment.is_ok(), "無法解析 ORT initializer 選項 {name}");
        let builder = experiment
            .unwrap()
            .configure(Session::builder(&environment).unwrap())
            .unwrap();
        for (_, key) in settings {
            let mut present = 0;
            // SessionBuilder 持有有效的 OrtSessionOptions，key 與輸出位置在呼叫期間有效。
            unsafe {
                ort::Error::result_from_status((ort::api().HasSessionConfigEntry)(
                    builder.ptr(),
                    key.as_ptr(),
                    &mut present,
                ))
            }
            .unwrap();
            assert_eq!(present != 0, key == expected, "{name} 的設定 {key:?}");
        }
        let mut value = [0; 2];
        let mut length = value.len();
        // ORT 將設定值及結尾 NUL 寫入 value，並回傳實際長度。
        unsafe {
            ort::Error::result_from_status((ort::api().GetSessionConfigEntry)(
                builder.ptr(),
                expected.as_ptr(),
                value.as_mut_ptr().cast(),
                &mut length,
            ))
        }
        .unwrap();
        assert_eq!(CStr::from_bytes_with_nul(&value[..length]).unwrap(), c"1");
    }
}
