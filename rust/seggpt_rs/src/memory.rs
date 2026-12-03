use ort::{session::builder::SessionBuilder, AsPointer};

/// 一次只啟用一項記憶體實驗，便於與基準逐項比較。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryExperiment {
    Baseline,
    Trim,
    NoCpuArena,
    NoMemoryPattern,
    DeviceInitializers,
    NoPrepacking,
    ExternalDirect,
}

impl MemoryExperiment {
    pub fn parse(value: Option<&str>) -> Result<Self, String> {
        match value {
            None if cfg!(all(target_os = "linux", target_env = "gnu")) => Ok(Self::Trim),
            None | Some("baseline") => Ok(Self::Baseline),
            Some("trim") => Ok(Self::Trim),
            Some("no-cpu-arena") => Ok(Self::NoCpuArena),
            Some("no-memory-pattern") => Ok(Self::NoMemoryPattern),
            Some("device-initializers") => Ok(Self::DeviceInitializers),
            Some("no-prepacking") => Ok(Self::NoPrepacking),
            Some("external-direct") => Ok(Self::ExternalDirect),
            Some(other) => Err(format!("未知的 SEGGPT_MEMORY_EXPERIMENT：{other}")),
        }
    }

    pub fn from_env() -> Result<Self, String> {
        let value = std::env::var("SEGGPT_MEMORY_EXPERIMENT");
        match value {
            Ok(value) => Self::parse(Some(&value)),
            Err(std::env::VarError::NotPresent) => Self::parse(None),
            Err(err) => Err(format!("無法讀取 SEGGPT_MEMORY_EXPERIMENT：{err}")),
        }
    }

    pub fn configure(self, mut builder: SessionBuilder) -> Result<SessionBuilder, String> {
        match self {
            Self::NoCpuArena => {
                // builder 仍持有有效且獨占的 OrtSessionOptions。
                unsafe {
                    ort::Error::result_from_status((ort::api().DisableCpuMemArena)(
                        builder.ptr_mut(),
                    ))
                }
                .map_err(|error| error.to_string())?;
                Ok(builder)
            }
            Self::NoMemoryPattern => builder
                .with_memory_pattern(false)
                .map_err(|error| error.to_string()),
            Self::DeviceInitializers => {
                config(builder, "session.use_device_allocator_for_initializers")
            }
            Self::NoPrepacking => config(builder, "session.disable_prepacking"),
            Self::ExternalDirect => config(
                builder,
                "session.use_external_initializer_file_buffers_directly",
            ),
            Self::Baseline | Self::Trim => Ok(builder),
        }
    }

    pub fn after_load(self) -> Result<(), String> {
        if self == Self::Trim {
            trim_host_heap()?;
        }
        Ok(())
    }
}

fn config(builder: SessionBuilder, key: &str) -> Result<SessionBuilder, String> {
    builder
        .with_config_entry(key, "1")
        .map_err(|error| error.to_string())
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn trim_host_heap() -> Result<(), String> {
    unsafe extern "C" {
        fn malloc_trim(pad: usize) -> std::ffi::c_int;
    }
    // glibc 嘗試回收已釋放的 heap 頁面，零表示沒有回收任何頁面。
    unsafe { malloc_trim(0) };
    Ok(())
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
fn trim_host_heap() -> Result<(), String> {
    Err("malloc_trim 實驗需要 Linux glibc".into())
}
