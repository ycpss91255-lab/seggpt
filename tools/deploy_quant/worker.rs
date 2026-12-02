// 此檔由 build-rust 放入固定版本 #43 crate 的 src/bin。
mod runtime {
    include!("../main.rs");

    fn checkpoint(event: &str, expected: &str) -> Result<()> {
        println!("{event}");
        std::io::stdout().flush()?;
        let mut answer = String::new();
        std::io::stdin().read_line(&mut answer)?;
        if answer.trim() != expected {
            return Err(format!("預期收到 {expected}").into());
        }
        Ok(())
    }

    pub fn measure() -> Result<()> {
        let args: Vec<_> = std::env::args().skip(1).collect();
        let [provider, case_id, cache] = args.as_slice() else {
            return Err("需要 provider、case ID 與 engine cache 路徑".into());
        };
        let cuda = ep::CUDA::default().with_tf32(false).build().error_on_failure();
        let providers = match provider.as_str() {
            "cuda" => vec![cuda],
            "tensorrt" => {
                std::env::set_var("NVIDIA_TF32_OVERRIDE", "0");
                fs::create_dir_all(cache)?;
                vec![
                    ep::TensorRT::default()
                        .with_engine_cache(true)
                        .with_engine_cache_path(cache)
                        .with_engine_cache_prefix("seggpt_n1")
                        .build()
                        .error_on_failure(),
                    cuda,
                ]
            }
            _ => return Err("provider 需要 cuda 或 tensorrt".into()),
        };
        let data = Path::new("/ws/data/testset");
        let cases: Vec<Value> = serde_json::from_reader(File::open(data.join("cases.json"))?)?;
        let value = cases.iter().find(|item| item["id"] == case_id.as_str()).ok_or("找不到案例")?;
        let case = Case::load(data, value)?;
        if case.refs.len() != 1 {
            return Err("只量測 N=1".into());
        }
        let environment = ort::init().build()?;
        let mut session = Session::builder(&environment)?
            .with_config_entry("session.disable_cpu_ep_fallback", "1")
            .map_err(|error| error.to_string())?
            .with_execution_providers(providers)
            .map_err(|error| error.to_string())?
            .commit_from_file("/ws/output/onnx/seggpt_n1.onnx")?;
        checkpoint("IDLE", "RUN")?;
        println!("INFER");
        std::io::stdout().flush()?;
        let prepared = Prepared::new(&case);
        let shape = [1, 3, SIDE * 2, SIDE];
        let images = TensorRef::from_array_view((shape, prepared.images.as_slice()))?;
        let masks = TensorRef::from_array_view((shape, prepared.labels.as_slice()))?;
        let outputs = session.run(ort::inputs!["images" => images, "masks" => masks])?;
        let (_, pred) = outputs["pred"].try_extract_tensor::<f32>()?;
        std::hint::black_box(postprocess(
            pred, SIDE, SIDE, case.target.width() as usize, case.target.height() as usize,
        ));
        checkpoint("DONE", "EXIT")
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    runtime::measure()
}
