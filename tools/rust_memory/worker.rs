// 實驗執行檔沿用 Rust CLI 的前後處理、EP 與 session 選項。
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
        let [provider, case_id, model_dir, engine_cache] = args.as_slice() else {
            return Err("需要 provider、案例 ID、模型目錄與 cache 路徑".into());
        };
        let data = Path::new("/ws/data/testset");
        let cases: Vec<Value> = serde_json::from_reader(File::open(data.join("cases.json"))?)?;
        let value = cases.iter().find(|item| item["id"] == case_id.as_str()).ok_or("找不到案例")?;
        let case = Case::load(data, value)?;
        let n = case.refs.len();
        let environment = ort::init().build()?;
        let mut session = create_session(
            &environment, provider, n, None, Some(Path::new(model_dir)), Some(Path::new(engine_cache)),
        )?;
        checkpoint("IDLE", "RUN")?;
        println!("INFER");
        std::io::stdout().flush()?;
        let prepared = Prepared::new(&case);
        let shape = [n, 3, SIDE * 2, SIDE];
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
