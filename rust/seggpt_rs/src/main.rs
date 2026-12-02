use image::{GrayImage, RgbImage};
use seggpt_rs::{normalize_pairs, resize_linear, resize_mask};
use serde_json::Value;
use std::error::Error;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const SIDE: usize = 448;

struct Case {
    id: String,
    target: RgbImage,
    refs: Vec<(RgbImage, GrayImage)>,
}

fn field<'a>(value: &'a Value, key: &str) -> Result<&'a str> {
    value[key].as_str().ok_or_else(|| format!("{key} 必須是字串").into())
}

impl Case {
    fn load(data: &Path, value: &Value) -> Result<Self> {
        let target = image::open(data.join(field(value, "target")?))?.into_rgb8();
        let refs = value["refs"]
            .as_array()
            .ok_or("refs 必須是陣列")?
            .iter()
            .map(|reference| {
                let rgb = image::open(data.join(field(reference, "image")?))?.into_rgb8();
                let mask = image::open(data.join(field(reference, "mask")?))?.into_luma8();
                Ok((rgb, mask))
            })
            .collect::<Result<_>>()?;
        Ok(Self { id: field(value, "id")?.into(), target, refs })
    }
}

struct Prepared {
    target: Vec<u8>,
    refs: Vec<Vec<u8>>,
    masks: Vec<Vec<u8>>,
    images: Vec<f32>,
    labels: Vec<f32>,
}

impl Prepared {
    fn new(case: &Case) -> Self {
        let resize_rgb = |rgb: &RgbImage| {
            resize_linear(rgb.as_raw(), rgb.width() as usize, rgb.height() as usize, SIDE, SIDE)
        };
        let target = resize_rgb(&case.target);
        let (refs, masks): (Vec<_>, Vec<_>) = case.refs.iter().map(|(rgb, mask)| {
            let mask = resize_mask(
                mask.as_raw(), mask.width() as usize, mask.height() as usize, SIDE, SIDE,
            );
            (resize_rgb(rgb), mask)
        }).unzip();
        let (images, labels) = normalize_pairs(&target, &refs, &masks);
        Self { target, refs, masks, images, labels }
    }

    fn dump(&self, out: &Path) -> Result<()> {
        fs::create_dir_all(out)?;
        fs::write(out.join("target.rgb"), &self.target)?;
        for (i, (reference, mask)) in self.refs.iter().zip(&self.masks).enumerate() {
            fs::write(out.join(format!("ref-{i}.rgb")), reference)?;
            fs::write(out.join(format!("mask-{i}.u8")), mask)?;
        }
        write_f32(&out.join("images.f32"), &self.images)?;
        write_f32(&out.join("masks.f32"), &self.labels)?;
        Ok(())
    }
}

fn write_f32(path: &Path, values: &[f32]) -> Result<()> {
    let mut file = BufWriter::new(File::create(path)?);
    for value in values {
        file.write_all(&value.to_le_bytes())?;
    }
    file.flush()?;
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut dump = false;
    let mut out = PathBuf::from("/ws/output/rust-preproc");
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--dump-preproc" => dump = true,
            "--output" => out = args.next().ok_or("--output 需要路徑")?.into(),
            _ => return Err(format!("不支援的參數 {arg}").into()),
        }
    }
    if !dump {
        return Err("請指定 --dump-preproc".into());
    }
    let data = Path::new("/ws/data/testset");
    let cases: Vec<Value> = serde_json::from_reader(File::open(data.join("cases.json"))?)?;
    for value in cases {
        let case = Case::load(data, &value)?;
        Prepared::new(&case).dump(&out.join(&case.id))?;
    }
    Ok(())
}
