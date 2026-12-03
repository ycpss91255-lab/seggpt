use image::{GrayImage, RgbImage};
use seggpt_rs::{Input, Mode, Pixels, SegGpt};
use std::{
    env,
    error::Error,
    io::{self, Write},
    path::PathBuf,
    process::ExitCode,
};

const USAGE: &str = "Usage: seggpt-infer MODEL_DIR TARGET OUTPUT REF MASK [REF MASK ...]
Run CUDA FP32 instance segmentation. Images and masks use PNG.
MODEL_DIR must contain instance_nN.onnx for N reference pairs.
  --tensorrt-context  Load a prebuilt instance_nN_ctx.onnx and its relative engine.
  --measure           Report IDLE / INFER / DONE and wait for RUN / EXIT on stdin.";

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

fn rgb_input<'a>(image: &'a RgbImage, shape: &'a [usize; 3]) -> Input<'a> {
    Input {
        shape,
        data: Pixels::U8(image.as_raw()),
    }
}

fn rgb_shape(image: &RgbImage) -> [usize; 3] {
    [image.height() as usize, image.width() as usize, 3]
}

fn checkpoint(event: &str, signal: &str) -> Result<()> {
    println!("{event}");
    io::stdout().flush()?;
    let mut line = String::new();
    io::stdin().read_line(&mut line)?;
    if line.trim_end() != signal {
        return Err(format!("expected {signal} after {event}").into());
    }
    Ok(())
}

fn infer(args: &[PathBuf], tensorrt_context: bool, measure: bool) -> Result<()> {
    let target = image::open(&args[1])?.into_rgb8();
    let target_shape = rgb_shape(&target);
    let mut images = Vec::new();
    let mut masks = Vec::new();
    for pair in args[3..].chunks_exact(2) {
        images.push(image::open(&pair[0])?.into_rgb8());
        masks.push(image::open(&pair[1])?.into_luma8());
    }
    let image_shapes: Vec<_> = images.iter().map(rgb_shape).collect();
    let mask_shapes: Vec<_> = masks
        .iter()
        .map(|mask| [mask.height() as usize, mask.width() as usize])
        .collect();
    let refs: Vec<_> = images
        .iter()
        .zip(&image_shapes)
        .map(|(image, shape)| rgb_input(image, shape))
        .collect();
    let masks: Vec<_> = masks
        .iter()
        .zip(&mask_shapes)
        .map(|(mask, shape)| Input {
            shape,
            data: Pixels::U8(mask.as_raw()),
        })
        .collect();
    let mut model = if tensorrt_context {
        SegGpt::with_tensorrt_context(&args[0])
    } else {
        SegGpt::new(&args[0])
    };
    if measure {
        model.prepare(Mode::Instance, refs.len())?;
        checkpoint("IDLE", "RUN")?;
        println!("INFER");
        io::stdout().flush()?;
    }
    let result = model.infer(
        rgb_input(&target, &target_shape),
        &refs,
        &masks,
        Mode::Instance,
        None,
    )?;
    if measure {
        checkpoint("DONE", "EXIT")?;
    }
    let pixels = result
        .mask
        .into_iter()
        .map(|foreground| u8::from(foreground) * 255)
        .collect();
    let output = GrayImage::from_raw(target.width(), target.height(), pixels)
        .ok_or("unexpected mask dimensions")?;
    output.save_with_format(&args[2], image::ImageFormat::Png)?;
    println!("inference_latency_ms={:.3}", result.inference_latency_ms);
    Ok(())
}

fn main() -> ExitCode {
    let mut args = env::args_os().skip(1).peekable();
    let mut tensorrt_context = false;
    let mut measure = false;
    while let Some(flag) = args.peek() {
        if flag == "--tensorrt-context" {
            tensorrt_context = true;
        } else if flag == "--measure" {
            measure = true;
        } else {
            break;
        }
        args.next();
    }
    let args: Vec<PathBuf> = args.map(PathBuf::from).collect();
    if args.len() == 1 && (args[0].as_os_str() == "--help" || args[0].as_os_str() == "-h") {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    if args.len() < 5 || args.len().is_multiple_of(2) {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    }
    if let Err(error) = infer(&args, tensorrt_context, measure) {
        eprintln!("{error}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
