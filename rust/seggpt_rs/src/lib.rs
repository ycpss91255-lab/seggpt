//! SegGPT 前處理、推論與後處理。

struct LinearTaps {
    first: usize,
    second: usize,
    low: i32,
    high: i32,
}

fn linear_taps(input: usize, output: usize, horizontal: bool) -> Vec<LinearTaps> {
    let scale = (output as f64 / input as f64).recip();
    let clamp = |index: isize| index.clamp(0, input as isize - 1) as usize;
    (0..output)
        .map(|position| {
            let coordinate = ((position as f64 + 0.5) * scale - 0.5) as f32;
            let base = coordinate.floor() as isize;
            let fraction = if horizontal && (base < 0 || base >= input as isize - 1) {
                0.0
            } else {
                coordinate - base as f32
            };
            LinearTaps {
                first: clamp(base),
                second: clamp(base + 1),
                low: ((1.0 - fraction) * 2048.0).round_ties_even() as i32,
                high: (fraction * 2048.0).round_ties_even() as i32,
            }
        })
        .collect()
}

/// 重現 OpenCV 的 RGB SIMD 線性縮放，輸出寬度需為 16 的非零倍數。
pub fn resize_linear(
    rgb: &[u8],
    width: usize,
    height: usize,
    out_width: usize,
    out_height: usize,
) -> Vec<u8> {
    assert!(
        out_width != 0 && out_width.is_multiple_of(16),
        "RGB 輸出寬度需對齊 SIMD"
    );
    let mut output = vec![0; out_width * out_height * 3];
    let sample = |x, y, channel| i32::from(rgb[(y * width + x) * 3 + channel]);
    if width == out_width * 2 && height == out_height * 2 {
        for (i, value) in output.iter_mut().enumerate() {
            let (x, y, c) = (i / 3 % out_width * 2, i / 3 / out_width * 2, i % 3);
            let sum = sample(x, y, c)
                + sample(x + 1, y, c)
                + sample(x, y + 1, c)
                + sample(x + 1, y + 1, c);
            *value = ((sum + 2) >> 2) as u8;
        }
        return output;
    }

    let columns = linear_taps(width, out_width, true);
    let rows = linear_taps(height, out_height, false);
    for (row, y) in output.chunks_exact_mut(out_width * 3).zip(rows) {
        for (pixel, x) in row.chunks_exact_mut(3).zip(&columns) {
            for (channel, value) in pixel.iter_mut().enumerate() {
                let horizontal = |row| {
                    sample(x.first, row, channel) * x.low + sample(x.second, row, channel) * x.high
                };
                // OpenCV 先分別量化兩列，再加總並四捨五入。
                let low = ((horizontal(y.first) >> 4) * y.low) >> 16;
                let high = ((horizontal(y.second) >> 4) * y.high) >> 16;
                *value = ((low + high + 2) >> 2).clamp(0, 255) as u8;
            }
        }
    }
    output
}

pub fn resize_mask(
    mask: &[u8],
    width: usize,
    height: usize,
    out_width: usize,
    out_height: usize,
) -> Vec<u8> {
    let x_scale = (out_width as f64 / width as f64).recip();
    let y_scale = (out_height as f64 / height as f64).recip();
    let mut output = Vec::with_capacity(out_width * out_height);
    for y in 0..out_height {
        let row = ((y as f64 * y_scale) as usize).min(height - 1) * width;
        for x in 0..out_width {
            let col = ((x as f64 * x_scale) as usize).min(width - 1);
            output.push(if mask[row + col] > 0 { 255 } else { 0 });
        }
    }
    output
}

const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

pub fn normalize_pairs(target: &[u8], refs: &[Vec<u8>], masks: &[Vec<u8>]) -> (Vec<f32>, Vec<f32>) {
    let mut images = Vec::with_capacity(2 * refs.len() * target.len());
    let mut labels = Vec::with_capacity(images.capacity());
    for (reference, mask) in refs.iter().zip(masks) {
        for c in 0..3 {
            let normalize = |value: u8| (f32::from(value) / 255.0 - MEAN[c]) / STD[c];
            images.extend(reference[c..].iter().step_by(3).copied().map(normalize));
            images.extend(target[c..].iter().step_by(3).copied().map(normalize));
            labels.extend(mask.iter().copied().map(normalize));
            labels.extend(std::iter::repeat_n(normalize(0), mask.len()));
        }
    }
    (images, labels)
}

pub fn denormalize(prediction: &[f32]) -> Vec<u8> {
    let plane = prediction.len() / 3;
    prediction
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let channel = index / plane;
            ((value * STD[channel] + MEAN[channel]) * 255.0).clamp(0.0, 255.0) as u8
        })
        .collect()
}

pub fn postprocess(
    prediction: &[f32],
    width: usize,
    height: usize,
    out_width: usize,
    out_height: usize,
) -> Vec<u8> {
    let rgb = denormalize(prediction);
    let plane = width * height;
    let scale_x = width as f32 / out_width as f32;
    let scale_y = height as f32 / out_height as f32;
    let mut mask = Vec::with_capacity(out_width * out_height);
    for y in 0..out_height {
        let row = ((y as f32 * scale_y) as usize).min(height - 1) * width;
        for x in 0..out_width {
            let index = row + ((x as f32 * scale_x) as usize).min(width - 1);
            let sum = u16::from(rgb[index])
                + u16::from(rgb[index + plane])
                + u16::from(rgb[index + 2 * plane]);
            mask.push(if sum > 255 { 255 } else { 0 });
        }
    }
    mask
}

#[cfg(test)]
mod api_tests;

mod api;
mod onnx;
pub use api::{Inference, Input, Mode, Pixels};
pub use onnx::{cuda_provider, SegGpt};

mod memory;
pub use memory::MemoryExperiment;

#[cfg(test)]
mod memory_experiment_tests {
    use super::MemoryExperiment;

    #[test]
    fn parses_a_single_experiment_and_defaults_to_glibc_trim() {
        let expected = if cfg!(all(target_os = "linux", target_env = "gnu")) {
            MemoryExperiment::Trim
        } else {
            MemoryExperiment::Baseline
        };
        assert_eq!(MemoryExperiment::parse(None).unwrap(), expected);
        for (name, expected) in [
            ("baseline", MemoryExperiment::Baseline),
            ("trim", MemoryExperiment::Trim),
            ("no-cpu-arena", MemoryExperiment::NoCpuArena),
            ("no-memory-pattern", MemoryExperiment::NoMemoryPattern),
            ("device-initializers", MemoryExperiment::DeviceInitializers),
            ("no-prepacking", MemoryExperiment::NoPrepacking),
            ("external-direct", MemoryExperiment::ExternalDirect),
        ] {
            assert_eq!(MemoryExperiment::parse(Some(name)).unwrap(), expected);
        }
        assert!(MemoryExperiment::parse(Some("trim,no-cpu-arena")).is_err());
    }
}
