pub(crate) fn palette(classes: usize) -> Vec<[u8; 3]> {
    let levels = ((classes - 1) as f64).powf(1.0 / 3.0) as usize + 1;
    let step = 256 / levels;
    let mut colors = Vec::with_capacity(levels.pow(3) + 1);
    for r in 0..levels {
        for g in 0..levels {
            for b in 0..levels {
                colors.push([r, g, b].map(|value| (255 - value * step) as u8));
            }
        }
    }
    if !colors.contains(&[0; 3]) {
        colors.push([0; 3]);
    }
    colors
}

fn by_area(masks: &[Vec<u8>]) -> Vec<usize> {
    let mut indices: Vec<_> = (0..masks.len()).collect();
    indices.sort_by_cached_key(|&index| masks[index].iter().filter(|&&value| value > 0).count());
    indices
}

pub(crate) fn instance_masks(masks: &[Vec<u8>], ids: &[i64], classes: usize) -> Vec<Vec<u8>> {
    let mut output = vec![vec![0; masks[0].len()]; classes];
    for index in by_area(masks) {
        if let Ok(id) = usize::try_from(ids[index]) {
            for (pixel, &value) in output[id].iter_mut().zip(&masks[index]) {
                if value > 0 {
                    *pixel = 255;
                }
            }
        }
    }
    output
}

pub(crate) fn semantic_colors(masks: &[Vec<u8>], ids: &[i64], colors: &[[u8; 3]]) -> Vec<[u8; 3]> {
    let mut output = vec![[0; 3]; masks[0].len()];
    for index in by_area(masks) {
        if let Ok(id) = usize::try_from(ids[index]) {
            for (pixel, &value) in output.iter_mut().zip(&masks[index]) {
                if value > 0 {
                    *pixel = colors[id];
                }
            }
        }
    }
    output
}

pub(crate) fn semantic_argmin(
    prediction: impl IntoIterator<Item = [u8; 3]>,
    colors: &[[u8; 3]],
    pixels: usize,
) -> Vec<bool> {
    let mut result = vec![false; colors.len() * pixels];
    for (index, pixel) in prediction.into_iter().enumerate() {
        let distance = |color: &[u8; 3]| {
            // NumPy 先以 uint8 相減，其 abs 仍保留溢位後的值。
            pixel.iter().zip(color).map(|(&a, &b)| u16::from(a.wrapping_sub(b))).sum::<u16>()
        };
        let closest = colors.iter().enumerate().min_by_key(|(_, color)| distance(color)).unwrap().0;
        result[closest * pixels + index] = true;
    }
    result
}

pub(crate) fn class_ids(
    counts: &[usize],
    supplied: Option<&[&[i64]]>,
) -> Result<(usize, Vec<Vec<i64>>), String> {
    if let Some(ids) = supplied {
        if ids.len() != counts.len() || !ids.iter().zip(counts).all(|(ids, &count)| ids.len() == count) {
            return Err("class_id 必須對應每張參考遮罩的通道數".into());
        }
        let max_id = ids.iter().flat_map(|ids| ids.iter().copied()).max().unwrap_or(-1);
        let classes = if max_id < 0 {
            0
        } else {
            usize::try_from(max_id).ok().and_then(|value| value.checked_add(1))
                .ok_or("class_id 超出可表示的類別數")?
        };
        return Ok((classes, ids.iter().map(|ids| ids.to_vec()).collect()));
    }
    let count = *counts.first().ok_or("至少需要一張參考遮罩")?;
    if counts.iter().any(|&other| other != count) {
        return Err(format!("各參考遮罩的通道數須一致：{counts:?}"));
    }
    let ids: Vec<_> = (0..count as i64).collect();
    Ok((count, vec![ids; counts.len()]))
}
