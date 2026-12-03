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
