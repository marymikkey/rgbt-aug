| # | Class | Modalities | Moves boxes | Parameters | Description |
|---|---|---|---|---|---|
| 1 | GaussianNoise | rgb, ir | no | sigma_rgb: 3.0..12.0, sigma_ir: 1.0..3.0 | Additive Gaussian noise, independent per channel and per modality. |
| 2 | RayleighNoise | ir | no | scale: 2.0..10.0 | Additive Rayleigh noise on IR: positive, imitates hot pixels. |
| 3 | ExponentialNoise | ir | no | scale: 5.0..15.0 | Additive exponential noise on IR. |
| 4 | MeanFilter | rgb, ir | no | size: 3 | Box (mean) filter, 3x3 as the base step against amplified noise. |
| 5 | GaussianFilter | rgb, ir | no | sigma: 0.8..2.5 | Gaussian blur, kernel radius ceil(3 sigma). |
| 6 | MedianFilter | rgb, ir | no | size: 3 | Median filter 3x3. |
| 7 | HistEqualization | rgb, ir | no | mode: global / clahe, tiles: 8, clip: 2.0 | Histogram equalization: RGB on Y (YIQ), IR on intensity. |
| 8 | StatColorTransfer | rgb | no | strength: 0.3..1.0, lift: 10.0..40.0 | Statistical colour correction: match per-channel mean/std to low-light references. |
| 9 | YIQAugment | rgb | no | y_lift: 0.0..40.0, iq_scale: 0.5..1.0 | YIQ components: lift Y by up to +40, suppress I and Q. Full RGB->YIQ->RGB cycle. |
| 10 | GrayBinary | rgb | no | mode: gray / binary | RGB -> Gray or RGB -> Binary (Otsu threshold) to isolate the silhouette. |
| 11 | ColorRestoration | rgb | no | strength: 0.3..0.8, smooth_sigma: 1.0..3.0 | Colour restoration from night references: chroma (I, Q) looked up by luminance. |
| 12 | EdgeUnsharp | rgb, ir | no | operator: sobel / prewitt, k: 0.3..0.9, sigma: 1.0 | Unsharp masking weighted by Sobel or Prewitt gradient magnitude. |
| 13 | PatchBlend | rgb, ir | no | size: 48..128, border_frac: 0.0..0.5, n: 1..4, layout: random / checker, max_cover: 0.2 | Copy square patches inside the frame and blend them in with a soft border. |
| 14 | CropResize | rgb, ir | yes | frac: 0.7..1.0, px: 0.0..1.0, py: 0.0..1.0 | Random crop (fraction of the frame, same aspect) resized back to the full size. |
| 14 | HorizontalFlip | rgb, ir | yes | - | Mirror around the vertical axis. |
| 14 | Rotate | rgb, ir | yes | angle: -15.0..15.0 | Rotation about the image centre, angle in degrees. |
| 14 | Scale | rgb, ir | yes | factor: 0.8..1.2 | Uniform scaling about the image centre. |
| 14 | Shear | rgb, ir | yes | angle: -10.0..10.0 | Horizontal shear about the image centre, angle in degrees. |
| 14 | Translate | rgb, ir | yes | dx: -0.1..0.1, dy: -0.1..0.1 | Shift by a fraction of the image size. |
| 14 | VerticalFlip | rgb, ir | yes | - | Mirror around the horizontal axis. |
| 15 | BilateralFilter | rgb, ir | no | radius: 3..7, sigma_s: 10.0..50.0, sigma_r: 10.0..50.0 | Bilateral filter: edge-preserving smoothing, range weight on luminance. |
| 16 | IRSimulation | ir | no | polarity: white_hot / black_hot, gamma: 0.5..2.0, tonemap: 0.0..1.0, netd_mk: 20.0..80.0, mk_per_dn: 40.0, blur_sigma: 0.5..1.5, defocus: 0.0..2.0 | Pseudo-IR from RGB written into the IR slot. |
