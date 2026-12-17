//! Rectify + SGBM depth through the `opencv` crate.
//!
//! At creation it parses the factory `.conf`, builds the per-eye intrinsics
//! and the inter-eye rotation, and computes each eye's remap into its
//! rectified view under the lens model the conf writes: a radial-tangential
//! pair (k1, k2, p1, p2, k3) through `stereo_rectify` and
//! `init_undistort_rectify_map`, a fisheye pair (k1 to k4, no tangential
//! term) through `fisheye_stereo_rectify` and
//! `fisheye_init_undistort_rectify_map`. Per frame it decodes the
//! side-by-side YUYV, remaps both eyes, and runs `StereoSGBM`
//! (`MODE_SGBM_3WAY`, smoothness penalties 24 * block² and 96 * block², a
//! left-right check at 1 pixel), converting fixed-point disparity to
//! millimetres with no depth for a surface nearer than the search reaches
//! (`largest_disparity16_with_depth`) or a match outside either sensor. It
//! then clears each depth sample that stands sparse in its window
//! (`drop_sparse_depth`, a summed-area count). The
//! rectification and the matching are maintained OpenCV calls.

use opencv::calib3d::{self, StereoMatcherTrait, StereoSGBM, StereoSGBM_MODE_SGBM_3WAY};
use opencv::core::{
    BORDER_CONSTANT, BORDER_REPLICATE, CV_32FC1, CV_64FC1, Mat, MatTraitConst, Rect, Scalar,
    Size as CvSize, ToInputArray,
};
use opencv::imgproc::{
    self, COLOR_BGR2GRAY, COLOR_BGR2RGB, COLOR_YUV2BGR_YUYV, INTER_AREA, INTER_LINEAR,
};
use opencv::prelude::MatTraitConstManual;

use crate::calibration::{Lenses, StereoConf};
use crate::depth_settings::{DepthSettings, num_disparities_for};
use crate::geometry::{MAX_Z16_DEPTH_MM, RectifiedLeft, depth_mm as depth_mm_of, resized_axis};
use crate::resolution::Resolution;
use crate::size::Size;

/// Millimetre depth for a fixed geometry, backed by OpenCV.
pub struct CvDepth {
    matcher: opencv::core::Ptr<StereoSGBM>,
    map_left_x: Mat,
    map_left_y: Mat,
    map_right_x: Mat,
    map_right_y: Mat,
    left_valid: Vec<bool>,
    right_valid: Vec<bool>,
    eye_width: i32,
    eye_height: i32,
    downscale: i32,
    /// The rectified left projection the colour image is remapped into.
    rectified_left: RectifiedLeft,
    numerator: f64,
    num_disparities: u32,
}

impl CvDepth {
    /// The matcher for `resolution`'s eye size, through its section of the
    /// factory calibration `conf_text`.
    pub fn create(
        conf_text: &str,
        resolution: Resolution,
        settings: DepthSettings,
    ) -> Result<Self, String> {
        let block = settings.block_size() as i32;
        let eye = resolution.eye_size();
        if settings.downscale() > eye.height {
            return Err(format!(
                "downscale {} exceeds the eye height of {} pixels",
                settings.downscale(),
                eye.height
            ));
        }
        let downscale = settings.downscale() as i32;
        let conf = StereoConf::from_conf_str(conf_text, resolution)
            .map_err(|e| format!("calibration: {e}"))?;

        let (w, h) = (eye.width as i32, eye.height as i32);
        let size = CvSize::new(w, h);
        let k_left = matrix_3x3(conf.left.fx, conf.left.cx, conf.left.fy, conf.left.cy)?;
        let k_right = matrix_3x3(conf.right.fx, conf.right.cx, conf.right.fy, conf.right.cy)?;

        // Inter-eye rotation from the ZED (rx, cv, rz) Rodrigues vector (1x3),
        // and the translation column (3x1) with baseline on x.
        let rvec = Mat::from_slice(&[conf.rx, conf.cv, conf.rz])
            .map_err(cv)?
            .try_clone()
            .map_err(cv)?;
        let mut rotation = Mat::default();
        calib3d::rodrigues_def(&rvec, &mut rotation).map_err(cv)?;
        let translation = Mat::from_slice(&[conf.baseline, conf.ty, conf.tz])
            .map_err(cv)?
            .reshape(1, 3)
            .map_err(cv)?
            .try_clone()
            .map_err(cv)?;

        let eyes = Eyes {
            k_left,
            k_right,
            rotation,
            translation,
            size,
        };
        let Rectification {
            map_left_x,
            map_left_y,
            map_right_x,
            map_right_y,
            p1,
        } = rectify(&eyes, &conf.lenses)?;

        // Rectified focal length is P1(0,0); disparity to depth uses it, and
        // the disparity search range derives from it and the requested floor.
        let fx = *p1.at_2d::<f64>(0, 0).map_err(cv)?;
        let rectified_left = RectifiedLeft {
            fx,
            fy: *p1.at_2d::<f64>(1, 1).map_err(cv)?,
            cx: *p1.at_2d::<f64>(0, 2).map_err(cv)?,
            cy: *p1.at_2d::<f64>(1, 2).map_err(cv)?,
        };
        let baseline_mm = conf.baseline;
        let width = eye.width / settings.downscale();
        let (scaled_fx, _) = resized_axis(fx, rectified_left.cx, eye.width, width);
        let numerator = scaled_fx * baseline_mm * 16.0;
        // SGBM's first block reads from the first matched column through
        // half a block to its right. It stores disparity in signed sixteenths.
        const MAX_DISPARITIES: u32 = (i16::MAX as u32 / 16) + 1;
        let available = width.saturating_sub(settings.block_size() / 2 + 1);
        let num_disp = num_disparities_for(
            scaled_fx,
            baseline_mm,
            settings.min_depth_m(),
            available.min(MAX_DISPARITIES),
        )? as i32;

        let p1_penalty = 24 * block * block;
        let matcher = StereoSGBM::create(
            0,
            num_disp,
            block,
            p1_penalty,
            4 * p1_penalty,
            // disp12MaxDiff: the left-right check clears a pixel whose
            // disparity differs by more than this many pixels from the one the
            // right eye finds at its match, as at a band of background only
            // the left eye sees beside a near edge. OpenCV 4.6 runs any value
            // of 0 or less as 1, so ROS 2 stereo_image_proc's default of 0
            // checks at 1 pixel too. On 5 raw chest frames of the OpenArm v2
            // scene it clears about 1,450 pixels a frame, 62% of them within
            // 2 pixels of a depth edge.
            1,
            63,
            // uniquenessRatio: a match counts only when its cost beats the
            // second best by this percent, so most pixels of black, untextured
            // surfaces such as the OpenArm's gripper get no depth. On a captured
            // frame of the hand, 25 leaves 5 voxels of wrong depth against 83 at
            // zed-open-capture's demo value of 5, and keeps 83% of a table's points.
            25,
            255,
            1,
            StereoSGBM_MODE_SGBM_3WAY,
        )
        .map_err(cv)?;

        let grid = CvSize::new(w / downscale, h / downscale);
        let left_valid = valid_pixels(&map_left_x, &map_left_y, grid)?;
        let right_valid = valid_pixels(&map_right_x, &map_right_y, grid)?;
        Ok(Self {
            matcher,
            left_valid,
            right_valid,
            map_left_x,
            map_left_y,
            map_right_x,
            map_right_y,
            eye_width: w,
            eye_height: h,
            downscale,
            rectified_left,
            numerator,
            num_disparities: num_disp as u32,
        })
    }

    /// The derived disparity search range.
    #[cfg(test)]
    fn num_disparities(&self) -> u32 {
        self.num_disparities
    }

    /// The largest disparity, in sixteenths of a pixel, that reads a depth:
    /// whole disparity D - 2 of a search over 0 to D - 1. A disparity past it,
    /// within 15/16 of a pixel of D - 1, reads no depth: the surface stands
    /// nearer than the search reaches, which the ZED SDK reports as TOO_CLOSE
    /// (-Inf in its depth map, docs.stereolabs.com/docs/depth-sensing/depth-settings).
    /// SGBM matches such a surface at D - 1, where it takes no subpixel step,
    /// or a step from D - 2 toward D - 1. Through OpenCV 4.6, of the readings
    /// within 3 pixels of D - 1 on synthetic plates 1 to 32 pixels past the
    /// search, 98.9% sit at D - 1 and 1.0% between D - 2 and D - 1. On the
    /// OpenArm v2 chest ZED, in a frame of its forearm 0.134 to 0.191 m from
    /// the lens, 1,047 pixels read D - 1 (200 mm) and 217 read at most 18/16
    /// of a pixel below it (201 and 202 mm). SGBM matches a surface at
    /// D - 1.5 at D - 1 in 43 to 61% of its pixels, so a surface between
    /// D - 2 and D - 1 reads no depth too, and one at D - 2 loses the pixels,
    /// up to 26%, that SGBM leans toward D - 1.
    fn largest_disparity16_with_depth(&self) -> i16 {
        let largest = (i64::from(self.num_disparities) - 2) * 16;
        i16::try_from(largest).expect("the search fits SGBM fixed point")
    }

    /// The rectified left projection (P1 of the rectification): the camera the
    /// published colour image shows, at the eye resolution.
    pub fn rectified_left(&self) -> RectifiedLeft {
        self.rectified_left
    }

    /// The nearest depth the stream reads: the reading of
    /// `largest_disparity16_with_depth`, two pixels of disparity short of the
    /// search's end. On the OpenArm v2 chest ZED, a floor of 0.2 m searches
    /// 112 pixels, and the stream reads from 202 mm.
    pub fn min_depth_floor_mm(&self) -> f64 {
        f64::from(depth_mm_of(
            self.numerator,
            self.largest_disparity16_with_depth(),
        ))
    }

    /// The farthest depth the stream can report: the depth of the smallest
    /// disparity SGBM resolves, a sixteenth of a pixel, or the last z16
    /// reading when that is nearer.
    pub fn max_depth_mm(&self) -> f64 {
        self.numerator.min(MAX_Z16_DEPTH_MM)
    }

    pub fn out_size(&self) -> Size {
        Size {
            width: (self.eye_width / self.downscale) as u32,
            height: (self.eye_height / self.downscale) as u32,
        }
    }

    /// Rectify + match one side-by-side YUYV frame. `left_rgb` is
    /// eye_width*eye_height*3; `depth_mm` matches `out_size()`.
    ///
    /// A buffer that is not that size is refused rather than asserted: `yuyv`
    /// carries whatever the V4L2 driver handed the caller, and a short frame
    /// on the capture path must degrade to a dropped frame, not an unwind.
    pub fn process(
        &mut self,
        yuyv: &[u8],
        left_rgb: &mut [u8],
        depth_mm: &mut [u16],
    ) -> Result<(), String> {
        let (w, h) = (self.eye_width, self.eye_height);
        let (dw, dh) = (w / self.downscale, h / self.downscale);
        require_len("yuyv", yuyv.len(), (2 * w * h * 2) as usize)?;
        require_len("left_rgb", left_rgb.len(), (w * h * 3) as usize)?;
        require_len("depth_mm", depth_mm.len(), (dw * dh) as usize)?;

        // Side-by-side YUYV -> full BGR -> per-eye views.
        let yuyv_mat = Mat::from_slice(yuyv)
            .map_err(cv)?
            .reshape(2, h)
            .map_err(cv)?
            .try_clone()
            .map_err(cv)?;
        let mut frame_bgr = Mat::default();
        imgproc::cvt_color_def(&yuyv_mat, &mut frame_bgr, COLOR_YUV2BGR_YUYV).map_err(cv)?;
        let left_raw = frame_bgr.roi(Rect::new(0, 0, w, h)).map_err(cv)?;
        let right_raw = frame_bgr.roi(Rect::new(w, 0, w, h)).map_err(cv)?;

        let mut left_rect = Mat::default();
        let mut right_rect = Mat::default();
        remap_linear(
            &left_raw,
            &mut left_rect,
            &self.map_left_x,
            &self.map_left_y,
            BORDER_CONSTANT,
        )?;
        let mut left_out = Mat::default();
        imgproc::cvt_color_def(&left_rect, &mut left_out, COLOR_BGR2RGB).map_err(cv)?;
        left_rgb.copy_from_slice(left_out.data_bytes().map_err(cv)?);

        // The matcher propagates costs along a row or column. A black
        // rectification border can give a flat surface a disparity far inside it.
        remap_linear(
            &left_raw,
            &mut left_rect,
            &self.map_left_x,
            &self.map_left_y,
            BORDER_REPLICATE,
        )?;
        remap_linear(
            &right_raw,
            &mut right_rect,
            &self.map_right_x,
            &self.map_right_y,
            BORDER_REPLICATE,
        )?;

        let mut left_gray = Mat::default();
        let mut right_gray = Mat::default();
        imgproc::cvt_color_def(&left_rect, &mut left_gray, COLOR_BGR2GRAY).map_err(cv)?;
        imgproc::cvt_color_def(&right_rect, &mut right_gray, COLOR_BGR2GRAY).map_err(cv)?;
        let (left_gray, right_gray) = if self.downscale > 1 {
            let small = CvSize::new(w / self.downscale, h / self.downscale);
            (
                downscaled(&left_gray, small)?,
                downscaled(&right_gray, small)?,
            )
        } else {
            (left_gray, right_gray)
        };

        let mut disparity16 = Mat::default();
        self.matcher
            .compute(&left_gray, &right_gray, &mut disparity16)
            .map_err(cv)?;

        // depth_mm = scaled_fx * baseline_mm * 16 / disparity16, and 0
        // past `largest_disparity16_with_depth`.
        // The matcher's output is the one length not fixed by the caller, and
        // zip would silently stop at the shorter side: with the output buffer
        // reused across frames, a short disparity map would leave the tail
        // holding the previous frame's depth, published as current.
        let disp = disparity16.data_typed::<i16>().map_err(cv)?;
        require_len("disparity", disp.len(), depth_mm.len())?;
        let largest_with_depth = self.largest_disparity16_with_depth();
        for (i, (out, &d)) in depth_mm.iter_mut().zip(disp.iter()).enumerate() {
            *out = if d <= 0
                || d > largest_with_depth
                || !self.left_valid[i]
                || !right_sample(&self.right_valid, dw as usize, i, d as usize)
            {
                0
            } else {
                depth_mm_of(self.numerator, d)
            };
        }
        drop_sparse_depth(depth_mm, self.out_size().width as usize);
        Ok(())
    }
}

/// The half side, in pixels, of the window `drop_sparse_depth` counts in.
const DENSITY_RADIUS: usize = 3;
/// The share of its window, in percent, that must hold depth for a pixel to
/// keep its own. On the real ZED Mini, specks of depth in the holes the matcher
/// leaves at the OpenArm's gripper outline marked voxels 1.6 cm from a held
/// item; 50% of a 7x7 window drops them and keeps 99% of a table's and a bowl's
/// points.
const DENSITY_MIN_PERCENT: usize = 50;

/// Clears each depth sample whose square window of side 2 * DENSITY_RADIUS + 1,
/// clipped to the image, holds depth in fewer than DENSITY_MIN_PERCENT of its
/// pixels: a speck inside a hole the matcher left is no surface. The counts come
/// from a summed-area table of the samples with depth, taken before any is
/// cleared.
fn drop_sparse_depth(depth_mm: &mut [u16], width: usize) {
    let height = depth_mm.len() / width;
    let stride = width + 1;
    let mut sums = vec![0_u32; stride * (height + 1)];
    for y in 0..height {
        let mut row = 0;
        for x in 0..width {
            row += u32::from(depth_mm[y * width + x] > 0);
            sums[(y + 1) * stride + x + 1] = sums[y * stride + x + 1] + row;
        }
    }
    let sparse: Vec<usize> = (0..depth_mm.len())
        .filter(|&i| depth_mm[i] > 0)
        .filter(|&i| {
            let (x, y) = (i % width, i / width);
            let (x0, x1) = (
                x.saturating_sub(DENSITY_RADIUS),
                (x + DENSITY_RADIUS + 1).min(width),
            );
            let (y0, y1) = (
                y.saturating_sub(DENSITY_RADIUS),
                (y + DENSITY_RADIUS + 1).min(height),
            );
            let with_depth = sums[y1 * stride + x1] + sums[y0 * stride + x0]
                - sums[y0 * stride + x1]
                - sums[y1 * stride + x0];
            let window = (x1 - x0) * (y1 - y0);
            (with_depth as usize) * 100 < window * DENSITY_MIN_PERCENT
        })
        .collect();
    for i in sparse {
        depth_mm[i] = 0;
    }
}

fn cv(e: opencv::Error) -> String {
    format!("opencv: {e}")
}

/// Refuse a frame buffer that is not the length the geometry calls for, naming
/// the buffer and both lengths so the log identifies the mismatch. Lengths are
/// element counts, which differ between the u8 and u16 buffers.
fn require_len(what: &str, got: usize, want: usize) -> Result<(), String> {
    (got == want)
        .then_some(())
        .ok_or_else(|| format!("{what} length is {got}, expected {want}"))
}

fn matrix_3x3(fx: f64, cx: f64, fy: f64, cy: f64) -> Result<Mat, String> {
    Mat::from_slice_2d(&[[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
        .and_then(|m| m.try_clone())
        .map_err(cv)
        .inspect(|m| debug_assert_eq!(m.typ(), CV_64FC1))
}

/// Distortion coefficients as the column OpenCV takes.
fn coefficients(values: &[f64]) -> Result<Mat, String> {
    Mat::from_slice(values)
        .map_err(cv)?
        .reshape(1, values.len() as i32)
        .map_err(cv)?
        .try_clone()
        .map_err(cv)
}

/// The stereo pair's geometry that rectification starts from, under any
/// lens model.
struct Eyes {
    k_left: Mat,
    k_right: Mat,
    rotation: Mat,
    translation: Mat,
    size: CvSize,
}

/// Each eye's remap into its rectified view, and the rectified left
/// projection (P1).
struct Rectification {
    map_left_x: Mat,
    map_left_y: Mat,
    map_right_x: Mat,
    map_right_y: Mat,
    p1: Mat,
}

/// Rectification of `eyes` under the lens model of `lenses`, into pinhole
/// views the size of the eye whose every pixel holds the scene: alpha 0 for
/// the radial-tangential model, balance 0 and the field of view unscaled for
/// the fisheye model.
fn rectify(eyes: &Eyes, lenses: &Lenses) -> Result<Rectification, String> {
    let (left, right) = match lenses {
        Lenses::RadialTangential { left, right } => (left.as_slice(), right.as_slice()),
        Lenses::Fisheye { left, right } => (left.as_slice(), right.as_slice()),
    };
    let (dist_left, dist_right) = (coefficients(left)?, coefficients(right)?);
    let (mut r1, mut r2, mut p1, mut p2, mut q) = (
        Mat::default(),
        Mat::default(),
        Mat::default(),
        Mat::default(),
        Mat::default(),
    );
    match lenses {
        Lenses::RadialTangential { .. } => calib3d::stereo_rectify(
            &eyes.k_left,
            &dist_left,
            &eyes.k_right,
            &dist_right,
            eyes.size,
            &eyes.rotation,
            &eyes.translation,
            &mut r1,
            &mut r2,
            &mut p1,
            &mut p2,
            &mut q,
            calib3d::CALIB_ZERO_DISPARITY,
            0.0,
            eyes.size,
            None,
            None,
        ),
        Lenses::Fisheye { .. } => calib3d::fisheye_stereo_rectify(
            &eyes.k_left,
            &dist_left,
            &eyes.k_right,
            &dist_right,
            eyes.size,
            &eyes.rotation,
            &eyes.translation,
            &mut r1,
            &mut r2,
            &mut p1,
            &mut p2,
            &mut q,
            calib3d::CALIB_ZERO_DISPARITY,
            eyes.size,
            0.0,
            1.0,
        ),
    }
    .map_err(cv)?;
    let (map_left_x, map_left_y) =
        undistort_rectify_map(lenses, &eyes.k_left, &dist_left, &r1, &p1, eyes.size)?;
    let (map_right_x, map_right_y) =
        undistort_rectify_map(lenses, &eyes.k_right, &dist_right, &r2, &p2, eyes.size)?;
    Ok(Rectification {
        map_left_x,
        map_left_y,
        map_right_x,
        map_right_y,
        p1,
    })
}

/// One eye's remap (x, y) from its rectifying rotation `r` and projection
/// `p`, under the lens model of `lenses`.
fn undistort_rectify_map(
    lenses: &Lenses,
    k: &Mat,
    dist: &Mat,
    r: &Mat,
    p: &Mat,
    size: CvSize,
) -> Result<(Mat, Mat), String> {
    let (mut map_x, mut map_y) = (Mat::default(), Mat::default());
    match lenses {
        Lenses::RadialTangential { .. } => calib3d::init_undistort_rectify_map(
            k, dist, r, p, size, CV_32FC1, &mut map_x, &mut map_y,
        ),
        Lenses::Fisheye { .. } => calib3d::fisheye_init_undistort_rectify_map(
            k, dist, r, p, size, CV_32FC1, &mut map_x, &mut map_y,
        ),
    }
    .map_err(cv)?;
    Ok((map_x, map_y))
}

// A zero image remapped against a unit border records how much of each
// matching pixel comes from outside this eye, including fractional coverage.
fn valid_pixels(map_x: &Mat, map_y: &Mat, grid: CvSize) -> Result<Vec<bool>, String> {
    let zero =
        Mat::new_rows_cols_with_default(map_x.rows(), map_x.cols(), CV_32FC1, Scalar::default())
            .map_err(cv)?;
    let mut border = Mat::default();
    imgproc::remap(
        &zero,
        &mut border,
        map_x,
        map_y,
        INTER_LINEAR,
        BORDER_CONSTANT,
        Scalar::all(1.0),
    )
    .map_err(cv)?;
    let mask = downscaled(&border, grid)?;
    Ok(mask
        .data_typed::<f32>()
        .map_err(cv)?
        .iter()
        .map(|&weight| weight == 0.0)
        .collect())
}

// Both right-eye pixels under a subpixel match must be on the sensor.
fn right_sample(valid: &[bool], width: usize, pixel: usize, disparity16: usize) -> bool {
    let first = disparity16.div_ceil(16);
    first <= pixel % width && valid[pixel - first] && valid[pixel - disparity16 / 16]
}

fn remap_linear(
    src: &impl ToInputArray,
    dst: &mut Mat,
    map_x: &Mat,
    map_y: &Mat,
    border: i32,
) -> Result<(), String> {
    imgproc::remap(
        src,
        dst,
        map_x,
        map_y,
        INTER_LINEAR,
        border,
        Scalar::default(),
    )
    .map_err(cv)
}

fn downscaled(gray: &Mat, size: CvSize) -> Result<Mat, String> {
    let mut out = Mat::default();
    imgproc::resize(gray, &mut out, size, 0.0, 0.0, INTER_AREA).map_err(cv)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const RESOLUTION: Resolution = Resolution::Vga;
    const FOCAL_PX: f64 = 350.0;
    const CX: f64 = 336.0;
    const CY: f64 = 188.0;
    const BASELINE_MM: f64 = 120.0;

    /// A VGA rig with identical eyes, no distortion and no rotation between
    /// them, so rectification leaves both images where they are.
    fn ideal_vga_conf() -> String {
        let eye = format!("fx={FOCAL_PX}\nfy={FOCAL_PX}\ncx={CX}\ncy={CY}\n");
        format!(
            "[LEFT_CAM_VGA]\n{eye}[RIGHT_CAM_VGA]\n{eye}\
             [STEREO]\nBaseline={BASELINE_MM}\nRX_VGA=0\nCV_VGA=0\nRZ_VGA=0\n"
        )
    }

    /// The next value of a xorshift32 sequence, the same for every run.
    fn xorshift(state: &mut u32) -> u32 {
        *state ^= *state << 13;
        *state ^= *state >> 17;
        *state ^= *state << 5;
        *state
    }

    /// Luma noise in YUYV's limited range, the same for every run.
    fn noise_rows(width: usize, height: usize) -> Vec<Vec<u8>> {
        let mut state = 0x2545_f491_u32;
        (0..height)
            .map(|_| {
                (0..width)
                    .map(|_| 16 + (xorshift(&mut state) % 220) as u8)
                    .collect()
            })
            .collect()
    }

    /// Appends to `frame` one row of a side-by-side YUYV frame of gray eyes:
    /// `lumas` holds the left eye's row, then the right eye's.
    fn push_gray_yuyv_row(frame: &mut Vec<u8>, lumas: &[u8]) {
        let (pairs, _) = lumas.as_chunks::<2>();
        for &[y0, y1] in pairs {
            frame.extend([y0, 128, y1, 128]);
        }
    }

    /// A side-by-side YUYV frame whose right eye sees the left eye's texture
    /// moved `shift` pixels to the left: a disparity of `shift` everywhere.
    fn side_by_side_yuyv(shift: usize) -> Vec<u8> {
        let eye = RESOLUTION.eye_size();
        let (width, height) = (eye.width as usize, eye.height as usize);
        let texture = noise_rows(width + shift, height);
        let mut frame = Vec::with_capacity(2 * width * height * 2);
        for row in &texture {
            let eyes = row[..width].iter().chain(&row[shift..shift + width]);
            let lumas: Vec<u8> = eyes.copied().collect();
            push_gray_yuyv_row(&mut frame, &lumas);
        }
        frame
    }

    #[test]
    fn the_chest_camera_reports_no_depth_on_a_uniform_pair() {
        let resolution = Resolution::Hd720;
        let eye = resolution.eye_size();
        let pixels = (eye.width * eye.height) as usize;
        let mut depth = vec![0; pixels / 4];
        for (target, block) in [(0.2, 3), (0.45, 5)] {
            let settings = DepthSettings::new(target, block, 2).unwrap();
            let mut matcher =
                CvDepth::create(crate::calibration::FISHEYE_HD, resolution, settings).unwrap();
            matcher
                .process(&vec![128; pixels * 4], &mut vec![0; pixels * 3], &mut depth)
                .unwrap();
            assert!(depth.iter().all(|&mm| mm == 0), "target {target} m");
        }
    }

    #[test]
    fn even_partial_border_coverage_invalidates_a_subpixel_match() {
        // One of four source pixels borrows 1/32 of its value from outside the sensor.
        let x = Mat::from_slice_2d(&[[0.0f32, 1.0, 2.0, 3.03125], [0.0, 1.0, 2.0, 3.0]]).unwrap();
        let y = Mat::from_slice_2d(&[[0.0f32; 4], [1.0; 4]]).unwrap();
        let valid = valid_pixels(&x, &y, CvSize::new(2, 1)).unwrap();
        assert_eq!(valid, [true, false]);
        assert!(right_sample(&valid, 2, 1, 16));
        assert!(!right_sample(&valid, 2, 1, 15));
        assert!(!right_sample(&[false, true], 2, 1, 15));
        assert!(!right_sample(&valid, 2, 0, 1));
    }

    #[test]
    fn the_search_and_depth_use_the_resized_grid_when_downscale_leaves_a_remainder() {
        let settings = DepthSettings::new(0.5238, 3, 5).unwrap();
        let depth = CvDepth::create(&ideal_vga_conf(), RESOLUTION, settings).unwrap();
        let eye = RESOLUTION.eye_size();
        let geometry = crate::geometry::Geometry::new(
            eye,
            depth.rectified_left(),
            depth.out_size(),
            depth.min_depth_floor_mm(),
            depth.max_depth_mm(),
        )
        .unwrap();
        let fx = geometry.depth.intrinsics().fx;
        assert_eq!(fx, FOCAL_PX * (134.0 / 672.0));
        assert_eq!(depth.num_disparities(), 16);
        assert_eq!(
            depth.min_depth_floor_mm(),
            (fx * BASELINE_MM / 14.0).floor()
        );
    }

    #[test]
    fn rejects_searches_that_cannot_fit_the_matcher() {
        let vga = ideal_vga_conf();
        for (resolution, conf, min_depth_m, downscale, parameter) in [
            // The 96-pixel search covers all 96 columns.
            (RESOLUTION, vga.clone(), 0.064, 7, "min_depth_m"),
            // The 16-pixel search leaves one column for a block of three.
            (RESOLUTION, vga.clone(), 0.1, 39, "min_depth_m"),
            // 2,112 disparities exceed the matcher's signed fixed-point output.
            (
                Resolution::Hd2k,
                vga.replace("VGA", "2K"),
                0.02,
                1,
                "min_depth_m",
            ),
            (RESOLUTION, vga, 0.5, u32::MAX, "downscale"),
        ] {
            let settings = DepthSettings::new(min_depth_m, 3, downscale).unwrap();
            let error = CvDepth::create(&conf, resolution, settings)
                .err()
                .expect("invalid matching grid");
            assert!(error.contains(parameter), "{error}");
        }
    }

    #[test]
    fn an_ideal_rig_reads_a_uniform_disparity_as_its_depth() {
        let shift = 20;
        let settings = DepthSettings::new(0.5, 5, 1).unwrap();
        let mut depth = CvDepth::create(&ideal_vga_conf(), RESOLUTION, settings)
            .expect("an ideal calibration rectifies");
        let Size {
            width: out_width,
            height: out_height,
        } = depth.out_size();
        let eye = RESOLUTION.eye_size();
        let mut left_rgb = vec![0; (eye.width * eye.height * 3) as usize];
        let mut depth_mm = vec![0; (out_width * out_height) as usize];

        depth
            .process(&side_by_side_yuyv(shift), &mut left_rgb, &mut depth_mm)
            .unwrap();

        // Away from the borders and from the columns left of the search
        // range, where the matcher has no right pixel to compare against.
        let margin = 8;
        let first_column = depth.num_disparities() as usize + margin;
        let rows = margin..out_height as usize - margin;
        let columns = first_column..out_width as usize - margin;
        let inner: Vec<u16> = rows
            .flat_map(|y| columns.clone().map(move |x| (y, x)))
            .map(|(y, x)| depth_mm[y * out_width as usize + x])
            .collect();
        let mut measured: Vec<u16> = inner.iter().copied().filter(|&mm| mm > 0).collect();
        assert!(
            measured.len() * 10 >= inner.len() * 9,
            "only {} of {} inner pixels have a depth",
            measured.len(),
            inner.len()
        );
        measured.sort_unstable();
        let median = f64::from(measured[measured.len() / 2]);
        let expected = FOCAL_PX * BASELINE_MM / shift as f64;
        assert!(
            (median - expected).abs() <= expected * 0.01,
            "median depth {median} mm, expected {expected} mm"
        );
    }

    #[test]
    fn a_speck_of_depth_in_a_hole_is_cleared_and_a_surface_keeps_its_depth() {
        let (width, height) = (40, 30);
        // A surface fills the left half; the right half is a hole the matcher
        // left, with a 3x2 speck of depth in it.
        let mut depth_mm: Vec<u16> = (0..width * height)
            .map(|i| if i % width < width / 2 { 600 } else { 0 })
            .collect();
        for (x, y) in [(30, 14), (31, 14), (32, 14), (30, 15), (31, 15), (32, 15)] {
            depth_mm[y * width + x] = 560;
        }
        drop_sparse_depth(&mut depth_mm, width);
        for y in 0..height {
            for x in 0..width {
                let mm = depth_mm[y * width + x];
                if x < width / 2 {
                    assert_eq!(mm, 600, "the surface lost ({x}, {y})");
                } else {
                    assert_eq!(mm, 0, "({x}, {y}) in the hole kept {mm} mm");
                }
            }
        }
    }

    #[test]
    fn an_image_full_of_depth_keeps_every_sample_up_to_its_corners() {
        let (width, height) = (12, 9);
        let mut depth_mm = vec![450_u16; width * height];
        drop_sparse_depth(&mut depth_mm, width);
        assert!(depth_mm.iter().all(|&mm| mm == 450), "{depth_mm:?}");
    }

    /// The disparities of the scenes `wall_with_dark_patch_yuyv` and
    /// `wall_with_textured_plate_yuyv` draw: a textured wall, and nearer, a
    /// patch.
    const WALL_SHIFT: usize = 20;
    const PATCH_SHIFT: usize = 34;
    /// The patch's rows and its columns in the left eye.
    const PATCH_ROWS: std::ops::Range<usize> = 120..256;
    const PATCH_COLUMNS: std::ops::Range<usize> = 300..460;

    /// A side-by-side YUYV frame of the ideal VGA rig: the textured wall of
    /// `side_by_side_yuyv` at WALL_SHIFT, and in front of it a dark patch at
    /// PATCH_SHIFT whose luma is its level plus sensor noise drawn apart for
    /// each eye, as a black surface reads on the ZED: nothing in it matches
    /// between the eyes.
    fn wall_with_dark_patch_yuyv() -> Vec<u8> {
        let eye = RESOLUTION.eye_size();
        let (width, height) = (eye.width as usize, eye.height as usize);
        let texture = noise_rows(width + WALL_SHIFT, height);
        let mut state = 0x9e37_79b9_u32;
        let mut dark = move || 20 + (xorshift(&mut state) % 21) as u8;
        let mut frame = Vec::with_capacity(2 * width * height * 2);
        for (y, row) in texture.iter().enumerate() {
            let mut left = row[..width].to_vec();
            let mut right = row[WALL_SHIFT..WALL_SHIFT + width].to_vec();
            if PATCH_ROWS.contains(&y) {
                for x in PATCH_COLUMNS {
                    left[x] = dark();
                    right[x - PATCH_SHIFT] = dark();
                }
            }
            let lumas: Vec<u8> = left.into_iter().chain(right).collect();
            push_gray_yuyv_row(&mut frame, &lumas);
        }
        frame
    }

    #[test]
    fn a_dark_untextured_surface_gets_no_wrong_depth_and_the_wall_keeps_its_own() {
        let settings = DepthSettings::new(0.5, 3, 1).unwrap();
        let mut depth = CvDepth::create(&ideal_vga_conf(), RESOLUTION, settings)
            .expect("an ideal calibration rectifies");
        let Size { width, height } = depth.out_size();
        let eye = RESOLUTION.eye_size();
        let mut left_rgb = vec![0; (eye.width * eye.height * 3) as usize];
        let mut depth_mm = vec![0; (width * height) as usize];
        depth
            .process(&wall_with_dark_patch_yuyv(), &mut left_rgb, &mut depth_mm)
            .unwrap();
        let at = |y: usize, x: usize| f64::from(depth_mm[y * width as usize + x]);
        let depth_of = |shift: usize| FOCAL_PX * BASELINE_MM / shift as f64;

        // A depth inside the patch is wrong when it lies more than 2 pixels
        // of disparity from the patch's own.
        let (near, far) = (depth_of(PATCH_SHIFT + 2), depth_of(PATCH_SHIFT - 2));
        let margin = 8;
        let patch: Vec<f64> = (PATCH_ROWS.start + margin..PATCH_ROWS.end - margin)
            .flat_map(|y| {
                (PATCH_COLUMNS.start + margin..PATCH_COLUMNS.end - margin).map(move |x| (y, x))
            })
            .map(|(y, x)| at(y, x))
            .collect();
        let wrong = patch
            .iter()
            .filter(|&&mm| mm > 0.0 && !(near..=far).contains(&mm))
            .count();
        assert!(
            wrong * 100 <= patch.len(),
            "{wrong} of {} patch pixels read a depth that is not the patch's",
            patch.len()
        );

        // The wall above the patch, right of the columns the search cannot
        // reach, keeps its depth.
        let first_column = depth.num_disparities() as usize + margin;
        let wall: Vec<f64> = (margin..PATCH_ROWS.start - margin)
            .flat_map(|y| (first_column..width as usize - margin).map(move |x| (y, x)))
            .map(|(y, x)| at(y, x))
            .collect();
        assert_most_read_the_depth_of("wall", &wall, WALL_SHIFT);
    }

    /// Asserts that at least 90% of the `surface`'s `samples` read, within
    /// 2%, the depth of a disparity of `shift` pixels.
    fn assert_most_read_the_depth_of(surface: &str, samples: &[f64], shift: usize) {
        let expected = FOCAL_PX * BASELINE_MM / shift as f64;
        let right = samples
            .iter()
            .filter(|&&mm| (mm - expected).abs() <= expected * 0.02)
            .count();
        assert!(
            right * 10 >= samples.len() * 9,
            "only {right} of {} {surface} pixels read the {surface}'s {expected} mm",
            samples.len()
        );
    }

    /// The wall `fisheye_wall_yuyv` draws: square to the rig, this far ahead.
    const WALL_MM: f64 = 1000.0;
    /// The wall's texture cell, 4.2 pixels at the image centre at WALL_MM.
    const WALL_CELL_MM: f64 = 12.0;

    /// The ideal VGA rig's eyes as equidistant fisheye lenses, with no
    /// distortion beyond the equidistant projection.
    fn fisheye_vga_conf() -> String {
        ideal_vga_conf().replace(
            &format!("cy={CY}\n"),
            &format!("cy={CY}\nk1=0\nk2=0\nk3=0\nk4=0\n"),
        )
    }

    /// Value noise on the wall: a hashed luma at each lattice point,
    /// bilinear between them, in YUYV's limited range.
    fn wall_luma(x_mm: f64, y_mm: f64) -> u8 {
        let lattice = |i: f64, j: f64| {
            let mut h = (i as i64 as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                ^ (j as i64 as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f);
            h ^= h >> 31;
            h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
            h ^= h >> 29;
            (h >> 11) as f64 / (1u64 << 53) as f64
        };
        let (gx, gy) = (x_mm / WALL_CELL_MM, y_mm / WALL_CELL_MM);
        let (ix, iy) = (gx.floor(), gy.floor());
        let (fx, fy) = (gx - ix, gy - iy);
        let top = lattice(ix, iy) * (1.0 - fx) + lattice(ix + 1.0, iy) * fx;
        let bottom = lattice(ix, iy + 1.0) * (1.0 - fx) + lattice(ix + 1.0, iy + 1.0) * fx;
        (16.0 + 219.0 * (top * (1.0 - fy) + bottom * fy)) as u8
    }

    /// A side-by-side YUYV frame of the wall WALL_MM ahead, through
    /// equidistant lenses: the image point of a ray at angle θ from the axis
    /// lies FOCAL_PX * θ pixels from the centre. The right eye sits
    /// BASELINE_MM right of the left.
    fn fisheye_wall_yuyv() -> Vec<u8> {
        let eye = RESOLUTION.eye_size();
        let (width, height) = (eye.width as usize, eye.height as usize);
        let mut frame = Vec::with_capacity(2 * width * height * 2);
        for v in 0..height {
            let lumas: Vec<u8> = [0.0, BASELINE_MM]
                .iter()
                .flat_map(|&eye_x_mm| {
                    (0..width).map(move |u| {
                        let (a, b) = ((u as f64 - CX) / FOCAL_PX, (v as f64 - CY) / FOCAL_PX);
                        let theta = a.hypot(b);
                        let tan_per_angle = if theta == 0.0 {
                            1.0
                        } else {
                            theta.tan() / theta
                        };
                        wall_luma(
                            eye_x_mm + WALL_MM * a * tan_per_angle,
                            WALL_MM * b * tan_per_angle,
                        )
                    })
                })
                .collect();
            push_gray_yuyv_row(&mut frame, &lumas);
        }
        frame
    }

    /// The median depth of the 15-pixel square at each of three columns of
    /// the middle row, a quarter, half and three quarters across: the
    /// depth `conf` reads from `frame`.
    fn depth_across(conf: &str, frame: &[u8]) -> [f64; 3] {
        let settings = DepthSettings::new(0.5, 5, 1).unwrap();
        let mut depth = CvDepth::create(conf, RESOLUTION, settings).expect("the rig rectifies");
        let Size { width, height } = depth.out_size();
        let eye = RESOLUTION.eye_size();
        let mut left_rgb = vec![0; (eye.width * eye.height * 3) as usize];
        let mut depth_mm = vec![0; (width * height) as usize];
        depth.process(frame, &mut left_rgb, &mut depth_mm).unwrap();
        [1, 2, 3].map(|quarter| {
            let (column, row) = (quarter * width as usize / 4, height as usize / 2);
            let mut patch: Vec<u16> = (row - 7..=row + 7)
                .flat_map(|y| (column - 7..=column + 7).map(move |x| (y, x)))
                .map(|(y, x)| depth_mm[y * width as usize + x])
                .filter(|&mm| mm > 0)
                .collect();
            assert!(
                patch.len() >= 15 * 15 / 2,
                "column {column}: {} pixels have a depth",
                patch.len()
            );
            patch.sort_unstable();
            f64::from(patch[patch.len() / 2])
        })
    }

    #[test]
    fn a_fisheye_rig_reads_a_flat_wall_at_one_depth_across_the_image() {
        let frame = fisheye_wall_yuyv();
        // SGBM's sixteenth of a pixel is 0.15 % of the wall's 42-pixel
        // disparity; 2 % holds that and the remap's blur of a 4-pixel cell.
        for (quarter, mm) in depth_across(&fisheye_vga_conf(), &frame)
            .into_iter()
            .enumerate()
        {
            assert!(
                (mm - WALL_MM).abs() <= WALL_MM * 0.02,
                "quarter {}: {mm} mm, the wall is {WALL_MM} mm ahead",
                quarter + 1
            );
        }
        // The same frame rectified as pinhole lenses reads the disparity
        // cos² θ of the true one: 26 % farther at a quarter across, where θ
        // is 0.48 rad.
        let [left, _, right] = depth_across(&ideal_vga_conf(), &frame);
        for mm in [left, right] {
            assert!(
                mm > WALL_MM * 1.1,
                "a pinhole rectification read {mm} mm at a side"
            );
        }
    }

    /// The texture cell, in pixels, of the wall `wall_with_textured_plate_yuyv`
    /// draws, and of the plate in front of it in the occlusion test.
    const FINE_CELL_PX: f64 = 4.0;
    /// Where on `wall_luma` the plate's texture starts, far from the wall's.
    const PLATE_TEXTURE_OFFSET_MM: f64 = 100_000.0;

    /// A side-by-side YUYV frame of the ideal VGA rig: a wall textured with
    /// `wall_luma` in cells of FINE_CELL_PX at WALL_SHIFT, and in front of it,
    /// in the patch's place, a plate at `plate_shift` with a texture of its
    /// own in cells of `plate_cell_px`. The plate hides from the right eye the
    /// `plate_shift` - WALL_SHIFT columns of wall just left of it in the left
    /// eye.
    fn wall_with_textured_plate_yuyv(plate_shift: usize, plate_cell_px: f64) -> Vec<u8> {
        let eye = RESOLUTION.eye_size();
        let (width, height) = (eye.width as usize, eye.height as usize);
        let luma = |x: usize, y: usize, offset_mm: f64, cell_px: f64| {
            let mm_per_pixel = WALL_CELL_MM / cell_px;
            wall_luma(offset_mm + x as f64 * mm_per_pixel, y as f64 * mm_per_pixel)
        };
        let on_plate = |x: usize, y: usize| PATCH_ROWS.contains(&y) && PATCH_COLUMNS.contains(&x);
        // The right eye's column x sees the surface at shift s where the left
        // eye sees it at column x + s.
        let seen = |x: usize, y: usize, plate_shift: usize, wall_shift: usize| {
            if on_plate(x + plate_shift, y) {
                luma(x + plate_shift, y, PLATE_TEXTURE_OFFSET_MM, plate_cell_px)
            } else {
                luma(x + wall_shift, y, 0.0, FINE_CELL_PX)
            }
        };
        let mut frame = Vec::with_capacity(2 * width * height * 2);
        for y in 0..height {
            let left = (0..width).map(|x| seen(x, y, 0, 0));
            let right = (0..width).map(|x| seen(x, y, plate_shift, WALL_SHIFT));
            let lumas: Vec<u8> = left.chain(right).collect();
            push_gray_yuyv_row(&mut frame, &lumas);
        }
        frame
    }

    #[test]
    fn the_wall_only_the_left_eye_sees_beside_a_near_plate_gets_little_depth() {
        let settings = DepthSettings::new(0.5, 3, 1).unwrap();
        let mut depth = CvDepth::create(&ideal_vga_conf(), RESOLUTION, settings)
            .expect("an ideal calibration rectifies");
        let Size { width, height } = depth.out_size();
        let eye = RESOLUTION.eye_size();
        let mut left_rgb = vec![0; (eye.width * eye.height * 3) as usize];
        let mut depth_mm = vec![0; (width * height) as usize];
        depth
            .process(
                &wall_with_textured_plate_yuyv(PATCH_SHIFT, FINE_CELL_PX),
                &mut left_rgb,
                &mut depth_mm,
            )
            .unwrap();
        let margin = 8;
        let samples = |columns: std::ops::Range<usize>| -> Vec<f64> {
            (PATCH_ROWS.start + margin..PATCH_ROWS.end - margin)
                .flat_map(|y| columns.clone().map(move |x| (y, x)))
                .map(|(y, x)| f64::from(depth_mm[y * width as usize + x]))
                .collect()
        };

        // The left-right check clears the band: the right eye sees the plate
        // where the left eye sees the band's wall. 9% of the band keeps a
        // depth on this frame.
        let band_start = PATCH_COLUMNS.start - (PATCH_SHIFT - WALL_SHIFT);
        let band = samples(band_start..PATCH_COLUMNS.start);
        let with_depth = band.iter().filter(|&&mm| mm > 0.0).count();
        assert!(
            with_depth * 5 <= band.len(),
            "{with_depth} of {} band pixels read a depth",
            band.len()
        );

        // The plate, and the wall left of the band and right of the columns
        // the search cannot reach, keep their depths.
        let plate = samples(PATCH_COLUMNS.start + margin..PATCH_COLUMNS.end - margin);
        assert_most_read_the_depth_of("plate", &plate, PATCH_SHIFT);
        let first_column = depth.num_disparities() as usize + margin;
        let wall = samples(first_column..band_start - margin);
        assert_most_read_the_depth_of("wall", &wall, WALL_SHIFT);
    }

    /// The search range the ideal VGA rig derives for a floor of 0.5 m:
    /// 350 * 120 / 500 = 84 disparities, rounded up to a multiple of 16.
    const SEARCH_AT_HALF_A_METRE: usize = 96;
    /// The largest disparity in that search.
    const LARGEST_SEARCHED: usize = SEARCH_AT_HALF_A_METRE - 1;
    /// A plate texture in cells of 32 pixels. SGBM matches such a plate 1 to
    /// 32 pixels past its search at the search's largest disparity, in 32 to
    /// 100% of its pixels. A plate in cells of FINE_CELL_PX 2 to 24 pixels
    /// past the search gets a match in at most 3 of its 17,280 pixels.
    const COARSE_CELL_PX: f64 = 32.0;

    /// The depths the ideal VGA rig reads, at a floor of 0.5 m, block 3 and
    /// full scale, for the plate `wall_with_textured_plate_yuyv` draws at
    /// `plate_shift` in cells of `plate_cell_px`, 8 pixels in from its edges.
    fn plate_depths(plate_shift: usize, plate_cell_px: f64) -> Vec<f64> {
        let settings = DepthSettings::new(0.5, 3, 1).unwrap();
        let mut depth = CvDepth::create(&ideal_vga_conf(), RESOLUTION, settings)
            .expect("an ideal calibration rectifies");
        assert_eq!(depth.num_disparities() as usize, SEARCH_AT_HALF_A_METRE);
        let Size { width, height } = depth.out_size();
        let eye = RESOLUTION.eye_size();
        let mut left_rgb = vec![0; (eye.width * eye.height * 3) as usize];
        let mut depth_mm = vec![0; (width * height) as usize];
        depth
            .process(
                &wall_with_textured_plate_yuyv(plate_shift, plate_cell_px),
                &mut left_rgb,
                &mut depth_mm,
            )
            .unwrap();
        let margin = 8;
        (PATCH_ROWS.start + margin..PATCH_ROWS.end - margin)
            .flat_map(|y| {
                (PATCH_COLUMNS.start + margin..PATCH_COLUMNS.end - margin).map(move |x| (y, x))
            })
            .map(|(y, x)| f64::from(depth_mm[y * width as usize + x]))
            .collect()
    }

    #[test]
    fn a_surface_nearer_than_the_search_reaches_reads_no_depth() {
        // SGBM matches 17,270, 15,982 and 5,512 of these plates' 17,280 pixels
        // at the search's largest disparity.
        for beyond in [1, 8, 32] {
            let plate = plate_depths(LARGEST_SEARCHED + beyond, COARSE_CELL_PX);
            let with_depth = plate.iter().filter(|&&mm| mm > 0.0).count();
            assert!(
                with_depth * 100 <= plate.len(),
                "{with_depth} of {} pixels of a plate {beyond} pixels past the search read a \
                 depth",
                plate.len()
            );
        }
    }

    #[test]
    fn a_surface_just_inside_the_search_keeps_its_depth() {
        // A pixel inside the search's largest disparity: the largest whole
        // disparity that reads a depth. SGBM leans 1,126 of this plate's
        // 17,280 pixels past it, toward the search's largest, and those read
        // no depth.
        let shift = LARGEST_SEARCHED - 1;
        let plate = plate_depths(shift, FINE_CELL_PX);
        assert_most_read_the_depth_of("plate", &plate, shift);
    }

    #[test]
    fn the_least_depth_it_reports_is_the_nearest_depth_it_reads() {
        // The largest whole disparity that reads a depth, 94 of a search over
        // 0 to 95: 350 * 120 / 94 = 446.8 mm, which the stream carries as 446.
        let settings = DepthSettings::new(0.5, 3, 1).unwrap();
        let depth = CvDepth::create(&ideal_vga_conf(), RESOLUTION, settings)
            .expect("an ideal calibration rectifies");
        assert_eq!(depth.min_depth_floor_mm(), 446.0);

        let plate = plate_depths(LARGEST_SEARCHED - 1, FINE_CELL_PX);
        let nearest = plate
            .iter()
            .copied()
            .filter(|&mm| mm > 0.0)
            .fold(f64::INFINITY, f64::min);
        assert_eq!(nearest, depth.min_depth_floor_mm());
    }
}
