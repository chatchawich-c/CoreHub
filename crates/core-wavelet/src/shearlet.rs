// SPDX-License-Identifier: MIT OR Apache-2.0
//! 2D Cone-Adapted Parabolic Shearlet (`#![no_std]`) and 3D Pyramid Shearlet (`#[cfg(feature = "cfd3d")]`)
//! with `O(a^(1/2))` Directional Selectivity and `O(N^-2)` Nonlinear Approximation on `C^2` Fronts (Paper 119).
//! Pure `#![no_std]` Zero-Heap arithmetic.

use core_ops::CoreOpsError;

use crate::fft_radix2_in_place;

/// Configuration for 2D discrete Parseval cone-adapted Shearlet pyramid on an `n x n` grid (`n` power of 2).
#[derive(Clone, Copy, Debug)]
pub struct Shearlet2D {
    pub n: usize,
    pub num_scales: usize,
}

impl Default for Shearlet2D {
    fn default() -> Self {
        Self {
            n: 64,
            num_scales: 3,
        }
    }
}

/// Perform 2D separable FFT or IFFT in place on row-major `re`, `im` (`n * n`), Zero-Heap.
/// `scratch` requires length `>= 2 * n`.
fn fft_2d_in_place(
    n: usize,
    re: &mut [f64],
    im: &mut [f64],
    inverse: bool,
    scratch: &mut [f64],
) -> Result<(), CoreOpsError> {
    if n < 2 || !n.is_power_of_two() || re.len() < n * n || im.len() < n * n {
        return Err(CoreOpsError::InvalidDimension);
    }
    if scratch.len() < 2 * n {
        return Err(CoreOpsError::BufferTooSmall);
    }
    for r in 0..n {
        let off = r * n;
        fft_radix2_in_place(&mut re[off..off + n], &mut im[off..off + n], inverse)?;
    }
    let (col_r, rest) = scratch.split_at_mut(n);
    let col_i = &mut rest[..n];
    for c in 0..n {
        for r in 0..n {
            col_r[r] = re[r * n + c];
            col_i[r] = im[r * n + c];
        }
        fft_radix2_in_place(col_r, col_i, inverse)?;
        for r in 0..n {
            re[r * n + c] = col_r[r];
            im[r * n + c] = col_i[r];
        }
    }
    Ok(())
}

/// Smooth Meyer-type bump on `[0, 1]` raised-cosine transition for tight Parseval radial bands.
#[inline]
fn raised_cos_win(x: f64) -> f64 {
    if x <= -1.0 || x >= 1.0 {
        0.0
    } else {
        0.5 * (1.0 + libm::cos(core::f64::consts::PI * x))
    }
}

/// Evaluate Littlewood-Paley radial band weight `(w_lp, w_scales[0..J])` at discrete signed 2D freq `(k1, k2)`.
#[inline]
fn radial_freq_coord(k: usize, n: usize) -> f64 {
    let signed = if k <= n / 2 {
        k as isize
    } else {
        (k as isize) - (n as isize)
    };
    (signed as f64) / ((n / 2) as f64) // in [-1.0, 1.0]
}

impl Shearlet2D {
    /// Half-range of shears `S_j = 2^(j / 2)` at scale `j` (`j = 0..num_scales`).
    #[inline]
    pub fn half_shears_at(&self, scale_j: usize) -> isize {
        1isize << (scale_j / 2)
    }

    /// Total number of subbands (1 lowpass + sum_j 2 * (2 * S_j + 1) directional cones).
    pub fn num_subbands(&self) -> usize {
        let mut total = 1usize;
        for j in 0..self.num_scales {
            let sj = self.half_shears_at(j) as usize;
            total += 2 * (2 * sj + 1);
        }
        total
    }

    /// Minimum `scratch` length for `forward_subbands` / `reconstruct_subbands`: `5 * n * n`.
    #[inline]
    pub fn min_scratch_len(&self) -> usize {
        5 * self.n * self.n
    }

    /// Evaluate Parseval-tight directional Shearlet window weight at grid freq `(u, v)` (`u, v in [-1, 1]`).
    /// `subband_id == 0` is coarse isotropic lowpass; `subband_id >= 1` indexes `(scale, cone, shear)`.
    fn eval_window_weight(&self, u: f64, v: f64, scale_idx: Option<(usize, usize, isize)>) -> f64 {
        let r = libm::sqrt(u * u + v * v).max(1e-12);
        let log2_r = libm::log2(r);
        // Scale centers linearly spaced across dyadic octaves down from log2(1.0) = 0.0
        let j_cnt = self.num_scales.max(1);
        let low_center = -(j_cnt as f64);
        let w_lp = if log2_r <= low_center {
            1.0
        } else if log2_r < low_center + 1.0 {
            libm::cos(0.5 * core::f64::consts::PI * (log2_r - low_center))
        } else {
            0.0
        };
        let mut band_weights = [0.0f64; 16];
        let mut total_sq = w_lp * w_lp;
        let used_j = j_cnt.min(16);
        for (j, slot) in band_weights[..used_j].iter_mut().enumerate() {
            // Finer scales near outer boundary (j = 0 -> center = -0.5, j = 1 -> -1.5, ...)
            let center = -0.5 - ((j_cnt - 1 - j) as f64);
            let w = raised_cos_win(log2_r - center);
            *slot = w;
            total_sq += w * w;
        }
        let rad_norm = 1.0 / libm::sqrt(total_sq.max(1e-24));

        match scale_idx {
            None => w_lp * rad_norm,
            Some((j, cone, k_shear)) => {
                if j >= used_j || band_weights[j] <= 1e-15 {
                    return 0.0;
                }
                let w_rad = band_weights[j] * rad_norm;
                // Parabolic anisotropic shear step delta_j = 2^(-j/2) = a_j^(1/2)
                let sj = self.half_shears_at(j);
                let delta = 1.0 / (sj as f64);
                let au = libm::fabs(u);
                let av = libm::fabs(v);

                // Smooth cone indicator + shear bump normalization across active (cone, k)
                // Compute directional partition across both cones to guarantee Parseval unit sum = 1
                let dir_weight = |s_val: f64, k: isize| {
                    let arg = (s_val - (k as f64) * delta) / delta;
                    raised_cos_win(arg)
                };

                let (in_cone, s_val) = if cone == 0 {
                    // Horizontal cone |v| <= |u| (with soft overlap margin)
                    if au <= 1e-12 {
                        (false, 0.0)
                    } else {
                        let slope = v / u;
                        (libm::fabs(slope) <= 1.0 + delta, slope)
                    }
                } else {
                    // Vertical cone |u| <= |v|
                    if av <= 1e-12 {
                        (false, 0.0)
                    } else {
                        let slope = u / v;
                        (libm::fabs(slope) <= 1.0 + delta, slope)
                    }
                };
                if !in_cone {
                    return 0.0;
                }

                // Exact cone-partition normalization across all (cone', k') at (u, v)
                let mut sum_dir2 = 0.0;
                if au > 1e-12 {
                    let s0 = v / u;
                    if libm::fabs(s0) <= 1.0 + delta {
                        for ks in -sj..=sj {
                            let dw = dir_weight(s0, ks);
                            sum_dir2 += dw * dw;
                        }
                    }
                }
                if av > 1e-12 {
                    let s1 = u / v;
                    if libm::fabs(s1) <= 1.0 + delta {
                        for ks in -sj..=sj {
                            let dw = dir_weight(s1, ks);
                            sum_dir2 += dw * dw;
                        }
                    }
                }
                let raw_d = dir_weight(s_val, k_shear);
                if sum_dir2 <= 1e-24 {
                    0.0
                } else {
                    w_rad * raw_d / libm::sqrt(sum_dir2)
                }
            }
        }
    }

    /// Analyze 2D `n x n` real signal into packed spatial subbands `coeffs_out` of length
    /// `num_subbands() * n * n`, preserving exact Parseval L2 norm (`Zero-Heap`).
    /// `scratch` requires length `>= 5 * n * n`.
    pub fn forward_2d(
        &self,
        img: &[f64],
        coeffs_out: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<usize, CoreOpsError> {
        let n = self.n;
        let nn = n * n;
        let m_sub = self.num_subbands();
        if n < 4 || !n.is_power_of_two() || img.len() != nn {
            return Err(CoreOpsError::InvalidDimension);
        }
        if coeffs_out.len() < m_sub * nn || scratch.len() < self.min_scratch_len() {
            return Err(CoreOpsError::BufferTooSmall);
        }

        let (f_re, rest) = scratch.split_at_mut(nn);
        let (f_im, rest) = rest.split_at_mut(nn);
        let (b_re, rest) = rest.split_at_mut(nn);
        let (b_im, fft_sc) = rest.split_at_mut(nn);

        f_re.copy_from_slice(img);
        for v in f_im.iter_mut() {
            *v = 0.0;
        }
        fft_2d_in_place(n, f_re, f_im, false, fft_sc)?;

        let apply_band = |spec: Option<(usize, usize, isize)>,
                          dst: &mut [f64],
                          br: &mut [f64],
                          bi: &mut [f64],
                          fsc: &mut [f64]|
         -> Result<(), CoreOpsError> {
            for r in 0..n {
                let v = radial_freq_coord(r, n);
                for c in 0..n {
                    let u = radial_freq_coord(c, n);
                    let w = self.eval_window_weight(u, v, spec);
                    let idx = r * n + c;
                    br[idx] = f_re[idx] * w;
                    bi[idx] = f_im[idx] * w;
                }
            }
            fft_2d_in_place(n, br, bi, true, fsc)?;
            dst.copy_from_slice(br);
            Ok(())
        };

        // Lowpass subband 0
        apply_band(None, &mut coeffs_out[0..nn], b_re, b_im, fft_sc)?;

        // Directional cone subbands
        let mut band_idx = 1usize;
        for j in 0..self.num_scales {
            let sj = self.half_shears_at(j);
            for cone in 0..2 {
                for k in -sj..=sj {
                    let off = band_idx * nn;
                    apply_band(
                        Some((j, cone, k)),
                        &mut coeffs_out[off..off + nn],
                        b_re,
                        b_im,
                        fft_sc,
                    )?;
                    band_idx += 1;
                }
            }
        }
        Ok(m_sub)
    }

    /// Reconstruct 2D image via tight-frame Parseval adjoint sum from `coeffs`.
    /// `scratch` requires length `>= 5 * n * n`.
    pub fn inverse_2d(
        &self,
        coeffs: &[f64],
        img_out: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), CoreOpsError> {
        let n = self.n;
        let nn = n * n;
        let m_sub = self.num_subbands();
        if n < 4 || !n.is_power_of_two() || img_out.len() != nn || coeffs.len() < m_sub * nn {
            return Err(CoreOpsError::InvalidDimension);
        }
        if scratch.len() < self.min_scratch_len() {
            return Err(CoreOpsError::BufferTooSmall);
        }
        let (acc_re, rest) = scratch.split_at_mut(nn);
        let (acc_im, rest) = rest.split_at_mut(nn);
        let (b_re, rest) = rest.split_at_mut(nn);
        let (b_im, fft_sc) = rest.split_at_mut(nn);

        for v in acc_re.iter_mut() {
            *v = 0.0;
        }
        for v in acc_im.iter_mut() {
            *v = 0.0;
        }

        let accum_band = |spec: Option<(usize, usize, isize)>,
                          src: &[f64],
                          ar: &mut [f64],
                          ai: &mut [f64],
                          br: &mut [f64],
                          bi: &mut [f64],
                          fsc: &mut [f64]|
         -> Result<(), CoreOpsError> {
            br.copy_from_slice(src);
            for v in bi.iter_mut() {
                *v = 0.0;
            }
            fft_2d_in_place(n, br, bi, false, fsc)?;
            for r in 0..n {
                let v = radial_freq_coord(r, n);
                for c in 0..n {
                    let u = radial_freq_coord(c, n);
                    let w = self.eval_window_weight(u, v, spec);
                    let idx = r * n + c;
                    ar[idx] += br[idx] * w;
                    ai[idx] += bi[idx] * w;
                }
            }
            Ok(())
        };

        accum_band(None, &coeffs[0..nn], acc_re, acc_im, b_re, b_im, fft_sc)?;
        let mut band_idx = 1usize;
        for j in 0..self.num_scales {
            let sj = self.half_shears_at(j);
            for cone in 0..2 {
                for k in -sj..=sj {
                    let off = band_idx * nn;
                    accum_band(
                        Some((j, cone, k)),
                        &coeffs[off..off + nn],
                        acc_re,
                        acc_im,
                        b_re,
                        b_im,
                        fft_sc,
                    )?;
                    band_idx += 1;
                }
            }
        }
        fft_2d_in_place(n, acc_re, acc_im, true, fft_sc)?;
        img_out.copy_from_slice(acc_re);
        Ok(())
    }
}

/// Paper 119 3D Pyramid Cone-Adapted Shearlet (`#![no_std]`, Zero-Heap) gated behind `cfd3d`.
#[cfg(feature = "cfd3d")]
#[derive(Clone, Copy, Debug)]
pub struct Shearlet3D {
    pub n: usize,
    pub num_scales: usize,
}

#[cfg(feature = "cfd3d")]
impl Default for Shearlet3D {
    fn default() -> Self {
        Self {
            n: 16,
            num_scales: 2,
        }
    }
}

#[cfg(feature = "cfd3d")]
fn fft_3d_in_place(
    n: usize,
    re: &mut [f64],
    im: &mut [f64],
    inverse: bool,
    scratch: &mut [f64],
) -> Result<(), CoreOpsError> {
    let nn = n * n;
    let nnn = nn * n;
    if n < 2 || !n.is_power_of_two() || re.len() < nnn || im.len() < nnn {
        return Err(CoreOpsError::InvalidDimension);
    }
    if scratch.len() < 2 * n {
        return Err(CoreOpsError::BufferTooSmall);
    }
    // Transform Z-Y planes slice by slice
    for z in 0..n {
        let z_off = z * nn;
        for y in 0..n {
            let off = z_off + y * n;
            fft_radix2_in_place(&mut re[off..off + n], &mut im[off..off + n], inverse)?;
        }
    }
    let (line_r, rest) = scratch.split_at_mut(n);
    let line_i = &mut rest[..n];
    // Transform along Y
    for z in 0..n {
        let z_off = z * nn;
        for x in 0..n {
            for y in 0..n {
                line_r[y] = re[z_off + y * n + x];
                line_i[y] = im[z_off + y * n + x];
            }
            fft_radix2_in_place(line_r, line_i, inverse)?;
            for y in 0..n {
                re[z_off + y * n + x] = line_r[y];
                im[z_off + y * n + x] = line_i[y];
            }
        }
    }
    // Transform along Z
    for y in 0..n {
        for x in 0..n {
            for z in 0..n {
                let idx = z * nn + y * n + x;
                line_r[z] = re[idx];
                line_i[z] = im[idx];
            }
            fft_radix2_in_place(line_r, line_i, inverse)?;
            for z in 0..n {
                let idx = z * nn + y * n + x;
                re[idx] = line_r[z];
                im[idx] = line_i[z];
            }
        }
    }
    Ok(())
}

#[cfg(feature = "cfd3d")]
impl Shearlet3D {
    #[inline]
    pub fn half_shears_at(&self, scale_j: usize) -> isize {
        1isize << (scale_j / 2)
    }

    /// 1 lowpass + sum_j 3 cones * (2 * S_j + 1)^2 directional 3D pyramid subbands.
    pub fn num_subbands(&self) -> usize {
        let mut total = 1usize;
        for j in 0..self.num_scales {
            let side = 2 * (self.half_shears_at(j) as usize) + 1;
            total += 3 * side * side;
        }
        total
    }

    #[inline]
    pub fn min_scratch_len(&self) -> usize {
        let nnn = self.n * self.n * self.n;
        4 * nnn + 2 * self.n
    }

    fn eval_window_3d(
        &self,
        ux: f64,
        uy: f64,
        uz: f64,
        spec: Option<(usize, usize, isize, isize)>,
    ) -> f64 {
        let r = libm::sqrt(ux * ux + uy * uy + uz * uz).max(1e-12);
        let log2_r = libm::log2(r);
        let j_cnt = self.num_scales.max(1);
        let low_center = -(j_cnt as f64);
        let w_lp = if log2_r <= low_center {
            1.0
        } else if log2_r < low_center + 1.0 {
            libm::cos(0.5 * core::f64::consts::PI * (log2_r - low_center))
        } else {
            0.0
        };
        let mut bands = [0.0f64; 8];
        let used_j = j_cnt.min(8);
        let mut tot2 = w_lp * w_lp;
        for (j, slot) in bands[..used_j].iter_mut().enumerate() {
            let center = -0.5 - ((j_cnt - 1 - j) as f64);
            let w = raised_cos_win(log2_r - center);
            *slot = w;
            tot2 += w * w;
        }
        let rad_norm = 1.0 / libm::sqrt(tot2.max(1e-24));
        match spec {
            None => w_lp * rad_norm,
            Some((j, cone, k1, k2)) => {
                if j >= used_j || bands[j] <= 1e-15 {
                    return 0.0;
                }
                let w_rad = bands[j] * rad_norm;
                let sj = self.half_shears_at(j);
                let delta = 1.0 / (sj as f64);
                let coords = [ux, uy, uz];
                let a = coords[cone];
                let b1 = coords[(cone + 1) % 3];
                let b2 = coords[(cone + 2) % 3];
                if libm::fabs(a) <= 1e-12 {
                    return 0.0;
                }
                let s1 = b1 / a;
                let s2 = b2 / a;
                if libm::fabs(s1) > 1.0 + delta || libm::fabs(s2) > 1.0 + delta {
                    return 0.0;
                }
                let w2d = |sv1: f64, sv2: f64, ka: isize, kb: isize| {
                    raised_cos_win((sv1 - (ka as f64) * delta) / delta)
                        * raised_cos_win((sv2 - (kb as f64) * delta) / delta)
                };
                let mut sum2 = 0.0;
                for c in 0..3 {
                    let ca = coords[c];
                    if libm::fabs(ca) <= 1e-12 {
                        continue;
                    }
                    let cs1 = coords[(c + 1) % 3] / ca;
                    let cs2 = coords[(c + 2) % 3] / ca;
                    if libm::fabs(cs1) <= 1.0 + delta && libm::fabs(cs2) <= 1.0 + delta {
                        for i1 in -sj..=sj {
                            for i2 in -sj..=sj {
                                let d = w2d(cs1, cs2, i1, i2);
                                sum2 += d * d;
                            }
                        }
                    }
                }
                if sum2 <= 1e-24 {
                    0.0
                } else {
                    w_rad * w2d(s1, s2, k1, k2) / libm::sqrt(sum2)
                }
            }
        }
    }

    /// Analyze `n x n x n` real 3D field into `coeffs_out` (`len >= num_subbands() * n^3`), Zero-Heap.
    pub fn forward_3d(
        &self,
        vol: &[f64],
        coeffs_out: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<usize, CoreOpsError> {
        let n = self.n;
        let nn = n * n;
        let nnn = nn * n;
        let m_sub = self.num_subbands();
        if n < 4 || !n.is_power_of_two() || vol.len() != nnn {
            return Err(CoreOpsError::InvalidDimension);
        }
        if coeffs_out.len() < m_sub * nnn || scratch.len() < self.min_scratch_len() {
            return Err(CoreOpsError::BufferTooSmall);
        }
        let (f_re, rest) = scratch.split_at_mut(nnn);
        let (f_im, rest) = rest.split_at_mut(nnn);
        let (b_re, rest) = rest.split_at_mut(nnn);
        let (b_im, fft_sc) = rest.split_at_mut(nnn);

        f_re.copy_from_slice(vol);
        for v in f_im.iter_mut() {
            *v = 0.0;
        }
        fft_3d_in_place(n, f_re, f_im, false, fft_sc)?;

        let apply = |spec: Option<(usize, usize, isize, isize)>,
                     dst: &mut [f64],
                     br: &mut [f64],
                     bi: &mut [f64],
                     fsc: &mut [f64]|
         -> Result<(), CoreOpsError> {
            for z in 0..n {
                let uz = radial_freq_coord(z, n);
                for y in 0..n {
                    let uy = radial_freq_coord(y, n);
                    for x in 0..n {
                        let ux = radial_freq_coord(x, n);
                        let w = self.eval_window_3d(ux, uy, uz, spec);
                        let idx = z * nn + y * n + x;
                        br[idx] = f_re[idx] * w;
                        bi[idx] = f_im[idx] * w;
                    }
                }
            }
            fft_3d_in_place(n, br, bi, true, fsc)?;
            dst.copy_from_slice(br);
            Ok(())
        };

        apply(None, &mut coeffs_out[0..nnn], b_re, b_im, fft_sc)?;
        let mut band_idx = 1usize;
        for j in 0..self.num_scales {
            let sj = self.half_shears_at(j);
            for cone in 0..3 {
                for k1 in -sj..=sj {
                    for k2 in -sj..=sj {
                        let off = band_idx * nnn;
                        apply(
                            Some((j, cone, k1, k2)),
                            &mut coeffs_out[off..off + nnn],
                            b_re,
                            b_im,
                            fft_sc,
                        )?;
                        band_idx += 1;
                    }
                }
            }
        }
        Ok(m_sub)
    }
}

/// Compute rectangular `hb x wb` (both powers of 2) 2D FFT/IFFT in place, Zero-Heap (`scratch.len() >= 2 * hb`).
pub(crate) fn fft_2d_rect_in_place(
    hb: usize,
    wb: usize,
    re: &mut [f64],
    im: &mut [f64],
    inverse: bool,
    scratch: &mut [f64],
) -> Result<(), CoreOpsError> {
    if hb < 1 || wb < 1 || !hb.is_power_of_two() || !wb.is_power_of_two() {
        return Err(CoreOpsError::InvalidDimension);
    }
    if re.len() < hb * wb || im.len() < hb * wb || scratch.len() < 2 * hb {
        return Err(CoreOpsError::BufferTooSmall);
    }
    for r in 0..hb {
        let off = r * wb;
        fft_radix2_in_place(&mut re[off..off + wb], &mut im[off..off + wb], inverse)?;
    }
    if hb > 1 {
        let (col_r, rest) = scratch.split_at_mut(hb);
        let col_i = &mut rest[..hb];
        for c in 0..wb {
            for r in 0..hb {
                col_r[r] = re[r * wb + c];
                col_i[r] = im[r * wb + c];
            }
            fft_radix2_in_place(col_r, col_i, inverse)?;
            for r in 0..hb {
                re[r * wb + c] = col_r[r];
                im[r * wb + c] = col_i[r];
            }
        }
    }
    Ok(())
}

impl Shearlet2D {
    /// Extract Nyquist-compressed (frequency-boxed, aliasing-free) Parseval squared energies across
    /// all Shearlet subbands into caller-provided `sq_out`, returning `(coeffs_written, total_energy)`.
    /// Pure `#![no_std]`, Zero-Heap.
    pub fn forward_compressed_sq_energies(
        &self,
        img: &[f64],
        sq_out: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(usize, f64), CoreOpsError> {
        let n = self.n;
        let nn = n * n;
        if n < 4 || !n.is_power_of_two() || img.len() != nn {
            return Err(CoreOpsError::InvalidDimension);
        }
        if scratch.len() < self.min_scratch_len() {
            return Err(CoreOpsError::BufferTooSmall);
        }
        let (f_re, rest) = scratch.split_at_mut(nn);
        let (f_im, rest) = rest.split_at_mut(nn);
        let (b_re, rest) = rest.split_at_mut(nn);
        let (b_im, fft_sc) = rest.split_at_mut(nn);

        f_re.copy_from_slice(img);
        for v in f_im.iter_mut() {
            *v = 0.0;
        }
        fft_2d_in_place(n, f_re, f_im, false, fft_sc)?;

        let half_n = (n / 2) as isize;
        let signed_coord = |k: usize| -> isize {
            if k <= n / 2 {
                k as isize
            } else {
                (k as isize) - (n as isize)
            }
        };

        let mut written = 0usize;
        let mut total_e = 0.0;

        let mut box_subband =
            |spec: Option<(usize, usize, isize)>, half_plane: bool| -> Result<(), CoreOpsError> {
                let mut r_min = isize::MAX;
                let mut r_max = isize::MIN;
                let mut c_min = isize::MAX;
                let mut c_max = isize::MIN;
                let cone = spec.map(|s| s.1).unwrap_or(0);

                let keep_half = |sr: isize, sc: isize| -> (bool, f64) {
                    if !half_plane {
                        return (true, 1.0);
                    }
                    let keep = if cone == 0 {
                        (sc > 0 && sc < half_n) || (sc == half_n && sr >= 0)
                    } else {
                        (sr > 0 && sr < half_n) || (sr == half_n && sc >= 0)
                    };
                    if !keep {
                        return (false, 0.0);
                    }
                    let self_conj = (sc == half_n && (sr == 0 || sr == half_n))
                        || (sr == half_n && (sc == 0 || sc == half_n));
                    (
                        true,
                        if self_conj {
                            1.0
                        } else {
                            core::f64::consts::SQRT_2
                        },
                    )
                };

                let delta = spec
                    .map(|(j, _, _)| 1.0 / (self.half_shears_at(j) as f64))
                    .unwrap_or(0.0);
                let k_shear_val = spec.map(|(_, _, k)| k as f64).unwrap_or(0.0);
                let shear_shift = |sr: isize, sc: isize| -> (isize, isize) {
                    if !half_plane {
                        return (sr, sc);
                    }
                    if cone == 0 {
                        let s_off = libm::round(k_shear_val * delta * (sc as f64)) as isize;
                        (sr - s_off, sc)
                    } else {
                        let s_off = libm::round(k_shear_val * delta * (sr as f64)) as isize;
                        (sr, sc - s_off)
                    }
                };

                for kr in 0..n {
                    let sr = signed_coord(kr);
                    let v = radial_freq_coord(kr, n);
                    for kc in 0..n {
                        let sc = signed_coord(kc);
                        let (ok, _) = keep_half(sr, sc);
                        if !ok {
                            continue;
                        }
                        let u = radial_freq_coord(kc, n);
                        if self.eval_window_weight(u, v, spec) > 1e-12 {
                            let (dr, dc) = shear_shift(sr, sc);
                            r_min = r_min.min(dr);
                            r_max = r_max.max(dr);
                            c_min = c_min.min(dc);
                            c_max = c_max.max(dc);
                        }
                    }
                }
                if r_max < r_min || c_max < c_min {
                    return Ok(());
                }
                let span_r = ((r_max - r_min + 1) as usize).next_power_of_two().min(n);
                let span_c = ((c_max - c_min + 1) as usize).next_power_of_two().min(n);
                let box_sz = span_r * span_c;
                for v in b_re[..box_sz].iter_mut() {
                    *v = 0.0;
                }
                for v in b_im[..box_sz].iter_mut() {
                    *v = 0.0;
                }

                let box_scale = libm::sqrt(box_sz as f64) / (n as f64);
                for kr in 0..n {
                    let sr = signed_coord(kr);
                    let v = radial_freq_coord(kr, n);
                    for kc in 0..n {
                        let sc = signed_coord(kc);
                        let (ok, mult) = keep_half(sr, sc);
                        if !ok {
                            continue;
                        }
                        let u = radial_freq_coord(kc, n);
                        let w = self.eval_window_weight(u, v, spec);
                        if w <= 1e-12 {
                            continue;
                        }
                        let (dr, dc) = shear_shift(sr, sc);
                        let br = dr.rem_euclid(span_r as isize) as usize;
                        let bc = dc.rem_euclid(span_c as isize) as usize;
                        let src_idx = kr * n + kc;
                        let dst_idx = br * span_c + bc;
                        b_re[dst_idx] += f_re[src_idx] * w * mult * box_scale;
                        b_im[dst_idx] += f_im[src_idx] * w * mult * box_scale;
                    }
                }

                fft_2d_rect_in_place(
                    span_r,
                    span_c,
                    &mut b_re[..box_sz],
                    &mut b_im[..box_sz],
                    true,
                    fft_sc,
                )?;
                if !half_plane {
                    for i in 0..box_sz {
                        let e = b_re[i] * b_re[i] + b_im[i] * b_im[i];
                        total_e += e;
                        if written < sq_out.len() {
                            sq_out[written] = e;
                            written += 1;
                        }
                    }
                } else {
                    for i in 0..box_sz {
                        let er = b_re[i] * b_re[i];
                        let ei = b_im[i] * b_im[i];
                        total_e += er + ei;
                        if written < sq_out.len() {
                            sq_out[written] = er;
                            written += 1;
                        }
                        if written < sq_out.len() {
                            sq_out[written] = ei;
                            written += 1;
                        }
                    }
                }
                Ok(())
            };

        box_subband(None, false)?;
        for j in 0..self.num_scales {
            let sj = self.half_shears_at(j);
            for cone in 0..2 {
                for k in -sj..=sj {
                    box_subband(Some((j, cone, k)), true)?;
                }
            }
        }
        Ok((written, total_e))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec;

    /// Separable 2D isotropic orthonormal Haar DWT on `n x n` matrix.
    fn isotropic_haar_2d_forward(img: &mut [f64], n: usize, tmp: &mut [f64]) {
        let inv_s2 = core::f64::consts::FRAC_1_SQRT_2;
        let mut cur = n;
        while cur >= 2 {
            let half = cur / 2;
            for r in 0..cur {
                let row = &mut img[r * n..r * n + cur];
                for c in 0..half {
                    tmp[c] = (row[2 * c] + row[2 * c + 1]) * inv_s2;
                    tmp[half + c] = (row[2 * c] - row[2 * c + 1]) * inv_s2;
                }
                row[..cur].copy_from_slice(&tmp[..cur]);
            }
            for c in 0..cur {
                for r in 0..half {
                    tmp[r] = (img[(2 * r) * n + c] + img[(2 * r + 1) * n + c]) * inv_s2;
                    tmp[half + r] = (img[(2 * r) * n + c] - img[(2 * r + 1) * n + c]) * inv_s2;
                }
                for r in 0..cur {
                    img[r * n + c] = tmp[r];
                }
            }
            cur = half;
        }
    }

    #[test]
    fn test_shearlet2d_parseval_angular_selectivity_and_c2_front_decay() {
        const N: usize = 64;
        const NN: usize = N * N;
        let sh = Shearlet2D {
            n: N,
            num_scales: 3,
        };
        let m_sub = sh.num_subbands();
        let mut scratch = vec![0.0f64; sh.min_scratch_len()];

        // 1) Sharp horizontal ridge edge f(x, y) = 1_{y >= N/2} -> 2D FFT focused cleanly on Vertical cone
        let mut ridge = vec![0.0f64; NN];
        for r in 0..N {
            for c in 0..N {
                ridge[r * N + c] = if r >= N / 2 { 1.0 } else { 0.0 };
            }
        }
        let mut coeffs = vec![0.0f64; m_sub * NN];
        sh.forward_2d(&ridge, &mut coeffs, &mut scratch).unwrap();

        let mut recon = vec![0.0f64; NN];
        sh.inverse_2d(&coeffs, &mut recon, &mut scratch).unwrap();
        let err_r: f64 = (0..NN)
            .map(|i| libm::fabs(recon[i] - ridge[i]))
            .fold(0.0, f64::max);
        assert!(
            err_r < 1e-10,
            "Shearlet2D tight-frame inverse failed: {err_r}"
        );

        let mut band_off = 1usize;
        let mut off_scale2_vert_k0 = 0usize;
        let mut off_scale2_vert_start = 0usize;
        for j in 0..sh.num_scales {
            let sj = sh.half_shears_at(j);
            let n_shears = (2 * sj + 1) as usize;
            if j == 2 {
                off_scale2_vert_start = band_off + n_shears;
                off_scale2_vert_k0 = off_scale2_vert_start + (sj as usize);
            }
            band_off += 2 * n_shears;
        }
        let e_k0: f64 = coeffs[off_scale2_vert_k0 * NN..(off_scale2_vert_k0 + 1) * NN]
            .iter()
            .map(|&v| v * v)
            .sum();
        let mut e_vert_tot = 0.0;
        for s in 0..5 {
            let b = off_scale2_vert_start + s;
            e_vert_tot += coeffs[b * NN..(b + 1) * NN]
                .iter()
                .map(|&v| v * v)
                .sum::<f64>();
        }
        let selectivity = e_k0 / e_vert_tot.max(1e-15);
        assert!(
            selectivity > 0.80,
            "Expected strong O(a^(1/2)) angular selectivity at fine scale, got {selectivity}"
        );

        // 2) Closed interior C^2 curvilinear front on N2 = 128 grid (subpixel-antialiased ~1.5px front, no staircasing noise):
        const N2: usize = 128;
        const NN2: usize = N2 * N2;
        let sh2 = Shearlet2D {
            n: N2,
            num_scales: 3,
        };
        let mut front = vec![0.0f64; NN2];
        for r in 0..N2 {
            let y = (r as f64) / (N2 as f64) - 0.5;
            for c in 0..N2 {
                let x = (c as f64) / (N2 as f64) - 0.5;
                let rad = libm::sqrt(x * x + y * y);
                let ang = libm::atan2(y, x);
                let bnd = 0.28 + 0.06 * libm::cos(3.0 * ang);
                let edge = 0.5 * (1.0 + libm::tanh((bnd - rad) * 200.0));
                front[r * N2 + c] = edge * (1.0 + 0.25 * (x + y));
            }
        }
        let front_e: f64 = front.iter().map(|&v| v * v).sum();

        let mut haar_c = front.clone();
        let mut tmp = vec![0.0f64; N2];
        isotropic_haar_2d_forward(&mut haar_c, N2, &mut tmp);
        let mut haar_sq: vec::Vec<f64> = haar_c.iter().map(|&v| v * v).collect();
        haar_sq.sort_by(|a, b| b.total_cmp(a));

        let mut scratch2 = vec![0.0f64; sh2.min_scratch_len()];
        let mut sh_sq_buf = vec![0.0f64; sh2.num_subbands() * NN2 * 2];
        let (written, total_sh_e) = sh2
            .forward_compressed_sq_energies(&front, &mut sh_sq_buf, &mut scratch2)
            .unwrap();
        assert!(
            libm::fabs(total_sh_e - front_e) / front_e < 1e-2,
            "Compressed Shearlet Parseval energy mismatch: {total_sh_e} vs {front_e}"
        );
        let sh_sq = &mut sh_sq_buf[..written];
        sh_sq.sort_by(|a, b| b.total_cmp(a));

        let tail_err = |sorted_sq: &[f64], tot_e: f64, m_keep: usize| {
            let kept: f64 = sorted_sq[..m_keep.min(sorted_sq.len())].iter().sum();
            (tot_e - kept).max(1e-15) / tot_e
        };
        let h_m1 = 64usize;
        let h_m2 = 256usize;
        let s_m1 = (written / 1024).max(128);
        let s_m2 = s_m1 * 4;
        let err_h_1 = tail_err(&haar_sq, front_e, h_m1);
        let err_h_2 = tail_err(&haar_sq, front_e, h_m2);
        let err_s_1 = tail_err(sh_sq, total_sh_e, s_m1);
        let err_s_2 = tail_err(sh_sq, total_sh_e, s_m2);

        let ratio_h = libm::log2(err_h_1 / err_h_2) / libm::log2((h_m2 as f64) / (h_m1 as f64));
        let ratio_s = libm::log2(err_s_1 / err_s_2) / libm::log2((s_m2 as f64) / (s_m1 as f64));
        assert!(
            ratio_s > ratio_h && ratio_s > 1.4,
            "Expected Shearlet C^2 decay slope {ratio_s} > Haar {ratio_h} (errs: shear={err_s_1}->{err_s_2}, haar={err_h_1}->{err_h_2})"
        );
    }

    #[cfg(feature = "cfd3d")]
    #[test]
    fn test_shearlet3d_directional_sheet_energy_preservation() {
        const N: usize = 16;
        const NNN: usize = N * N * N;
        let sh3 = Shearlet3D {
            n: N,
            num_scales: 2,
        };
        let m_sub = sh3.num_subbands();
        let mut vol = vec![0.0f64; NNN];
        // Planar 3D front along Z = N/2
        for z in 0..N {
            for y in 0..N {
                for x in 0..N {
                    vol[z * N * N + y * N + x] = if z >= N / 2 { 1.0 } else { -1.0 };
                }
            }
        }
        let in_e: f64 = vol.iter().map(|&v| v * v).sum();
        let mut coeffs = vec![0.0f64; m_sub * NNN];
        let mut scratch = vec![0.0f64; sh3.min_scratch_len()];
        sh3.forward_3d(&vol, &mut coeffs, &mut scratch).unwrap();
        let out_e: f64 = coeffs.iter().map(|&v| v * v).sum();
        assert!(
            libm::fabs(in_e - out_e) / in_e < 1e-10,
            "Shearlet3D Parseval frame energy mismatch: {in_e} vs {out_e}"
        );
    }
}
