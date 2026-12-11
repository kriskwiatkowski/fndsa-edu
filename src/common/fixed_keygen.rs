// SPDX-License-Identifier: MIT

//! Fixed-point acceptance checks for candidate keys.
//!
//! Key generation proposes `(f, g)` and later `(F, G)`; these functions decide
//! whether a candidate stays inside the operating range the signer relies on.
//! The exact NTRU relation and the per-coefficient bounds are checked by the
//! integer core instead.
//!
//! Everything here runs in Q32.32, which has 31 usable integral bits. The
//! integer norm test runs first and bounds the squared norm by 16823, so the
//! FFT magnitudes that follow cannot overflow: a degree-`n` transform
//! multiplies a squared norm by at most `n`, and `1024 * 16823` is well under
//! `2^31`.

use alloc::vec::Vec;

use super::{
    fixed_fft::{add_muladj_fft, fft, ifft, invnorm_fft, mul_autoadj_fft, poly_mulconst},
    fxr::Fxr,
};

const Q: Fxr = Fxr::from_i32(12_289);
const FG_NORM_SQUARED: Fxr = Fxr::from_i32(256 * 256);
const FG_ALPHA_LOWER: Fxr = Fxr::from_bits(0x0000_0300_1000_0000);
const FG_ALPHA_UPPER: Fxr = Fxr::from_i32(12_289 * 16);
/// `(0.9999 * 1.17 * sqrt(q))^2`, the largest orthogonalised norm accepted.
const ORTHOGONAL_NORM: Fxr = Fxr::from_scaled32(72_251_709_809_335);
const BIG_NORM_SQUARED: Fxr = Fxr::from_i32(4096 * 4096);
const ROOT_NORM_SQUARED: Fxr = Fxr::from_i32(32 * 32);

/// `||(g, -f)||^2 < (1.17^2) * q = 16822.4121`.
const FG_NORM_LIMIT: i32 = 16_823;

pub(crate) fn accepts_fg(f: &[i8], g: &[i8], logn: u32) -> bool {
    let Some(n) = checked_n(logn) else {
        return false;
    };
    if f.len() != n || g.len() != n || squared_norm(f, g) >= FG_NORM_LIMIT {
        return false;
    }

    let mut f_fft = to_fft(f, logn);
    let mut g_fft = to_fft(g, logn);
    if !within_fft_norm(&f_fft, FG_NORM_SQUARED)
        || !within_fft_norm(&g_fft, FG_NORM_SQUARED)
        || !within_alpha(&f_fft, &g_fft)
    {
        return false;
    }

    let Some(invnorm) = invnorm_fft(&f_fft, &g_fft, 0) else {
        return false;
    };
    adjoint(&mut f_fft);
    adjoint(&mut g_fft);
    poly_mulconst(&mut f_fft, Q);
    poly_mulconst(&mut g_fft, Q);
    mul_autoadj_fft(&mut f_fft, &invnorm, logn);
    mul_autoadj_fft(&mut g_fft, &invnorm, logn);
    ifft(&mut f_fft, logn);
    ifft(&mut g_fft, logn);
    squared_norm_fxr(&f_fft, &g_fft).is_some_and(|norm| norm.lt(ORTHOGONAL_NORM))
}

pub(crate) fn accepts_solution(f: &[i8], g: &[i8], big_f: &[i8], big_g: &[i8], logn: u32) -> bool {
    let Some(n) = checked_n(logn) else {
        return false;
    };
    if f.len() != n || g.len() != n || big_f.len() != n || big_g.len() != n {
        return false;
    }

    let big_f_fft = to_fft(big_f, logn);
    let big_g_fft = to_fft(big_g, logn);
    if !within_fft_norm(&big_f_fft, BIG_NORM_SQUARED)
        || !within_fft_norm(&big_g_fft, BIG_NORM_SQUARED)
    {
        return false;
    }

    let f_fft = to_fft(f, logn);
    let g_fft = to_fft(g, logn);
    let Some(invnorm) = invnorm_fft(&f_fft, &g_fft, 0) else {
        return false;
    };
    let mut k = alloc::vec![Fxr::ZERO; n];
    add_muladj_fft(&mut k, &big_f_fft, &big_g_fft, &f_fft, &g_fft, logn);
    mul_autoadj_fft(&mut k, &invnorm, logn);
    within_fft_norm(&k, ROOT_NORM_SQUARED)
}

fn checked_n(logn: u32) -> Option<usize> {
    (1..=10).contains(&logn).then_some(1usize << logn)
}

fn to_fft(values: &[i8], logn: u32) -> Vec<Fxr> {
    let mut result = values
        .iter()
        .map(|&value| Fxr::from_i32(i32::from(value)))
        .collect::<Vec<_>>();
    fft(&mut result, logn);
    result
}

fn squared_norm(left: &[i8], right: &[i8]) -> i32 {
    left.iter()
        .chain(right)
        .map(|&value| {
            let value = i32::from(value);
            value * value
        })
        .sum()
}

fn squared_norm_fxr(left: &[Fxr], right: &[Fxr]) -> Option<Fxr> {
    let mut total = Fxr::ZERO;
    for value in left.iter().chain(right) {
        total = total.add(value.sqr());
        if total.is_negative() {
            return None;
        }
    }
    Some(total)
}

fn within_alpha(f: &[Fxr], g: &[Fxr]) -> bool {
    let hn = f.len() >> 1;
    (0..hn).all(|u| {
        let norm = f[u]
            .sqr()
            .add(f[u + hn].sqr())
            .add(g[u].sqr())
            .add(g[u + hn].sqr());
        FG_ALPHA_LOWER.lt(norm) && norm.lt(FG_ALPHA_UPPER)
    })
}

fn within_fft_norm(values: &[Fxr], bound: Fxr) -> bool {
    let hn = values.len() >> 1;
    (0..hn).all(|u| values[u].sqr().add(values[u + hn].sqr()).lt(bound))
}

fn adjoint(values: &mut [Fxr]) {
    let hn = values.len() >> 1;
    for value in &mut values[hn..] {
        *value = value.neg();
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::accepts_fg;

    #[test]
    fn rejects_invalid_dimensions_and_norms() {
        assert!(!accepts_fg(&[], &[], 9));
        assert!(!accepts_fg(&vec![127; 512], &vec![127; 512], 9));
    }
}
