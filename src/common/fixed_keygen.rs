// SPDX-License-Identifier: MIT

//! Fixed-point NTRUGEN acceptance checks.
//!
//! These checks mirror the additional range tests in
//! `ntrugen/src/ng_falcon.c`: candidate keys must remain in the Q64.64
//! operating range before the fixed signer is allowed to use them. Exact NTRU
//! relations and coefficient bounds remain checked by the integer core.

use alloc::vec::Vec;

use super::{
    fixed_fft::{add_muladj_fft, fft, ifft, invnorm_fft, mul_autoadj_fft, poly_mulconst},
    fxp::Fxp,
};

const Q: Fxp = Fxp::from_i64(12_289);
const FG_NORM_SQUARED: Fxp = Fxp::from_i64(256 * 256);
const FG_ALPHA_LOWER: Fxp = Fxp::from_raw(0x0000_0000_0000_0300_1000_0000_0000_0000);
const FG_ALPHA_UPPER: Fxp = Fxp::from_i64(12_289 * 16);
// `ng_falcon.c` stores this as a Q32.32 raw value; convert it to Q64.64.
const ORTHOGONAL_NORM: Fxp = Fxp::from_raw(72_251_709_809_335i128 << 32);
const BIG_NORM_SQUARED: Fxp = Fxp::from_i64(4096 * 4096);
const ROOT_NORM_SQUARED: Fxp = Fxp::from_i64(32 * 32);

pub(crate) fn accepts_fg(f: &[i8], g: &[i8], logn: u32) -> bool {
    let Some(n) = checked_n(logn) else {
        return false;
    };
    if f.len() != n || g.len() != n || squared_norm(f, g) >= 16_823 {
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
    squared_norm_fxp(&f_fft, &g_fft).is_some_and(|norm| norm.raw() < ORTHOGONAL_NORM.raw())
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
    let mut k = alloc::vec![Fxp::ZERO; n];
    add_muladj_fft(&mut k, &big_f_fft, &big_g_fft, &f_fft, &g_fft, logn);
    mul_autoadj_fft(&mut k, &invnorm, logn);
    within_fft_norm(&k, ROOT_NORM_SQUARED)
}

fn checked_n(logn: u32) -> Option<usize> {
    (1..=10).contains(&logn).then_some(1usize << logn)
}

fn to_fft(values: &[i8], logn: u32) -> Vec<Fxp> {
    let mut result = values
        .iter()
        .map(|&value| Fxp::from_i64(i64::from(value)))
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

fn squared_norm_fxp(left: &[Fxp], right: &[Fxp]) -> Option<Fxp> {
    let mut total = Fxp::ZERO;
    for value in left.iter().chain(right) {
        total = total.add(value.sqr());
        if total.is_negative() {
            return None;
        }
    }
    Some(total)
}

fn within_alpha(f: &[Fxp], g: &[Fxp]) -> bool {
    let hn = f.len() >> 1;
    (0..hn).all(|u| {
        let norm = f[u]
            .sqr()
            .add(f[u + hn].sqr())
            .add(g[u].sqr())
            .add(g[u + hn].sqr());
        norm.raw() > FG_ALPHA_LOWER.raw() && norm.raw() < FG_ALPHA_UPPER.raw()
    })
}

fn within_fft_norm(values: &[Fxp], bound: Fxp) -> bool {
    let hn = values.len() >> 1;
    (0..hn).all(|u| values[u].sqr().add(values[u + hn].sqr()).raw() < bound.raw())
}

fn adjoint(values: &mut [Fxp]) {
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
    fn rejects_invalid_fixed_keygen_dimensions_and_norms() {
        assert!(!accepts_fg(&[], &[], 9));
        assert!(!accepts_fg(&vec![127; 512], &vec![127; 512], 9));
    }
}
