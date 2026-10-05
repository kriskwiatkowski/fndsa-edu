// SPDX-License-Identifier: MIT

//! Q64.64 FFT polynomial operations for the fixed FN-DSA backend.
//!
//! The layout and butterflies follow `falconFixed/fft.c`; unlike the standard
//! backend, every intermediate here is [`Fxp`] and no IEEE-754 operation is
//! used. The primitive 2048th root is represented directly in Q64.64 and
//! powers are generated with the same binary powering convention as Falcon's
//! bit-reversed `fpr_gm_tab`.

use alloc::{vec, vec::Vec};

use super::fxp::Fxp;

// round(cos(pi / 1024) * 2^64), round(sin(pi / 1024) * 2^64)
const ROOT_COS: Fxp = Fxp::from_raw(0xFFFF_B10B_10E8_0E95);
const ROOT_SIN: Fxp = Fxp::from_raw(0x00C9_0FC5_F665_25D2);

pub(crate) fn fft(values: &mut [Fxp], logn: u32) {
    let n = 1usize << logn;
    debug_assert_eq!(values.len(), n);
    let hn = n >> 1;
    let mut t = hn;
    let mut m = 2usize;
    for _ in 1..logn {
        let ht = t >> 1;
        let hm = m >> 1;
        for i1 in 0..hm {
            let (sre, sim) = gm(logn, m + i1);
            let j1 = i1 * t;
            for j in j1..j1 + ht {
                let (yre, yim) = cmul(values[j + ht], values[j + ht + hn], sre, sim);
                let xre = values[j];
                let xim = values[j + hn];
                values[j] = xre.add(yre);
                values[j + hn] = xim.add(yim);
                values[j + ht] = xre.sub(yre);
                values[j + ht + hn] = xim.sub(yim);
            }
        }
        t = ht;
        m <<= 1;
    }
}

pub(crate) fn ifft(values: &mut [Fxp], logn: u32) {
    let n = 1usize << logn;
    debug_assert_eq!(values.len(), n);
    if logn == 0 {
        return;
    }
    let hn = n >> 1;
    let mut t = 1usize;
    let mut m = n;
    for _ in (2..=logn).rev() {
        let hm = m >> 1;
        let dt = t << 1;
        for (i1, j1) in (0..hn).step_by(dt).enumerate() {
            let (sre, sim) = gm(logn, hm + i1);
            for j in j1..j1 + t {
                let xre = values[j];
                let xim = values[j + hn];
                let yre = values[j + t];
                let yim = values[j + t + hn];
                values[j] = xre.add(yre);
                values[j + hn] = xim.add(yim);
                let (zre, zim) = cmul(xre.sub(yre), xim.sub(yim), sre, sim.neg());
                values[j + t] = zre;
                values[j + t + hn] = zim;
            }
        }
        t = dt;
        m = hm;
    }
    for value in values {
        *value = value.div_pow2(logn - 1);
    }
}

pub(crate) fn poly_add(left: &mut [Fxp], right: &[Fxp]) {
    for (left, right) in left.iter_mut().zip(right) {
        *left = left.add(*right);
    }
}

pub(crate) fn poly_sub(left: &mut [Fxp], right: &[Fxp]) {
    for (left, right) in left.iter_mut().zip(right) {
        *left = left.sub(*right);
    }
}

pub(crate) fn poly_neg(values: &mut [Fxp]) {
    for value in values {
        *value = value.neg();
    }
}

pub(crate) fn poly_mul_fft(left: &mut [Fxp], right: &[Fxp], logn: u32) {
    let hn = left.len() >> 1;
    debug_assert_eq!(left.len(), 1usize << logn);
    for u in 0..hn {
        let (re, im) = cmul(left[u], left[u + hn], right[u], right[u + hn]);
        left[u] = re;
        left[u + hn] = im;
    }
}

pub(crate) fn poly_muladj_fft(left: &mut [Fxp], right: &[Fxp], logn: u32) {
    let hn = left.len() >> 1;
    debug_assert_eq!(left.len(), 1usize << logn);
    for u in 0..hn {
        let (re, im) = cmul(left[u], left[u + hn], right[u], right[u + hn].neg());
        left[u] = re;
        left[u + hn] = im;
    }
}

pub(crate) fn poly_mulselfadj_fft(values: &mut [Fxp], logn: u32) {
    let hn = values.len() >> 1;
    debug_assert_eq!(values.len(), 1usize << logn);
    for u in 0..hn {
        values[u] = values[u].sqr().add(values[u + hn].sqr());
        values[u + hn] = Fxp::ZERO;
    }
}

pub(crate) fn poly_mulconst(values: &mut [Fxp], value: Fxp) {
    for coefficient in values {
        *coefficient = coefficient.mul(value);
    }
}

pub(crate) fn poly_ldl_fft(g00: &[Fxp], g01: &mut [Fxp], g11: &mut [Fxp], logn: u32) -> Option<()> {
    let hn = (1usize << logn) >> 1;
    for u in 0..hn {
        let (mure, muim) = cdiv(g01[u], g01[u + hn], g00[u], g00[u + hn])?;
        let (pre, pim) = cmul(mure, muim, g01[u], g01[u + hn].neg());
        g11[u] = g11[u].sub(pre);
        g11[u + hn] = g11[u + hn].sub(pim);
        g01[u] = mure;
        g01[u + hn] = muim.neg();
    }
    Some(())
}

pub(crate) fn poly_split_fft(values: &[Fxp], logn: u32) -> (Vec<Fxp>, Vec<Fxp>) {
    let n = 1usize << logn;
    let hn = n >> 1;
    let qn = hn >> 1;
    let mut left = vec![Fxp::ZERO; hn];
    let mut right = vec![Fxp::ZERO; hn];
    left[0] = values[0];
    right[0] = values[hn];
    for u in 0..qn {
        let are = values[u << 1];
        let aim = values[(u << 1) + hn];
        let bre = values[(u << 1) + 1];
        let bim = values[(u << 1) + 1 + hn];
        left[u] = are.add(bre).half();
        left[u + qn] = aim.add(bim).half();
        let (sre, sim) = gm(logn, u + hn);
        let (re, im) = cmul(are.sub(bre), aim.sub(bim), sre, sim.neg());
        right[u] = re.half();
        right[u + qn] = im.half();
    }
    (left, right)
}

pub(crate) fn poly_merge_fft(left: &[Fxp], right: &[Fxp], logn: u32) -> Vec<Fxp> {
    let n = 1usize << logn;
    let hn = n >> 1;
    let qn = hn >> 1;
    let mut values = vec![Fxp::ZERO; n];
    values[0] = left[0];
    values[hn] = right[0];
    for u in 0..qn {
        let (sre, sim) = gm(logn, u + hn);
        let (bre, bim) = cmul(right[u], right[u + qn], sre, sim);
        let are = left[u];
        let aim = left[u + qn];
        values[u << 1] = are.add(bre);
        values[(u << 1) + hn] = aim.add(bim);
        values[(u << 1) + 1] = are.sub(bre);
        values[(u << 1) + 1 + hn] = aim.sub(bim);
    }
    values
}

pub(crate) fn invnorm_fft(left: &[Fxp], right: &[Fxp], exponent: u32) -> Option<Vec<Fxp>> {
    if left.len() != right.len() || left.len() < 2 {
        return None;
    }
    let hn = left.len() >> 1;
    let numerator = Fxp::ONE.shl(exponent);
    let mut output = Vec::with_capacity(hn);
    for u in 0..hn {
        let denominator = left[u]
            .sqr()
            .add(left[u + hn].sqr())
            .add(right[u].sqr())
            .add(right[u + hn].sqr());
        output.push(numerator.div(denominator)?);
    }
    Some(output)
}

pub(crate) fn mul_autoadj_fft(values: &mut [Fxp], real: &[Fxp], logn: u32) {
    let hn = (1usize << logn) >> 1;
    for u in 0..hn {
        values[u] = values[u].mul(real[u]);
        values[u + hn] = values[u + hn].mul(real[u]);
    }
}

pub(crate) fn add_muladj_fft(
    out: &mut [Fxp],
    big_f: &[Fxp],
    big_g: &[Fxp],
    f: &[Fxp],
    g: &[Fxp],
    logn: u32,
) {
    let hn = (1usize << logn) >> 1;
    for u in 0..hn {
        let (a_re, a_im) = cmul(big_f[u], big_f[u + hn], f[u], f[u + hn].neg());
        let (b_re, b_im) = cmul(big_g[u], big_g[u + hn], g[u], g[u + hn].neg());
        out[u] = a_re.add(b_re);
        out[u + hn] = a_im.add(b_im);
    }
}

pub(crate) fn cmul(are: Fxp, aim: Fxp, bre: Fxp, bim: Fxp) -> (Fxp, Fxp) {
    let re = are.mul(bre).sub(aim.mul(bim));
    let im = are
        .add(aim)
        .mul(bre.add(bim))
        .sub(are.mul(bre).add(aim.mul(bim)));
    (re, im)
}

pub(crate) fn cdiv(are: Fxp, aim: Fxp, bre: Fxp, bim: Fxp) -> Option<(Fxp, Fxp)> {
    let denominator = bre.sqr().add(bim.sqr());
    Some((
        are.mul(bre).add(aim.mul(bim)).div(denominator)?,
        aim.mul(bre).sub(are.mul(bim)).div(denominator)?,
    ))
}

fn gm(logn: u32, index: usize) -> (Fxp, Fxp) {
    let exponent = bit_reverse(index, logn) << (10 - logn);
    root_power(exponent)
}

fn bit_reverse(mut value: usize, bits: u32) -> usize {
    let mut reversed = 0usize;
    for _ in 0..bits {
        reversed = (reversed << 1) | (value & 1);
        value >>= 1;
    }
    reversed
}

fn root_power(mut exponent: usize) -> (Fxp, Fxp) {
    let mut result = (Fxp::ONE, Fxp::ZERO);
    let mut base = (ROOT_COS, ROOT_SIN);
    while exponent != 0 {
        if exponent & 1 != 0 {
            result = cmul(result.0, result.1, base.0, base.1);
        }
        base = cmul(base.0, base.1, base.0, base.1);
        exponent >>= 1;
    }
    result
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::{fft, ifft, poly_merge_fft, poly_split_fft};
    use crate::common::fxp::Fxp;

    #[test]
    fn fixed_fft_round_trip_preserves_integer_coefficients() {
        let mut values = (0..512)
            .map(|value| Fxp::from_i64(value - 256))
            .collect::<Vec<_>>();
        let expected = values.clone();
        fft(&mut values, 9);
        ifft(&mut values, 9);
        assert_eq!(
            values.iter().map(|value| value.rint()).collect::<Vec<_>>(),
            expected
                .iter()
                .map(|value| value.rint())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn fixed_split_merge_is_an_identity_at_q64_precision() {
        let mut values = (0..512)
            .map(|value| Fxp::from_i64(value - 256))
            .collect::<Vec<_>>();
        fft(&mut values, 9);
        let (left, right) = poly_split_fft(&values, 9);
        let merged = poly_merge_fft(&left, &right, 9);
        for (actual, expected) in merged.iter().zip(values) {
            assert_eq!(actual.rint(), expected.rint());
        }
    }
}
