// SPDX-License-Identifier: MIT

//! Falcon FFT polynomial operations.
//!
//! A real polynomial of degree `n` is stored as `n` values: the first half
//! holds real parts, the second half imaginary parts, indexed in bit-reversed
//! order. This is the floating-point transform; `fixed_fft` is the
//! fixed-point one.

use alloc::{vec, vec::Vec};

use super::fpr::Fpr;

pub(crate) fn fft(f: &mut [Fpr], logn: u32) {
    let n = 1usize << logn;
    debug_assert_eq!(f.len(), n);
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
                let (yre, yim) = cmul(f[j + ht], f[j + ht + hn], sre, sim);
                let xre = f[j];
                let xim = f[j + hn];
                f[j] = xre.add(yre);
                f[j + hn] = xim.add(yim);
                f[j + ht] = xre.sub(yre);
                f[j + ht + hn] = xim.sub(yim);
            }
        }
        t = ht;
        m <<= 1;
    }
}

pub(crate) fn ifft(f: &mut [Fpr], logn: u32) {
    let n = 1usize << logn;
    debug_assert_eq!(f.len(), n);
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
            let sim = sim.neg();
            for j in j1..j1 + t {
                let xre = f[j];
                let xim = f[j + hn];
                let yre = f[j + t];
                let yim = f[j + t + hn];
                f[j] = xre.add(yre);
                f[j + hn] = xim.add(yim);
                let (zre, zim) = cmul(xre.sub(yre), xim.sub(yim), sre, sim);
                f[j + t] = zre;
                f[j + t + hn] = zim;
            }
        }
        t = dt;
        m = hm;
    }
    let scale = Fpr::from_i64(hn as i64).inv();
    for value in f {
        *value = value.mul(scale);
    }
}

pub(crate) fn poly_add(a: &mut [Fpr], b: &[Fpr]) {
    for (left, right) in a.iter_mut().zip(b) {
        *left = left.add(*right);
    }
}

pub(crate) fn poly_sub(a: &mut [Fpr], b: &[Fpr]) {
    for (left, right) in a.iter_mut().zip(b) {
        *left = left.sub(*right);
    }
}

pub(crate) fn poly_neg(a: &mut [Fpr]) {
    for value in a {
        *value = value.neg();
    }
}

pub(crate) fn poly_mul_fft(a: &mut [Fpr], b: &[Fpr], logn: u32) {
    let hn = a.len() >> 1;
    debug_assert_eq!(a.len(), 1usize << logn);
    for u in 0..hn {
        let (re, im) = cmul(a[u], a[u + hn], b[u], b[u + hn]);
        a[u] = re;
        a[u + hn] = im;
    }
}

pub(crate) fn poly_muladj_fft(a: &mut [Fpr], b: &[Fpr], logn: u32) {
    let hn = a.len() >> 1;
    debug_assert_eq!(a.len(), 1usize << logn);
    for u in 0..hn {
        let (re, im) = cmul(a[u], a[u + hn], b[u], b[u + hn].neg());
        a[u] = re;
        a[u + hn] = im;
    }
}

pub(crate) fn poly_mulselfadj_fft(a: &mut [Fpr], logn: u32) {
    let hn = a.len() >> 1;
    debug_assert_eq!(a.len(), 1usize << logn);
    for u in 0..hn {
        a[u] = a[u].sqr().add(a[u + hn].sqr());
        a[u + hn] = Fpr::ZERO;
    }
}

pub(crate) fn poly_mulconst(a: &mut [Fpr], value: Fpr) {
    for coefficient in a {
        *coefficient = coefficient.mul(value);
    }
}

/// In-place LDL decomposition of a Gram matrix in FFT representation.
pub(crate) fn poly_ldl_fft(g00: &[Fpr], g01: &mut [Fpr], g11: &mut [Fpr], logn: u32) {
    let hn = (1usize << logn) >> 1;
    for u in 0..hn {
        let (mure, muim) = cdiv(g01[u], g01[u + hn], g00[u], g00[u + hn]);
        let (pre, pim) = cmul(mure, muim, g01[u], g01[u + hn].neg());
        g11[u] = g11[u].sub(pre);
        g11[u + hn] = g11[u + hn].sub(pim);
        g01[u] = mure;
        g01[u + hn] = muim.neg();
    }
}

pub(crate) fn poly_split_fft(f: &[Fpr], logn: u32) -> (Vec<Fpr>, Vec<Fpr>) {
    let n = 1usize << logn;
    let hn = n >> 1;
    let qn = hn >> 1;
    let mut f0 = vec![Fpr::ZERO; hn];
    let mut f1 = vec![Fpr::ZERO; hn];
    f0[0] = f[0];
    f1[0] = f[hn];
    for u in 0..qn {
        let are = f[u << 1];
        let aim = f[(u << 1) + hn];
        let bre = f[(u << 1) + 1];
        let bim = f[(u << 1) + 1 + hn];
        f0[u] = are.add(bre).half();
        f0[u + qn] = aim.add(bim).half();
        let (sre, sim) = gm(logn, u + hn);
        let (re, im) = cmul(are.sub(bre), aim.sub(bim), sre, sim.neg());
        f1[u] = re.half();
        f1[u + qn] = im.half();
    }
    (f0, f1)
}

pub(crate) fn poly_merge_fft(f0: &[Fpr], f1: &[Fpr], logn: u32) -> Vec<Fpr> {
    let n = 1usize << logn;
    let hn = n >> 1;
    let qn = hn >> 1;
    let mut f = vec![Fpr::ZERO; n];
    f[0] = f0[0];
    f[hn] = f1[0];
    for u in 0..qn {
        let (sre, sim) = gm(logn, u + hn);
        let (bre, bim) = cmul(f1[u], f1[u + qn], sre, sim);
        let are = f0[u];
        let aim = f0[u + qn];
        f[u << 1] = are.add(bre);
        f[(u << 1) + hn] = aim.add(bim);
        f[(u << 1) + 1] = are.sub(bre);
        f[(u << 1) + 1 + hn] = aim.sub(bim);
    }
    f
}

fn cmul(are: Fpr, aim: Fpr, bre: Fpr, bim: Fpr) -> (Fpr, Fpr) {
    (
        are.mul(bre).sub(aim.mul(bim)),
        are.mul(bim).add(aim.mul(bre)),
    )
}

fn cdiv(are: Fpr, aim: Fpr, bre: Fpr, bim: Fpr) -> (Fpr, Fpr) {
    let inverse = bre.sqr().add(bim.sqr()).inv();
    cmul(are, aim, bre.mul(inverse), bim.neg().mul(inverse))
}

fn gm(logn: u32, index: usize) -> (Fpr, Fpr) {
    let exponent = bit_reverse(index, logn);
    root_power(logn, exponent)
}

fn bit_reverse(mut value: usize, bits: u32) -> usize {
    let mut reversed = 0usize;
    for _ in 0..bits {
        reversed = (reversed << 1) | (value & 1);
        value >>= 1;
    }
    reversed
}

/// Return `exp(i*pi*exponent/2^logn)` without trigonometric library calls.
fn root_power(logn: u32, mut exponent: usize) -> (Fpr, Fpr) {
    let mut cosine = Fpr::ZERO;
    let mut sine = Fpr::ONE;
    for _ in 1..logn {
        cosine = Fpr::ONE.add(cosine).half().sqrt();
        sine = Fpr::ONE.sub(cosine.sqr()).sqrt();
    }

    let mut result = (Fpr::ONE, Fpr::ZERO);
    let mut base = (cosine, sine);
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
    use alloc::vec;

    use super::{Fpr, fft, ifft, poly_merge_fft, poly_mul_fft, poly_split_fft};

    #[test]
    fn fft_round_trip_preserves_coefficients() {
        let mut values = (0..512)
            .map(|value| Fpr::from_i64(value as i64 - 256))
            .collect::<vec::Vec<_>>();
        let expected = values.clone();
        fft(&mut values, 9);
        ifft(&mut values, 9);
        for (actual, expected) in values.iter().zip(expected) {
            assert_eq!(actual.rint(), expected.rint());
        }
    }

    #[test]
    fn split_merge_is_an_identity() {
        let mut values = (0..512)
            .map(|value| Fpr::from_i64(value as i64 - 256))
            .collect::<vec::Vec<_>>();
        fft(&mut values, 9);
        let (left, right) = poly_split_fft(&values, 9);
        let merged = poly_merge_fft(&left, &right, 9);
        for (actual, expected) in merged.iter().zip(values) {
            assert!((actual.0 - expected.0).abs() < 0.000_000_1);
        }
    }

    #[test]
    fn split_matches_even_and_odd_coefficients() {
        let mut values = (0..512)
            .map(|value| Fpr::from_i64(value as i64 - 256))
            .collect::<vec::Vec<_>>();
        let expected = values.clone();
        fft(&mut values, 9);
        let (mut left, mut right) = poly_split_fft(&values, 9);
        ifft(&mut left, 8);
        ifft(&mut right, 8);
        for index in 0..256 {
            assert_eq!(left[index].rint(), expected[index << 1].rint());
            assert_eq!(right[index].rint(), expected[(index << 1) + 1].rint());
        }
    }

    #[test]
    fn fft_product_is_negacyclic_product() {
        let mut left = vec![Fpr::ZERO; 512];
        let mut right = vec![Fpr::ZERO; 512];
        left[0] = Fpr::from_i64(3);
        left[1] = Fpr::from_i64(-2);
        left[511] = Fpr::from_i64(5);
        right[0] = Fpr::from_i64(7);
        right[2] = Fpr::from_i64(11);
        right[511] = Fpr::from_i64(-13);
        fft(&mut left, 9);
        fft(&mut right, 9);
        poly_mul_fft(&mut left, &right, 9);
        ifft(&mut left, 9);

        let mut expected = vec![0i64; 512];
        for (i, &a) in [3i64, -2, 0, 0].iter().enumerate() {
            if a == 0 {
                continue;
            }
            for (j, &b) in [7i64, 0, 11].iter().enumerate() {
                let index = i + j;
                expected[index] += a * b;
            }
        }
        // Terms with x^511 in either polynomial are added explicitly.
        expected[511] += 5 * 7 + 3 * -13;
        expected[0] -= (-2) * -13;
        expected[1] -= 5 * 11;
        expected[510] += 5 * 13;
        for (actual, expected) in left.iter().zip(expected) {
            assert_eq!(actual.rint(), expected);
        }
    }
}
