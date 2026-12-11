// SPDX-License-Identifier: MIT

//! Fixed-point FFT over polynomials modulo `X^n + 1`.
//!
//! A real polynomial of degree `n = 2^logn` is stored as `n` coefficients: the
//! first half holds the real parts of `f(zeta^(2i+1))` for the first `n/2`
//! roots, the second half the imaginary parts. Because `f` is real, the
//! remaining roots are conjugates and carry no extra information.
//!
//! The arithmetic is supplied by the [`Fixed`] trait, so the same transform
//! runs over Q32.32 for key generation and over Q32.64 for signing. No
//! IEEE-754 operation is involved on either path.

use alloc::{vec, vec::Vec};

use super::{fxr::Fxr, roots::root_scaled64, rx::Rx};

/// The fixed-point arithmetic an FFT needs.
///
/// Implementors differ in how many integral and fractional bits they keep;
/// everything below is written so that neither choice leaks into the
/// transform.
pub(crate) trait Fixed: Copy + Default + PartialEq {
    const ZERO: Self;
    const ONE: Self;

    fn add(self, other: Self) -> Self;
    fn sub(self, other: Self) -> Self;
    fn neg(self) -> Self;
    fn mul(self, other: Self) -> Self;
    fn sqr(self) -> Self;
    fn half(self) -> Self;
    fn div2e(self, exponent: u32) -> Self;
    fn mul2e(self, exponent: u32) -> Self;
    fn div(self, divisor: Self) -> Option<Self>;

    /// `exp(i * pi * rev10(index) / 1024)`, for `index` in `[0, 1024)`.
    fn root(index: usize) -> (Self, Self);
}

/// `round(cos(..) * 2^32)` and `round(sin(..) * 2^32)` for every root, in
/// bit-reversed order.
static FXR_ROOTS: [(Fxr, Fxr); 1024] = {
    let mut table = [(Fxr::ZERO, Fxr::ZERO); 1024];
    let mut index = 0;
    while index < 1024 {
        let (cosine, sine) = root_scaled64(index);
        table[index] = (
            Fxr::from_bits((((cosine + (1 << 31)) >> 32) as i64) as u64),
            Fxr::from_bits((((sine + (1 << 31)) >> 32) as i64) as u64),
        );
        index += 1;
    }
    table
};

/// `round(cos(..) * 2^64)` and `round(sin(..) * 2^64)` for every root, in
/// bit-reversed order.
static RX_ROOTS: [(Rx, Rx); 1024] = {
    let mut table = [(Rx::ZERO, Rx::ZERO); 1024];
    let mut index = 0;
    while index < 1024 {
        let (cosine, sine) = root_scaled64(index);
        table[index] = (limbs_of(cosine), limbs_of(sine));
        index += 1;
    }
    table
};

const fn limbs_of(value: i128) -> Rx {
    Rx::from_limbs([value as u32, (value >> 32) as u32, (value >> 64) as u32])
}

impl Fixed for Fxr {
    const ZERO: Self = Fxr::ZERO;
    const ONE: Self = Fxr::ONE;

    fn add(self, other: Self) -> Self {
        Fxr::add(self, other)
    }
    fn sub(self, other: Self) -> Self {
        Fxr::sub(self, other)
    }
    fn neg(self) -> Self {
        Fxr::neg(self)
    }
    fn mul(self, other: Self) -> Self {
        Fxr::mul(self, other)
    }
    fn sqr(self) -> Self {
        Fxr::sqr(self)
    }
    fn half(self) -> Self {
        Fxr::half(self)
    }
    fn div2e(self, exponent: u32) -> Self {
        Fxr::div2e(self, exponent)
    }
    fn mul2e(self, exponent: u32) -> Self {
        Fxr::mul2e(self, exponent)
    }
    fn div(self, divisor: Self) -> Option<Self> {
        Fxr::div(self, divisor)
    }
    fn root(index: usize) -> (Self, Self) {
        FXR_ROOTS[index]
    }
}

impl Fixed for Rx {
    const ZERO: Self = Rx::ZERO;
    const ONE: Self = Rx::ONE;

    fn add(self, other: Self) -> Self {
        Rx::add(self, other)
    }
    fn sub(self, other: Self) -> Self {
        Rx::sub(self, other)
    }
    fn neg(self) -> Self {
        Rx::neg(self)
    }
    fn mul(self, other: Self) -> Self {
        Rx::mul(self, other)
    }
    fn sqr(self) -> Self {
        Rx::sqr(self)
    }
    fn half(self) -> Self {
        Rx::half(self)
    }
    fn div2e(self, exponent: u32) -> Self {
        Rx::div2e(self, exponent)
    }
    fn mul2e(self, exponent: u32) -> Self {
        Rx::mul2e(self, exponent)
    }
    fn div(self, divisor: Self) -> Option<Self> {
        Rx::div(self, divisor)
    }
    fn root(index: usize) -> (Self, Self) {
        RX_ROOTS[index]
    }
}

pub(crate) fn fft<T: Fixed>(values: &mut [T], logn: u32) {
    let n = 1usize << logn;
    debug_assert_eq!(values.len(), n);
    let hn = n >> 1;
    let mut t = hn;
    let mut m = 2usize;
    for _ in 1..logn {
        let ht = t >> 1;
        let hm = m >> 1;
        for i1 in 0..hm {
            let (sre, sim) = T::root(m + i1);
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

pub(crate) fn ifft<T: Fixed>(values: &mut [T], logn: u32) {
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
            let (sre, sim) = T::root(hm + i1);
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
        *value = value.div2e(logn - 1);
    }
}

pub(crate) fn poly_add<T: Fixed>(left: &mut [T], right: &[T]) {
    for (left, right) in left.iter_mut().zip(right) {
        *left = left.add(*right);
    }
}

pub(crate) fn poly_sub<T: Fixed>(left: &mut [T], right: &[T]) {
    for (left, right) in left.iter_mut().zip(right) {
        *left = left.sub(*right);
    }
}

pub(crate) fn poly_neg<T: Fixed>(values: &mut [T]) {
    for value in values {
        *value = value.neg();
    }
}

pub(crate) fn poly_mul_fft<T: Fixed>(left: &mut [T], right: &[T], logn: u32) {
    let hn = left.len() >> 1;
    debug_assert_eq!(left.len(), 1usize << logn);
    for u in 0..hn {
        let (re, im) = cmul(left[u], left[u + hn], right[u], right[u + hn]);
        left[u] = re;
        left[u + hn] = im;
    }
}

pub(crate) fn poly_muladj_fft<T: Fixed>(left: &mut [T], right: &[T], logn: u32) {
    let hn = left.len() >> 1;
    debug_assert_eq!(left.len(), 1usize << logn);
    for u in 0..hn {
        let (re, im) = cmul(left[u], left[u + hn], right[u], right[u + hn].neg());
        left[u] = re;
        left[u + hn] = im;
    }
}

pub(crate) fn poly_mulselfadj_fft<T: Fixed>(values: &mut [T], logn: u32) {
    let hn = values.len() >> 1;
    debug_assert_eq!(values.len(), 1usize << logn);
    for u in 0..hn {
        values[u] = values[u].sqr().add(values[u + hn].sqr());
        values[u + hn] = T::ZERO;
    }
}

pub(crate) fn poly_mulconst<T: Fixed>(values: &mut [T], value: T) {
    for coefficient in values {
        *coefficient = coefficient.mul(value);
    }
}

/// LDL decomposition of the Gram matrix `[[g00, adj(g01)], [g01, g11]]`.
///
/// On return `g01` holds the multiplier `L10` and `g11` the remaining
/// diagonal term; `g00` is unchanged.
///
/// `g00` is self-adjoint at every level of the tree, so its FFT coefficients
/// are real and the division below is by a real value. A full complex
/// division would instead form `g00 * adj(g00)` as the denominator, and the
/// square of a Gram coefficient does not fit in 31 integral bits.
///
/// Only the top-level `g00` is exactly real; deeper levels descend from the
/// `g11` that this function writes, whose imaginary part cancels only up to
/// rounding. Discarding that residue costs a relative error of the order of
/// the arithmetic's own resolution.
pub(crate) fn poly_ldl_fft<T: Fixed>(
    g00: &[T],
    g01: &mut [T],
    g11: &mut [T],
    logn: u32,
) -> Option<()> {
    let hn = (1usize << logn) >> 1;
    for u in 0..hn {
        let divisor = g00[u];
        let mure = g01[u].div(divisor)?;
        let muim = g01[u + hn].div(divisor)?;
        let (pre, pim) = cmul(mure, muim, g01[u], g01[u + hn].neg());
        g11[u] = g11[u].sub(pre);
        g11[u + hn] = g11[u + hn].sub(pim);
        g01[u] = mure;
        g01[u + hn] = muim.neg();
    }
    Some(())
}

pub(crate) fn poly_split_fft<T: Fixed>(values: &[T], logn: u32) -> (Vec<T>, Vec<T>) {
    let n = 1usize << logn;
    let hn = n >> 1;
    let qn = hn >> 1;
    let mut left = vec![T::ZERO; hn];
    let mut right = vec![T::ZERO; hn];
    left[0] = values[0];
    right[0] = values[hn];
    for u in 0..qn {
        let are = values[u << 1];
        let aim = values[(u << 1) + hn];
        let bre = values[(u << 1) + 1];
        let bim = values[(u << 1) + 1 + hn];
        left[u] = are.add(bre).half();
        left[u + qn] = aim.add(bim).half();
        let (sre, sim) = T::root(u + hn);
        let (re, im) = cmul(are.sub(bre), aim.sub(bim), sre, sim.neg());
        right[u] = re.half();
        right[u + qn] = im.half();
    }
    (left, right)
}

pub(crate) fn poly_merge_fft<T: Fixed>(left: &[T], right: &[T], logn: u32) -> Vec<T> {
    let n = 1usize << logn;
    let hn = n >> 1;
    let qn = hn >> 1;
    let mut values = vec![T::ZERO; n];
    values[0] = left[0];
    values[hn] = right[0];
    for u in 0..qn {
        let (sre, sim) = T::root(u + hn);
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

pub(crate) fn invnorm_fft<T: Fixed>(left: &[T], right: &[T], exponent: u32) -> Option<Vec<T>> {
    if left.len() != right.len() || left.len() < 2 {
        return None;
    }
    let hn = left.len() >> 1;
    let numerator = T::ONE.mul2e(exponent);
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

pub(crate) fn mul_autoadj_fft<T: Fixed>(values: &mut [T], real: &[T], logn: u32) {
    let hn = (1usize << logn) >> 1;
    for u in 0..hn {
        values[u] = values[u].mul(real[u]);
        values[u + hn] = values[u + hn].mul(real[u]);
    }
}

pub(crate) fn add_muladj_fft<T: Fixed>(
    out: &mut [T],
    big_f: &[T],
    big_g: &[T],
    f: &[T],
    g: &[T],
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

/// Complex multiplication, using three real multiplications:
///
/// ```text
///     z0 = a_re * b_re
///     z1 = a_im * b_im
///     z2 = (a_re + a_im) * (b_re + b_im)
///     result = (z0 - z1) + i * (z2 - (z0 + z1))
/// ```
///
/// Because the arithmetic is approximate, the imaginary part is not
/// necessarily identical to `a_re * b_im + a_im * b_re`.
pub(crate) fn cmul<T: Fixed>(are: T, aim: T, bre: T, bim: T) -> (T, T) {
    let z0 = are.mul(bre);
    let z1 = aim.mul(bim);
    let z2 = are.add(aim).mul(bre.add(bim));
    (z0.sub(z1), z2.sub(z0.add(z1)))
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::{Fixed, fft, ifft, poly_merge_fft, poly_split_fft};
    use crate::common::{fxr::Fxr, rx::Rx};

    /// The first few roots have exact closed forms, which pins both the table
    /// ordering and its scaling.
    #[test]
    fn root_table_starts_at_one_then_turns_by_a_quarter_and_an_eighth() {
        assert_eq!(<Fxr as Fixed>::root(0), (Fxr::ONE, Fxr::ZERO));
        assert_eq!(<Fxr as Fixed>::root(1), (Fxr::ZERO, Fxr::ONE));
        assert_eq!(<Rx as Fixed>::root(0), (Rx::ONE, Rx::ZERO));
        assert_eq!(<Rx as Fixed>::root(1), (Rx::ZERO, Rx::ONE));

        // cos(pi/4) = sin(pi/4) = 1/sqrt(2).
        let (cosine, sine) = <Fxr as Fixed>::root(2);
        assert_eq!(cosine.to_bits(), 3_037_000_500);
        assert_eq!(sine.to_bits(), 3_037_000_500);
        // The third root is the second one turned by a quarter.
        let (cosine, sine) = <Fxr as Fixed>::root(3);
        assert_eq!(cosine, Fxr::from_bits(3_037_000_500).neg());
        assert_eq!(sine.to_bits(), 3_037_000_500);
    }

    /// Both tables describe the same angles, so rounding the wider one must
    /// reproduce the narrower one exactly.
    #[test]
    fn the_two_root_tables_agree_after_rounding() {
        for index in 0..1024 {
            let (wide_cos, wide_sin) = <Rx as Fixed>::root(index);
            let (narrow_cos, narrow_sin) = <Fxr as Fixed>::root(index);
            for (wide, narrow) in [(wide_cos, narrow_cos), (wide_sin, narrow_sin)] {
                let rounded = ((i64::from(wide.floor()) << 32)
                    + ((wide.ufrac() >> 32) as i64)
                    + ((wide.ufrac() >> 31) & 1) as i64) as u64;
                assert_eq!(rounded, narrow.to_bits(), "root {index}");
            }
        }
    }

    #[test]
    fn q32_32_round_trip_preserves_integer_coefficients() {
        let mut values = (0..512)
            .map(|value| Fxr::from_i32(value - 256))
            .collect::<Vec<_>>();
        let expected = values.clone();
        fft(&mut values, 9);
        ifft(&mut values, 9);
        for (actual, expected) in values.iter().zip(&expected) {
            assert_eq!(actual.round(), expected.round());
        }
    }

    #[test]
    fn q32_64_round_trip_preserves_integer_coefficients() {
        let mut values = (0..512)
            .map(|value| Rx::from_i32(value - 256))
            .collect::<Vec<_>>();
        let expected = values.clone();
        fft(&mut values, 9);
        ifft(&mut values, 9);
        for (actual, expected) in values.iter().zip(&expected) {
            assert_eq!(actual.rint(), expected.rint());
        }
    }

    #[test]
    fn split_then_merge_is_an_identity_in_both_formats() {
        let mut narrow = (0..512)
            .map(|value| Fxr::from_i32(value - 256))
            .collect::<Vec<_>>();
        fft(&mut narrow, 9);
        let (left, right) = poly_split_fft(&narrow, 9);
        for (actual, expected) in poly_merge_fft(&left, &right, 9).iter().zip(&narrow) {
            assert_eq!(actual.round(), expected.round());
        }

        let mut wide = (0..512)
            .map(|value| Rx::from_i32(value - 256))
            .collect::<Vec<_>>();
        fft(&mut wide, 9);
        let (left, right) = poly_split_fft(&wide, 9);
        for (actual, expected) in poly_merge_fft(&left, &right, 9).iter().zip(&wide) {
            assert_eq!(actual.rint(), expected.rint());
        }
    }
}
