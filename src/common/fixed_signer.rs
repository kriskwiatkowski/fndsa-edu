// SPDX-License-Identifier: MIT

//! Fixed-point dynamic-tree signing.
//!
//! This is the Q32.64 counterpart of `signer.rs`: the Gram matrix, the LDL
//! decomposition, the FFT and the sampler all run on [`Rx`] values. Keeping it
//! separate from the floating-point signer means selecting the fixed backend
//! cannot silently fall back to IEEE-754 arithmetic.

use alloc::vec::Vec;

use super::{
    fixed_fft::{
        fft, ifft, poly_add, poly_ldl_fft, poly_merge_fft, poly_mul_fft, poly_muladj_fft,
        poly_mulconst, poly_mulselfadj_fft, poly_neg, poly_split_fft, poly_sub,
    },
    rx::Rx,
    sampler::SamplingRng,
    verify::verify_raw,
};

/// `1/q`
const INV_Q: Rx = Rx::from_limbs([3_827_689_952, 349_496, 0]);
/// `1 / (2 * 1.8205^2)`
const INV_2_SQRSIGMA0: Rx = Rx::from_limbs([125_273_110, 647_960_451, 0]);
/// `log(2)`
const LOG2: Rx = Rx::from_limbs([3_520_035_244, 2_977_044_471, 0]);
/// `1 / log(2)`
const INV_LOG2: Rx = Rx::from_limbs([3_090_145_655, 1_901_360_722, 1]);

/// For `logn` in `[1, 10]` and `n = 2^logn`:
///
/// ```text
///     q          = 12289
///     gs_norm    = (117/100) * sqrt(q)
///     bitsec     = max(2, n / 4)
///     eps        = 1 / sqrt(bitsec * 2^64)
///     smoothz2n  = sqrt(log(4 * n * (1 + 1/eps)) / pi) / sqrt(2 * pi)
///     sigma      = smoothz2n * gs_norm
///     sigma_min  = sigma / gs_norm = smoothz2n
/// ```
///
/// [`INV_SIGMA`] holds `1/sigma` and [`SIGMA_MIN`] holds `sigma_min`, both
/// indexed by `logn`; entry 0 is unused.
const INV_SIGMA: [Rx; 11] = [
    Rx::ZERO,
    Rx::from_limbs([3_795_937_681, 29_658_807, 0]), // 0.0069054793295940881448815
    Rx::from_limbs([1_221_258_620, 29_249_701, 0]), // 0.0068102267767177965870212
    Rx::from_limbs([166_159_018, 28_857_070, 0]),   // 0.0067188101910722700669046
    Rx::from_limbs([1_018_012_490, 28_296_685, 0]), // 0.0065883354370073655839959
    Rx::from_limbs([2_540_388_031, 27_767_728, 0]), // 0.0064651781207602891112483
    Rx::from_limbs([749_324_652, 27_267_368, 0]),   // 0.0063486788828078985751774
    Rx::from_limbs([3_857_871_696, 26_793_116, 0]), // 0.0062382586529084365148390
    Rx::from_limbs([1_458_413_264, 26_342_780, 0]), // 0.0061334065020930252434828
    Rx::from_limbs([3_863_772_309, 25_914_413, 0]), // 0.0060336696681577231819900
    Rx::from_limbs([1_662_103_065, 25_506_287, 0]), // 0.0059386453095331151138571
];

const SIGMA_MIN: [Rx; 11] = [
    Rx::ZERO,
    Rx::from_limbs([1_164_490_260, 500_400_228, 1]), // 1.1165085072329102588735
    Rx::from_limbs([3_630_327_625, 567_471_562, 1]), // 1.1321247692325272405527
    Rx::from_limbs([2_814_877_969, 633_630_234, 1]), // 1.1475285353733668684329
    Rx::from_limbs([2_947_697_067, 731_235_700, 1]), // 1.1702540788534828939955
    Rx::from_limbs([3_794_493_109, 826_981_503, 1]), // 1.1925466358390344010919
    Rx::from_limbs([1_568_421_115, 920_970_055, 1]), // 1.2144300507766139921094
    Rx::from_limbs([472_004_899, 1_013_294_698, 1]), // 1.2359260567719808789999
    Rx::from_limbs([3_409_574_745, 1_104_040_792, 1]), // 1.2570545284063214162514
    Rx::from_limbs([4_154_935_963, 1_193_286_641, 1]), // 1.2778336969128335860106
    Rx::from_limbs([209_075_216, 1_281_104_281, 1]), // 1.2982803343442918539777
];

/// Produce one candidate signature using only fixed-point arithmetic.
pub(crate) fn sign_raw(
    f: &[i8],
    g: &[i8],
    big_f: &[i8],
    big_g: &[i8],
    challenge: &[u16],
    public: &[u16],
    logn: u32,
    rng: &mut SamplingRng,
) -> Option<Vec<i16>> {
    let n = 1usize << logn;
    if f.len() != n
        || g.len() != n
        || big_f.len() != n
        || big_g.len() != n
        || challenge.len() != n
        || public.len() != n
    {
        return None;
    }

    let b00 = to_fft(g);
    let mut b01 = to_fft(f);
    let b10 = to_fft(big_g);
    let mut b11 = to_fft(big_f);
    poly_neg(&mut b01);
    poly_neg(&mut b11);

    let mut g00 = b00.clone();
    poly_mulselfadj_fft(&mut g00, logn);
    let mut work = b01.clone();
    poly_mulselfadj_fft(&mut work, logn);
    poly_add(&mut g00, &work);

    let mut g01 = b00.clone();
    poly_muladj_fft(&mut g01, &b10, logn);
    work.clone_from(&b01);
    poly_muladj_fft(&mut work, &b11, logn);
    poly_add(&mut g01, &work);

    let mut g11 = b10.clone();
    poly_mulselfadj_fft(&mut g11, logn);
    work.clone_from(&b11);
    poly_mulselfadj_fft(&mut work, logn);
    poly_add(&mut g11, &work);

    let mut t0 = challenge
        .iter()
        .map(|&coefficient| Rx::from_i32(i32::from(coefficient)))
        .collect::<Vec<_>>();
    fft(&mut t0, logn);
    let mut t1 = t0.clone();
    poly_mul_fft(&mut t1, &b01, logn);
    poly_mulconst(&mut t1, INV_Q.neg());
    poly_mul_fft(&mut t0, &b11, logn);
    poly_mulconst(&mut t0, INV_Q);

    let mut sampler = FixedSampler::new(rng, logn);
    sample_dyn(
        &mut t0,
        &mut t1,
        &mut g00,
        &mut g01,
        &mut g11,
        logn,
        logn,
        &mut sampler,
    )?;

    let mut tx = t0.clone();
    let mut ty = t1.clone();
    poly_mul_fft(&mut tx, &b00, logn);
    poly_mul_fft(&mut ty, &b10, logn);
    poly_add(&mut tx, &ty);
    ty.clone_from(&t0);
    poly_mul_fft(&mut ty, &b01, logn);
    let mut second = t1;
    poly_mul_fft(&mut second, &b11, logn);
    poly_add(&mut second, &ty);
    ifft(&mut tx, logn);
    ifft(&mut second, logn);

    let mut s2 = Vec::with_capacity(n);
    for value in second {
        let coefficient = value.rint().checked_neg()?;
        s2.push(i16::try_from(coefficient).ok()?);
    }
    verify_raw(challenge, &s2, public, logn).then_some(s2)
}

fn to_fft(values: &[i8]) -> Vec<Rx> {
    let mut output = values
        .iter()
        .map(|&coefficient| Rx::from_i32(i32::from(coefficient)))
        .collect::<Vec<_>>();
    let logn = output.len().trailing_zeros();
    fft(&mut output, logn);
    output
}

#[allow(clippy::too_many_arguments)]
fn sample_dyn(
    t0: &mut Vec<Rx>,
    t1: &mut Vec<Rx>,
    g00: &mut Vec<Rx>,
    g01: &mut Vec<Rx>,
    g11: &mut Vec<Rx>,
    original_logn: u32,
    logn: u32,
    sampler: &mut FixedSampler<'_>,
) -> Option<()> {
    if logn == 0 {
        let isigma = g00[0].sqrt()?.mul(INV_SIGMA[original_logn as usize]);
        t0[0] = Rx::from_i32(sampler.sample(t0[0], isigma));
        t1[0] = Rx::from_i32(sampler.sample(t1[0], isigma));
        return Some(());
    }

    poly_ldl_fft(g00, g01, g11, logn)?;
    let l10 = g01.clone();
    let (left_g00, left_g01) = poly_split_fft(g00, logn);
    let (right_g00, right_g01) = poly_split_fft(g11, logn);
    let left_g11 = left_g00.clone();
    let right_g11 = right_g00.clone();

    let (mut z1_left, mut z1_right) = poly_split_fft(t1, logn);
    let mut right_g00 = right_g00;
    let mut right_g01 = right_g01;
    let mut right_g11 = right_g11;
    sample_dyn(
        &mut z1_left,
        &mut z1_right,
        &mut right_g00,
        &mut right_g01,
        &mut right_g11,
        original_logn,
        logn - 1,
        sampler,
    )?;
    let z1 = poly_merge_fft(&z1_left, &z1_right, logn);

    let mut correction = t1.clone();
    poly_sub(&mut correction, &z1);
    poly_mul_fft(&mut correction, &l10, logn);
    poly_add(t0, &correction);
    *t1 = z1;

    let (mut z0_left, mut z0_right) = poly_split_fft(t0, logn);
    let mut left_g00 = left_g00;
    let mut left_g01 = left_g01;
    let mut left_g11 = left_g11;
    sample_dyn(
        &mut z0_left,
        &mut z0_right,
        &mut left_g00,
        &mut left_g01,
        &mut left_g11,
        original_logn,
        logn - 1,
        sampler,
    )?;
    *t0 = poly_merge_fft(&z0_left, &z0_right, logn);
    Some(())
}

struct FixedSampler<'a> {
    rng: &'a mut SamplingRng,
    sigma_min: Rx,
}

impl<'a> FixedSampler<'a> {
    fn new(rng: &'a mut SamplingRng, logn: u32) -> Self {
        Self {
            rng,
            sigma_min: SIGMA_MIN[logn as usize],
        }
    }

    /// Sample an integer from a Gaussian of centre `mu` and inverse standard
    /// deviation `isigma`.
    ///
    /// The centre is split as `mu = s + r` with `s` an integer and
    /// `0 <= r < 1`; only `r` reaches the rejection loop. Candidates come from
    /// a bimodal distribution with modes at 0 and 1, which dominates the
    /// target Gaussian everywhere, so plain rejection sampling is valid.
    fn sample(&mut self, mu: Rx, isigma: Rx) -> i32 {
        let integer = mu.floor();
        let fractional = mu.sub(Rx::from_i32(integer));
        // dss = 1 / (2 * sigma^2)
        let dss = isigma.sqr().half();
        // ccs = sigma_min / sigma
        let ccs = self.sigma_min.mul(isigma).ufrac();
        loop {
            let (z0, bit) = gaussian0(self.rng);
            let z = bit + ((bit << 1) - 1) * z0;
            // x = ((z - r)^2) / (2 * sigma^2) - ((z - b)^2) / (2 * sigma0^2)
            let exponent = Rx::from_i32(z)
                .sub(fractional)
                .sqr()
                .mul(dss)
                .sub(Rx::from_i32(z0 * z0).mul(INV_2_SQRSIGMA0));
            if ber_exp(self.rng, exponent, ccs) {
                return integer.wrapping_add(z);
            }
        }
    }
}

/// Draw a non-negative value from the half-Gaussian of standard deviation
/// `sigma0 = 1.8205`, together with one extra random bit.
fn gaussian0(rng: &mut SamplingRng) -> (i32, i32) {
    const DIST: [u32; 57] = [
        10_745_844, 3_068_844, 3_741_698, 5_559_083, 1_580_863, 8_248_194, 2_260_429, 13_669_192,
        2_736_639, 708_981, 4_421_575, 10_046_180, 169_348, 7_122_675, 4_136_815, 30_538,
        13_063_405, 7_650_655, 4_132, 14_505_003, 7_826_148, 417, 16_768_101, 11_363_290, 31,
        8_444_042, 8_086_568, 1, 12_844_466, 265_321, 0, 1_232_676, 13_644_283, 0, 38_047,
        9_111_839, 0, 870, 6_136_264, 0, 14, 12_574_923, 0, 0, 3_104_126, 0, 0, 28_824, 0, 0, 198,
        0, 0, 1, 0, 0, 0,
    ];
    let low = next_u64(rng);
    let high = u32::from(next_byte(rng));
    let bit = (low & 1) as i32;
    let value = [
        low as u32 & 0x00FF_FFFF,
        (low >> 24) as u32 & 0x00FF_FFFF,
        ((low >> 48) as u32 & 0xFFFF) | (high << 16),
    ];
    let z0 = DIST
        .chunks_exact(3)
        .map(|threshold| {
            i32::from(
                value[2] < threshold[0]
                    || (value[2] == threshold[0]
                        && (value[1] < threshold[1]
                            || (value[1] == threshold[1] && value[0] < threshold[2]))),
            )
        })
        .sum();
    (z0, bit)
}

/// Sample a bit that is true with probability `ccs * exp(-exponent)`, for
/// `exponent >= 0` and `ccs` in `[0, 1)` scaled by `2^64`.
fn ber_exp(rng: &mut SamplingRng, exponent: Rx, ccs: u64) -> bool {
    // Reduce modulo log(2): exponent = shift * log(2) + remainder, with
    // 0 <= remainder < log(2).
    let exponent = exponent.max_zero();
    let shift = exponent.mul(INV_LOG2).floor();
    let remainder = exponent.sub(Rx::from_i32(shift).mul(LOG2));

    // Saturate the shift at 63. Reaching 64 requires the half-Gaussian to
    // produce z >= 13, with probability about 2^-32, and the result would then
    // be true with probability below 2^-64, so the bias introduced is under
    // 2^-96 and needs about 2^192 samples to be observable.
    let shift = (shift as u32 | ((63u32.wrapping_sub(shift as u32)) >> 26)) & 63;

    // expm_p63() is scaled by 63 bits; scale up by one more, then shift down
    // by `shift`. Subtracting one keeps the value inside 64 bits when
    // remainder is zero, a bias far below expm_p63()'s own 51-bit precision.
    let threshold = ((expm_p63(remainder.ufrac(), ccs) << 1).wrapping_sub(1)) >> shift;

    // Compare against a uniform 64-bit value, consuming bytes only as long as
    // they tie. The generator is cryptographically strong, so the early exit
    // reveals nothing.
    for bit in (0..64).step_by(8).rev() {
        let draw = next_byte(rng);
        let expected = (threshold >> bit) as u8;
        if draw != expected {
            return draw < expected;
        }
    }
    false
}

/// `round(ccs * exp(-x) * 2^63)`, for `0 <= x < log(2)` and `0 <= ccs < 1`,
/// both given scaled by `2^64`. The result is in `[0, 2^63]`.
///
/// The polynomial approximation of `exp(-x)` is the one from FACCT
/// (<https://eprint.iacr.org/2018/1234>). Coefficients run from the smallest
/// term up to the constant one, and each Horner step keeps only the high half
/// of the product, which is why the scaling factor is applied at the very end.
fn expm_p63(x: u64, ccs: u64) -> u64 {
    const COEFFICIENTS: [u64; 13] = [
        0x0000_0004_7411_83A3,
        0x0000_0036_548C_FC06,
        0x0000_024F_DCBF_140A,
        0x0000_171D_939D_E045,
        0x0000_D00C_F58F_6F84,
        0x0006_8068_1CF7_96E3,
        0x002D_82D8_305B_0FEA,
        0x0111_1111_0E06_6FD0,
        0x0555_5555_5507_0F00,
        0x1555_5555_5581_FF00,
        0x4000_0000_0002_B400,
        0x7FFF_FFFF_FFFF_4800,
        0x8000_0000_0000_0000,
    ];

    let mut y = COEFFICIENTS[0];
    for coefficient in COEFFICIENTS.iter().skip(1) {
        y = coefficient.wrapping_sub(high_product(x, y));
    }
    // sigma_min is not tight, so ccs < 1 and the result is not truncated to 0.
    high_product(ccs, y)
}

/// The high 64 bits of `a * b`, truncated.
fn high_product(a: u64, b: u64) -> u64 {
    let (a0, a1) = (a & 0xFFFF_FFFF, a >> 32);
    let (b0, b1) = (b & 0xFFFF_FFFF, b >> 32);
    let low = a0 * b0;
    let mid_a = a0 * b1 + (low >> 32);
    let mid_b = a1 * b0;
    (mid_a >> 32)
        + (mid_b >> 32)
        + (((mid_a & 0xFFFF_FFFF) + (mid_b & 0xFFFF_FFFF)) >> 32)
        + a1 * b1
}

fn next_byte(rng: &mut SamplingRng) -> u8 {
    let mut byte = [0u8; 1];
    rng.fill(&mut byte);
    byte[0]
}

fn next_u64(rng: &mut SamplingRng) -> u64 {
    let mut bytes = [0u8; 8];
    rng.fill(&mut bytes);
    u64::from_le_bytes(bytes)
}

#[cfg(test)]
mod tests {
    use super::{expm_p63, high_product, sign_raw};
    use crate::common::rx::mul_ufrac_ufrac;
    use crate::common::sampler::SamplingRng;

    #[test]
    fn malformed_dimensions_are_rejected() {
        let mut rng = SamplingRng::from_parts(&[b"fixed signer dimensions"]);
        assert!(sign_raw(&[], &[], &[], &[], &[], &[], 9, &mut rng).is_none());
    }

    #[test]
    fn high_product_matches_the_rounding_free_reference() {
        for (a, b) in [
            (1u64 << 63, 1u64 << 63),
            (u64::MAX, u64::MAX),
            (0, u64::MAX),
            (12_345_678_901_234_567, 9_876_543_210_987_654),
        ] {
            let expected = ((u128::from(a) * u128::from(b)) >> 64) as u64;
            assert_eq!(high_product(a, b), expected, "{a} * {b}");
        }
        // The rounding variant differs from truncation by at most one.
        let rounded = mul_ufrac_ufrac(u64::MAX, u64::MAX);
        assert!(rounded.wrapping_sub(high_product(u64::MAX, u64::MAX)) <= 1);
    }

    #[test]
    fn exp_approximation_tracks_the_real_exponential() {
        // ccs = 1 - 2^-64, the largest representable value below one.
        let ccs = u64::MAX;
        for steps in 0..8u32 {
            // x = steps * log(2) / 8, inside the required [0, log(2)) range.
            let x = ((steps as f64) * core::f64::consts::LN_2 / 8.0 * 18_446_744_073_709_551_616.0)
                as u64;
            let got = expm_p63(x, ccs) as f64 / 9_223_372_036_854_775_808.0;
            let expected = (-(x as f64) / 18_446_744_073_709_551_616.0).exp();
            assert!(
                (got - expected).abs() < 1e-14,
                "exp(-{x}): {got} vs {expected}"
            );
        }
    }
}
