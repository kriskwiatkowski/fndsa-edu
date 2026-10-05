// SPDX-License-Identifier: MIT

//! Fixed-point dynamic-tree FN-DSA signing.
//!
//! This is the mode-2 counterpart of `signer.rs`: the tree, FFT, LDL
//! decomposition, and sampler all use Q64.64 [`Fxp`] values. It is separate
//! from the standard floating-point signer so selecting the fixed backend
//! cannot silently execute IEEE-754 arithmetic.

use alloc::vec::Vec;

use super::{
    fixed_fft::{
        fft, ifft, poly_add, poly_ldl_fft, poly_merge_fft, poly_mul_fft, poly_muladj_fft,
        poly_mulconst, poly_mulselfadj_fft, poly_neg, poly_split_fft, poly_sub,
    },
    fxp::Fxp,
    sampler::SamplingRng,
    verify::verify_raw,
};

const INV_Q: Fxp = Fxp::from_raw(0x0000_0000_0000_0000_0005_5538_E425_E9E1);
const INV_2_SQRSIGMA0: Fxp = Fxp::from_raw(0x0000_0000_0000_0000_269F_1783_0777_8416);
const LOG2: Fxp = Fxp::from_raw(0x0000_0000_0000_0000_B172_17F7_D1CF_79AC);
const INV_LOG2: Fxp = Fxp::from_raw(0x0000_0000_0000_0001_7154_7652_B82F_E177);

const INV_SIGMA: [Fxp; 11] = [
    Fxp::ZERO,
    Fxp::from_raw(0x01C4_8EB7_E241_69A5),
    Fxp::from_raw(0x01BE_50A5_48CA_ED8F),
    Fxp::from_raw(0x01B8_52EE_09E7_62BD),
    Fxp::from_raw(0x01AF_C5ED_3CAD_A35C),
    Fxp::from_raw(0x01A7_B3B0_976B_3ED1),
    Fxp::from_raw(0x01A0_1128_2CA9_C97E),
    Fxp::from_raw(0x0198_D49C_E5F2_7362),
    Fxp::from_raw(0x0191_F57C_56ED_9EE1),
    Fxp::from_raw(0x018B_6C2D_E64C_7CA6),
    Fxp::from_raw(0x0185_31EF_6311_AE2A),
];

const SIGMA_MIN: [Fxp; 11] = [
    Fxp::ZERO,
    Fxp::from_raw(0x0000_0000_0000_0001_1DD3_8064_4568_B615),
    Fxp::from_raw(0x0000_0000_0000_0001_21D2_EDCA_D862_674A),
    Fxp::from_raw(0x0000_0000_0000_0001_25C4_6E1A_A7C7_A112),
    Fxp::from_raw(0x0000_0000_0000_0001_2B95_C574_AFB2_49AB),
    Fxp::from_raw(0x0000_0000_0000_0001_314A_BC7F_E22B_5EB6),
    Fxp::from_raw(0x0000_0000_0000_0001_36E4_E347_5D7C_34FB),
    Fxp::from_raw(0x0000_0000_0000_0001_3C65_A66A_1C22_3924),
    Fxp::from_raw(0x0000_0000_0000_0001_41CE_5358_CB39_FB5A),
    Fxp::from_raw(0x0000_0000_0000_0001_4720_1BF1_F7A7_4A9C),
    Fxp::from_raw(0x0000_0000_0000_0001_4C5C_1999_0C76_3C10),
];

/// Produce one candidate using only the mode-2 fixed arithmetic path.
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
        .map(|&coefficient| Fxp::from_i64(i64::from(coefficient)))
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

fn to_fft(values: &[i8]) -> Vec<Fxp> {
    let mut output = values
        .iter()
        .map(|&coefficient| Fxp::from_i64(i64::from(coefficient)))
        .collect::<Vec<_>>();
    let logn = output.len().trailing_zeros();
    fft(&mut output, logn);
    output
}

#[allow(clippy::too_many_arguments)]
fn sample_dyn(
    t0: &mut Vec<Fxp>,
    t1: &mut Vec<Fxp>,
    g00: &mut Vec<Fxp>,
    g01: &mut Vec<Fxp>,
    g11: &mut Vec<Fxp>,
    original_logn: u32,
    logn: u32,
    sampler: &mut FixedSampler<'_>,
) -> Option<()> {
    if logn == 0 {
        let isigma = g00[0].sqrt_tree()?.mul(INV_SIGMA[original_logn as usize]);
        t0[0] = Fxp::from_i64(sampler.sample(t0[0], isigma)?);
        t1[0] = Fxp::from_i64(sampler.sample(t1[0], isigma)?);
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
    sigma_min: Fxp,
}

impl<'a> FixedSampler<'a> {
    fn new(rng: &'a mut SamplingRng, logn: u32) -> Self {
        Self {
            rng,
            sigma_min: SIGMA_MIN[logn as usize],
        }
    }

    fn sample(&mut self, mu: Fxp, isigma: Fxp) -> Option<i64> {
        let integer = mu.floor();
        let fractional = mu.sub(Fxp::from_i64(integer));
        let dss = isigma.sqr().half();
        let ccs = self.sigma_min.mul(isigma);
        loop {
            let z0 = gaussian0_sampler(self.rng);
            let bit = i64::from(next_byte(self.rng) & 1);
            let z = bit + ((bit << 1) - 1) * z0;
            let delta = Fxp::from_i64(z).sub(fractional);
            let exponent = delta
                .sqr()
                .mul(dss)
                .sub(Fxp::from_i64(z0 * z0).mul(INV_2_SQRSIGMA0));
            if ber_exp(self.rng, exponent, ccs)? {
                return Some(integer + z);
            }
        }
    }
}

fn gaussian0_sampler(rng: &mut SamplingRng) -> i64 {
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
    let value = [
        low as u32 & 0x00FF_FFFF,
        (low >> 24) as u32 & 0x00FF_FFFF,
        ((low >> 48) as u32 & 0xFFFF) | (high << 16),
    ];
    DIST.chunks_exact(3)
        .map(|threshold| {
            i64::from(
                value[2] < threshold[0]
                    || (value[2] == threshold[0]
                        && (value[1] < threshold[1]
                            || (value[1] == threshold[1] && value[0] < threshold[2]))),
            )
        })
        .sum()
}

fn ber_exp(rng: &mut SamplingRng, exponent: Fxp, ccs: Fxp) -> Option<bool> {
    let exponent = exponent.max_zero();
    let mut shift = exponent.mul(INV_LOG2).floor().max(0) as u32;
    let remainder = exponent.sub(Fxp::from_i64(i64::from(shift)).mul(LOG2));
    shift = shift.min(63);
    let threshold = (expm_p63(remainder, ccs)? << 1).wrapping_sub(1) >> shift;
    for bit in (0..64).step_by(8).rev() {
        let draw = next_byte(rng);
        let expected = (threshold >> bit) as u8;
        if draw != expected || bit == 0 {
            return Some(draw < expected);
        }
    }
    Some(false)
}

/// FACCT's `exp(-x)` polynomial evaluated in Q64.64 and converted to Q63.
fn expm_p63(x: Fxp, ccs: Fxp) -> Option<u64> {
    const COEFFICIENTS: [i128; 15] = [
        0x0000_0008_E823_0747,
        0x0000_006C_A919_F80D,
        0x0000_049F_B97E_2814,
        0x0000_2E3B_273B_C08C,
        0x0001_A019_EB1E_DF08,
        0x000D_00D0_39EF_2DC8,
        0x005B_05B0_60B6_1FD4,
        0x0222_2222_1C0C_DFA0,
        0x0AAA_AAAA_A0E1_E000,
        0x2AAA_AAAA_AB03_FE00,
        0x8000_0000_0005_6800,
        0xFFFF_FFFF_FFFE_9421,
        0,
        0,
        0,
    ];
    // The source constants are written from the smallest coefficient through
    // one. Keeping the Horner loop explicit makes the signed subtraction
    // convention match `fpr_expm_p63()`.
    let mut y = Fxp::from_raw(COEFFICIENTS[0]);
    for coefficient in COEFFICIENTS.iter().copied().skip(1).take(11) {
        y = Fxp::from_raw(coefficient).sub(y.mul(x));
    }
    y = Fxp::ONE.sub(y.mul(x));
    let value = y.mul(ccs);
    (!value.is_negative()).then_some((value.raw() as u128 >> 1) as u64)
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
    use super::sign_raw;
    use crate::common::sampler::SamplingRng;

    #[test]
    fn malformed_dimensions_are_rejected() {
        let mut rng = SamplingRng::from_parts(&[b"fixed signer dimensions"]);
        assert!(sign_raw(&[], &[], &[], &[], &[], &[], 9, &mut rng).is_none());
    }
}
