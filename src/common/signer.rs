// SPDX-License-Identifier: MIT

//! Dynamic-tree FN-DSA signing.
//!
//! This is the scalar, allocation-backed equivalent of `do_sign_dyn()` and
//! `ffSampling_fft_dyntree()` in `falconFixed/sign_ref.c`.  It intentionally
//! recomputes the dynamic LDL tree for each signing attempt so serialized
//! first-party private keys need no expanded-key representation.

use alloc::vec::Vec;

use super::{
    fft::{
        fft, ifft, poly_add, poly_ldl_fft, poly_merge_fft, poly_mul_fft, poly_muladj_fft,
        poly_mulconst, poly_mulselfadj_fft, poly_neg, poly_split_fft, poly_sub,
    },
    fpr::Fpr,
    sampler::{Sampler, SamplingRng},
    verify::verify_raw,
};

const INV_Q: Fpr = Fpr(1.0 / 12_289.0);
const INV_SIGMA: [Fpr; 11] = [
    Fpr(0.0),
    Fpr(0.006_905_479_329_594_089),
    Fpr(0.006_810_226_776_717_797),
    Fpr(0.006_718_810_191_072_271),
    Fpr(0.006_588_335_437_007_367),
    Fpr(0.006_465_178_120_760_291),
    Fpr(0.006_348_678_882_807_9),
    Fpr(0.006_238_258_652_908_437),
    Fpr(0.006_133_406_502_093_027),
    Fpr(0.006_033_669_668_157_724),
    Fpr(0.005_938_645_309_533_116),
];

/// Produce one sampled candidate. The caller obtains a fresh nonce and
/// challenge for each retry, then serializes the returned `s2` as a CT
/// signature.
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

    // B = [[g, -f], [G, -F]], exactly as in do_sign_dyn().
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

    // The target's coordinates in the basis are (hm * -F/q, hm * f/q).
    let mut t0 = challenge
        .iter()
        .map(|&coefficient| Fpr::from_i64(i64::from(coefficient)))
        .collect::<Vec<_>>();
    fft(&mut t0, logn);
    let mut t1 = t0.clone();
    poly_mul_fft(&mut t1, &b01, logn);
    poly_mulconst(&mut t1, INV_Q.neg());
    poly_mul_fft(&mut t0, &b11, logn);
    poly_mulconst(&mut t0, INV_Q);

    let mut sampler = Sampler::new(rng, logn);
    sample_dyn(
        &mut t0,
        &mut t1,
        &mut g00,
        &mut g01,
        &mut g11,
        logn,
        logn,
        &mut sampler,
    );

    // Map the sampled short vector back through B and into the time domain.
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

    // Floating point is confined to sampling. Validate the candidate with the
    // integer verifier before it can be serialized.
    verify_raw(challenge, &s2, public, logn).then_some(s2)
}

fn to_fft(values: &[i8]) -> Vec<Fpr> {
    let mut output = values
        .iter()
        .map(|&coefficient| Fpr::from_i64(i64::from(coefficient)))
        .collect::<Vec<_>>();
    let logn = output.len().trailing_zeros();
    fft(&mut output, logn);
    output
}

#[allow(clippy::too_many_arguments)]
fn sample_dyn(
    t0: &mut Vec<Fpr>,
    t1: &mut Vec<Fpr>,
    g00: &mut Vec<Fpr>,
    g01: &mut Vec<Fpr>,
    g11: &mut Vec<Fpr>,
    original_logn: u32,
    logn: u32,
    sampler: &mut Sampler<'_>,
) {
    if logn == 0 {
        let isigma = g00[0].sqrt().mul(INV_SIGMA[original_logn as usize]);
        t0[0] = Fpr::from_i64(sampler.sample(t0[0], isigma));
        t1[0] = Fpr::from_i64(sampler.sample(t1[0], isigma));
        return;
    }

    poly_ldl_fft(g00, g01, g11, logn);
    let l10 = g01.clone();
    let (left_g00, left_g01) = poly_split_fft(g00, logn);
    let (right_g00, right_g01) = poly_split_fft(g11, logn);
    // The child matrices are auto-adjoint and quasi-cyclic, so each child's
    // two diagonal entries are its first split component (sign_ref.c stores
    // this by reusing the first halves of g00/g11).
    let left_g11 = left_g00.clone();
    let right_g11 = right_g00.clone();

    // Sample the right child first.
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
    );
    let z1 = poly_merge_fft(&z1_left, &z1_right, logn);

    // tb0 = t0 + (t1 - z1) * l10.
    let mut correction = t1.clone();
    poly_sub(&mut correction, &z1);
    poly_mul_fft(&mut correction, &l10, logn);
    poly_add(t0, &correction);
    *t1 = z1;

    // Sample the left child with the updated target.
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
    );
    *t0 = poly_merge_fft(&z0_left, &z0_right, logn);
}

#[cfg(test)]
mod tests {
    use super::sign_raw;
    use crate::common::sampler::SamplingRng;

    #[test]
    fn malformed_dimensions_are_rejected() {
        let mut rng = SamplingRng::from_parts(&[b"signer dimensions"]);
        assert!(sign_raw(&[], &[], &[], &[], &[], &[], 9, &mut rng).is_none());
    }
}
