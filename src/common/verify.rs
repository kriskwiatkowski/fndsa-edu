// SPDX-License-Identifier: MIT

//! Integer FN-DSA verification and public-key derivation primitives.
//!
//! Verification needs no approximate arithmetic: the public key is checked
//! through the negacyclic NTT modulo `q` and an exact norm bound.

use alloc::{vec, vec::Vec};

use super::{codec::B_INF, ntt};

pub(crate) const Q: u32 = ntt::Q;

const L2_BOUND: [u64; 11] = [
    0, 101_498, 208_714, 428_865, 892_039, 1_852_696, 3_842_630, 7_959_734, 16_468_416, 34_034_726,
    70_265_242,
];

/// Compute the verifying key `h = g/f mod (X^n + 1, q)`, in NTT
/// representation, rejecting non-invertible `f`.
///
/// FN-DSA stores the verifying key transformed: the quotient is encoded
/// directly from its NTT representation, with no inverse transform applied
/// first.
pub(crate) fn compute_public(f: &[i8], g: &[i8], logn: u32) -> Option<Vec<u16>> {
    let n = coefficient_count(logn)?;
    if f.len() != n || g.len() != n {
        return None;
    }

    let mut f_eval = f
        .iter()
        .map(|&value| reduce_signed(value as i64))
        .collect::<Vec<_>>();
    let mut g_eval = g
        .iter()
        .map(|&value| reduce_signed(value as i64))
        .collect::<Vec<_>>();
    ntt::forward(&mut f_eval, logn);
    ntt::forward(&mut g_eval, logn);
    for (numerator, &denominator) in g_eval.iter_mut().zip(&f_eval) {
        if denominator == 0 {
            return None;
        }
        *numerator = ntt::divide(*numerator, denominator);
    }
    Some(g_eval)
}

/// Recover `G` from a serialized private key's `(f, g, F)` components.
///
/// A canonical Falcon private key stores only `F`; `G` is reconstructed as
/// `g*F/f (mod q)`. Standard keys require every recovered coefficient to fit
/// in a signed byte.
pub(crate) fn complete_private(f: &[i8], g: &[i8], big_f: &[i8], logn: u32) -> Option<Vec<i8>> {
    let n = coefficient_count(logn)?;
    if f.len() != n || g.len() != n || big_f.len() != n {
        return None;
    }

    let mut numerator_eval = g
        .iter()
        .map(|&value| reduce_signed(value as i64))
        .collect::<Vec<_>>();
    let mut big_f_eval = big_f
        .iter()
        .map(|&value| reduce_signed(value as i64))
        .collect::<Vec<_>>();
    ntt::forward(&mut numerator_eval, logn);
    ntt::forward(&mut big_f_eval, logn);
    ntt::to_montgomery(&mut numerator_eval);
    ntt::pointwise_montgomery(&mut numerator_eval, &big_f_eval);

    let mut denominator_eval = f
        .iter()
        .map(|&value| reduce_signed(value as i64))
        .collect::<Vec<_>>();
    ntt::forward(&mut denominator_eval, logn);
    for (numerator, &denominator) in numerator_eval.iter_mut().zip(&denominator_eval) {
        if denominator == 0 {
            return None;
        }
        *numerator = ntt::divide(*numerator, denominator);
    }
    ntt::inverse(&mut numerator_eval, logn);
    numerator_eval
        .into_iter()
        .map(|value| i8::try_from(center_mod_q(value as i64)).ok())
        .collect()
}

/// Check the exact NTRU relation `f*G - g*F = q`.
///
/// Checking only modulo `q` accepts malformed encodings which are unsuitable
/// for the signing algorithm.  The encoded bounds make an exact `i64`
/// convolution sufficient for the supported parameter sets.
pub(crate) fn validate_private_key(
    f: &[i8],
    g: &[i8],
    big_f: &[i8],
    big_g: &[i8],
    logn: u32,
) -> bool {
    let Some(n) = coefficient_count(logn) else {
        return false;
    };
    if f.len() != n || g.len() != n || big_f.len() != n || big_g.len() != n {
        return false;
    }

    negacyclic_product_i8(f, big_g)
        .into_iter()
        .zip(negacyclic_product_i8(g, big_f))
        .enumerate()
        .all(|(index, (left, right))| left - right == if index == 0 { Q as i64 } else { 0 })
}

/// Verify `s1 = c0 - s2*h (mod q)` and the FN-DSA norm bounds.
///
/// `h` is the verifying key as stored, i.e. already in NTT representation.
pub(crate) fn verify_raw(c0: &[u16], s2: &[i16], h: &[u16], logn: u32) -> bool {
    let Some(n) = coefficient_count(logn) else {
        return false;
    };
    if c0.len() != n || s2.len() != n || h.len() != n || h.iter().any(|&value| value as u32 >= Q) {
        return false;
    }

    // s2*h, computed in the NTT domain as in inner_verify().
    let mut product = s2
        .iter()
        .map(|&value| reduce_signed(value as i64))
        .collect::<Vec<_>>();
    ntt::forward(&mut product, logn);
    ntt::to_montgomery(&mut product);
    ntt::pointwise_montgomery(&mut product, h);
    ntt::inverse(&mut product, logn);

    let mut s1 = Vec::with_capacity(n);
    for (&challenge, product) in c0.iter().zip(&product) {
        s1.push(center_mod_q(challenge as i64 - *product as i64));
    }
    is_short(&s1, s2, logn)
}

pub(crate) fn is_short(s1: &[i16], s2: &[i16], logn: u32) -> bool {
    let Some(n) = coefficient_count(logn) else {
        return false;
    };
    if s1.len() != n || s2.len() != n {
        return false;
    }

    // FN-DSA bounds each coefficient as well as the squared norm: `B_INF`
    // is enforced when decoding `s2` and when recomputing `s1`
    // (for s1), so a candidate violating it must be rejected here too.
    if s1
        .iter()
        .chain(s2)
        .any(|&value| value.unsigned_abs() as u32 > B_INF)
    {
        return false;
    }

    let norm = s1
        .iter()
        .chain(s2)
        .map(|&value| {
            let value = value as i64;
            (value * value) as u64
        })
        .sum::<u64>();
    norm <= L2_BOUND[logn as usize]
}

#[cfg(test)]
fn negacyclic_product(s2: &[i16], h: &[u16]) -> Vec<i64> {
    let n = s2.len();
    let mut product = vec![0i64; n];
    for (left_index, &left) in s2.iter().enumerate() {
        for (right_index, &right) in h.iter().enumerate() {
            let index = left_index + right_index;
            let term = left as i64 * right as i64;
            if index < n {
                product[index] += term;
            } else {
                product[index - n] -= term;
            }
        }
    }
    product
}

fn negacyclic_product_i8(left: &[i8], right: &[i8]) -> Vec<i64> {
    let n = left.len();
    let mut product = vec![0i64; n];
    for (left_index, &left) in left.iter().enumerate() {
        for (right_index, &right) in right.iter().enumerate() {
            let index = left_index + right_index;
            let term = left as i64 * right as i64;
            if index < n {
                product[index] += term;
            } else {
                product[index - n] -= term;
            }
        }
    }
    product
}

fn coefficient_count(logn: u32) -> Option<usize> {
    (1..=10).contains(&logn).then_some(1usize << logn)
}

fn reduce_signed(value: i64) -> u16 {
    value.rem_euclid(Q as i64) as u16
}

fn center_mod_q(value: i64) -> i16 {
    let value = reduce_signed(value) as i32;
    if value > (Q / 2) as i32 {
        (value - Q as i32) as i16
    } else {
        value as i16
    }
}

#[cfg(test)]
mod tests {
    use alloc::{vec, vec::Vec};

    use super::{compute_public, negacyclic_product, reduce_signed, verify_raw};

    #[test]
    fn computes_public_key_for_unit_private_polynomial() {
        let mut f = vec![0i8; 512];
        let mut g = vec![0i8; 512];
        f[0] = 1;
        g[0] = -3;
        g[4] = 7;

        let mut h = compute_public(&f, &g, 9).unwrap();
        // compute_public() returns the NTT representation stored in the key.
        super::ntt::inverse(&mut h, 9);
        assert_eq!(h[0], 12_286);
        assert_eq!(h[4], 7);
        assert!(
            h.iter()
                .enumerate()
                .all(|(index, &value)| (index == 0 || index == 4) || value == 0)
        );
    }

    #[test]
    fn public_key_satisfies_the_negacyclic_product_relation() {
        let f = [1i8, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let g = [3i8, -2, 4, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut h = compute_public(&f, &g, 4).unwrap();
        super::ntt::inverse(&mut h, 4);

        let product = negacyclic_product(&f.map(i16::from), &h);
        assert_eq!(
            product.into_iter().map(reduce_signed).collect::<Vec<_>>(),
            g.map(|value| reduce_signed(value as i64))
        );
    }

    #[test]
    fn public_key_matches_direct_transform_reference_at_falcon_sizes() {
        for logn in [9, 10] {
            let n = 1usize << logn;
            let mut f = vec![0i8; n];
            let g = (0..n)
                .map(|index| ((index as i32 * 73 + 19).rem_euclid(255) - 127) as i8)
                .collect::<Vec<_>>();
            f[0] = 1;
            f[1] = 1;

            let mut h = compute_public(&f, &g, logn).unwrap();
            super::ntt::inverse(&mut h, logn);
            assert_eq!(Some(h), direct_compute_public(&f, &g, logn), "logn={logn}");
        }
    }

    #[test]
    fn verifies_a_nonzero_raw_relation() {
        let mut challenge = vec![0u16; 512];
        let mut signature = vec![0i16; 512];
        // h = 1, i.e. all-ones in NTT representation, so s2*h = s2.
        let public = vec![1u16; 512];
        challenge[0] = 1;
        signature[0] = 1;

        assert!(verify_raw(&challenge, &signature, &public, 9));
        // s1 = 5999 then exceeds the L-infinity bound.
        challenge[0] = 6_000;
        assert!(!verify_raw(&challenge, &signature, &public, 9));
    }

    fn direct_compute_public(f: &[i8], g: &[i8], logn: u32) -> Option<Vec<u16>> {
        let f = f
            .iter()
            .map(|&value| reduce_signed(value as i64))
            .collect::<Vec<_>>();
        let g = g
            .iter()
            .map(|&value| reduce_signed(value as i64))
            .collect::<Vec<_>>();
        let f_eval = direct_forward_negacyclic(&f, logn);
        let g_eval = direct_forward_negacyclic(&g, logn);
        let mut h_eval = Vec::with_capacity(f.len());
        for (numerator, denominator) in g_eval.into_iter().zip(f_eval) {
            if denominator == 0 {
                return None;
            }
            h_eval.push(mul_mod(numerator, inverse_mod(denominator)));
        }
        Some(direct_inverse_negacyclic(&h_eval, logn))
    }

    fn direct_forward_negacyclic(values: &[u16], logn: u32) -> Vec<u16> {
        let psi = pow_mod(7, 1 << (10 - logn));
        (0..values.len())
            .map(|point| {
                let root = pow_mod(psi, (2 * point + 1) as u32);
                let mut power = 1;
                let mut sum = 0;
                for &value in values {
                    sum = add_mod(sum, mul_mod(value, power));
                    power = mul_mod(power, root);
                }
                sum
            })
            .collect()
    }

    fn direct_inverse_negacyclic(values: &[u16], logn: u32) -> Vec<u16> {
        let scale = inverse_mod(values.len() as u16);
        let psi = pow_mod(7, 1 << (10 - logn));
        (0..values.len())
            .map(|coefficient| {
                let mut sum = 0;
                for (point, &value) in values.iter().enumerate() {
                    let root_inverse = inverse_mod(pow_mod(psi, (2 * point + 1) as u32));
                    sum = add_mod(
                        sum,
                        mul_mod(value, pow_mod(root_inverse, coefficient as u32)),
                    );
                }
                mul_mod(sum, scale)
            })
            .collect()
    }

    fn add_mod(left: u16, right: u16) -> u16 {
        ((left as u32 + right as u32) % super::Q) as u16
    }

    fn mul_mod(left: u16, right: u16) -> u16 {
        ((left as u32 * right as u32) % super::Q) as u16
    }

    fn pow_mod(mut base: u16, mut exponent: u32) -> u16 {
        let mut result = 1u16;
        while exponent != 0 {
            if exponent & 1 != 0 {
                result = mul_mod(result, base);
            }
            base = mul_mod(base, base);
            exponent >>= 1;
        }
        result
    }

    fn inverse_mod(value: u16) -> u16 {
        pow_mod(value, super::Q - 2)
    }
}
