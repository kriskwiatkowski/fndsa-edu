// SPDX-License-Identifier: MIT

//! Negacyclic NTT modulo 12289.
//!
//! This is the table-driven binary transform from Falcon's `vrfy.c`.  The
//! tables are generated at compile time from its canonical definition:
//! `R * g^bitrev_10(i) mod q`, for `g = 7` and its inverse.

pub(crate) const Q: u32 = 12_289;

const Q0I: u32 = 12_287;
const R: u32 = 4_091;
const R2: u16 = 10_952;
const GMB: [u16; 1 << 10] = make_table(7);
const IGMB: [u16; 1 << 10] = make_table(8_778);

/// Compute the forward negacyclic NTT in place.
///
/// Values are in the normal modulo-`q` representation both before and after
/// the transform. The transform's ordering is the one used by `vrfy.c`.
pub(crate) fn forward(values: &mut [u16], logn: u32) {
    let n = 1usize << logn;
    debug_assert!((1..=10).contains(&logn));
    debug_assert_eq!(values.len(), n);

    let mut t = n;
    let mut m = 1usize;
    while m < n {
        let ht = t >> 1;
        for i in 0..m {
            let s = GMB[m + i];
            let j1 = i * t;
            let j2 = j1 + ht;
            for j in j1..j2 {
                let u = values[j];
                let v = montgomery_mul(values[j + ht], s);
                values[j] = add(u, v);
                values[j + ht] = sub(u, v);
            }
        }
        t = ht;
        m <<= 1;
    }
}

/// Compute the inverse negacyclic NTT in place.
pub(crate) fn inverse(values: &mut [u16], logn: u32) {
    let n = 1usize << logn;
    debug_assert!((1..=10).contains(&logn));
    debug_assert_eq!(values.len(), n);

    let mut t = 1usize;
    let mut m = n;
    while m > 1 {
        let hm = m >> 1;
        let dt = t << 1;
        for i in 0..hm {
            let s = IGMB[hm + i];
            let j1 = i * dt;
            let j2 = j1 + t;
            for j in j1..j2 {
                let u = values[j];
                let v = values[j + t];
                values[j] = add(u, v);
                values[j + t] = montgomery_mul(sub(u, v), s);
            }
        }
        t = dt;
        m = hm;
    }

    let mut n_inverse_montgomery = R as u16;
    let mut size = n;
    while size > 1 {
        n_inverse_montgomery = half(n_inverse_montgomery);
        size >>= 1;
    }
    for value in values {
        *value = montgomery_mul(*value, n_inverse_montgomery);
    }
}

/// Convert all coefficients to Montgomery representation.
///
/// This is `mq_poly_tomonty()` from `vrfy.c`, used before
/// [`pointwise_montgomery`] when multiplying transformed polynomials.
pub(crate) fn to_montgomery(values: &mut [u16]) {
    for value in values {
        *value = montgomery_mul(*value, R2);
    }
}

/// Multiply a Montgomery-representation transform by a normal transform.
pub(crate) fn pointwise_montgomery(left: &mut [u16], right: &[u16]) {
    debug_assert_eq!(left.len(), right.len());
    for (left, &right) in left.iter_mut().zip(right) {
        *left = montgomery_mul(*left, right);
    }
}

/// Divide two normal-representation field elements.
pub(crate) fn divide(numerator: u16, denominator: u16) -> u16 {
    debug_assert_ne!(denominator, 0);
    mul(numerator, inverse_mod(denominator))
}

const fn make_table(generator: u16) -> [u16; 1 << 10] {
    let mut table = [0u16; 1 << 10];
    let mut index = 0usize;
    while index < table.len() {
        let exponent = reverse_10(index);
        table[index] = ((R * pow_mod(generator as u32, exponent)) % Q) as u16;
        index += 1;
    }
    table
}

const fn reverse_10(mut value: usize) -> u32 {
    let mut reversed = 0u32;
    let mut bit = 0;
    while bit < 10 {
        reversed = (reversed << 1) | (value as u32 & 1);
        value >>= 1;
        bit += 1;
    }
    reversed
}

const fn pow_mod(mut base: u32, mut exponent: u32) -> u32 {
    let mut result = 1u32;
    while exponent != 0 {
        if exponent & 1 != 0 {
            result = (result * base) % Q;
        }
        base = (base * base) % Q;
        exponent >>= 1;
    }
    result
}

fn add(left: u16, right: u16) -> u16 {
    let sum = left as u32 + right as u32;
    (if sum >= Q { sum - Q } else { sum }) as u16
}

fn sub(left: u16, right: u16) -> u16 {
    (if left >= right {
        left as u32 - right as u32
    } else {
        left as u32 + Q - right as u32
    }) as u16
}

fn half(value: u16) -> u16 {
    ((value as u32 + if value & 1 == 0 { 0 } else { Q }) >> 1) as u16
}

fn montgomery_mul(left: u16, right: u16) -> u16 {
    let product = left as u32 * right as u32;
    let correction = (product.wrapping_mul(Q0I) & 0xFFFF) * Q;
    let reduced = (product + correction) >> 16;
    (if reduced >= Q { reduced - Q } else { reduced }) as u16
}

fn mul(left: u16, right: u16) -> u16 {
    ((left as u32 * right as u32) % Q) as u16
}

fn inverse_mod(value: u16) -> u16 {
    let mut base = value as u32;
    let mut exponent = Q - 2;
    let mut result = 1u32;
    while exponent != 0 {
        if exponent & 1 != 0 {
            result = (result * base) % Q;
        }
        base = (base * base) % Q;
        exponent >>= 1;
    }
    result as u16
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::{GMB, IGMB, Q, forward, inverse, pointwise_montgomery, to_montgomery};

    fn test_polynomial(logn: u32, seed: u32) -> alloc::vec::Vec<u16> {
        let n = 1usize << logn;
        (0..n)
            .scan(seed, |state, index| {
                *state = state
                    .wrapping_mul(1_664_525)
                    .wrapping_add(1_013_904_223)
                    .wrapping_add(index as u32);
                Some((*state % Q) as u16)
            })
            .collect()
    }

    fn schoolbook_negacyclic(left: &[u16], right: &[u16]) -> alloc::vec::Vec<u16> {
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
            .into_iter()
            .map(|value| value.rem_euclid(Q as i64) as u16)
            .collect()
    }

    #[test]
    fn tables_match_falcon_vrfy_c() {
        assert_eq!(
            &GMB[..8],
            &[4091, 7888, 11060, 11208, 6960, 4342, 6275, 9759]
        );
        assert_eq!(
            &IGMB[..8],
            &[4091, 4401, 1081, 1229, 2530, 6014, 7947, 5329]
        );
        assert_eq!(GMB[1023], 9949);
        assert_eq!(IGMB[1023], 8230);
    }

    #[test]
    fn inverse_round_trip_for_all_sizes() {
        for logn in 1..=10 {
            let original = test_polynomial(logn, 0xC0FF_EE00 ^ logn);
            let mut transformed = original.clone();
            forward(&mut transformed, logn);
            inverse(&mut transformed, logn);
            assert_eq!(transformed, original, "logn={logn}");
        }
    }

    #[test]
    fn multiplication_matches_schoolbook_at_falcon_sizes() {
        for logn in [9, 10] {
            let left = test_polynomial(logn, 0x1234_5678);
            let right = test_polynomial(logn, 0x9ABC_DEF0);
            let expected = schoolbook_negacyclic(&left, &right);

            let mut transformed_left = left;
            let mut transformed_right = right;
            forward(&mut transformed_left, logn);
            forward(&mut transformed_right, logn);
            to_montgomery(&mut transformed_left);
            pointwise_montgomery(&mut transformed_left, &transformed_right);
            inverse(&mut transformed_left, logn);

            assert_eq!(transformed_left, expected, "logn={logn}");
        }
    }
}
