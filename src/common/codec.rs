// SPDX-License-Identifier: MIT

//! FN-DSA wire-format codecs.
//!
//! Every packed field is serialized least-significant-bit first, as the
//! FN-DSA draft specifies. That differs from the MSB-first packing of the
//! legacy Falcon round-3 format, so the two are not interchangeable.

use alloc::vec::Vec;

use super::verify::Q;

pub(crate) const MAX_FG_BITS: [u32; 11] = [0, 8, 8, 8, 8, 8, 7, 7, 6, 6, 5];
pub(crate) const MAX_FG_BIG_BITS: [u32; 11] = [0, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8];

/// Maximum L-infinity norm of a signature coefficient.
///
/// The compressed format could carry up to 2047, but FN-DSA restricts the
/// norm, and both encoder and decoder enforce it.
pub(crate) const B_INF: u32 = 840;

/// FIPS 206 Algorithm 12: encode `x mod 2^alpha` as `alpha` bits.
///
/// The returned bit string is little-endian: element zero is the
/// least-significant bit.
#[allow(dead_code)]
pub(crate) fn integer_to_bits(mut x: u128, alpha: usize) -> Option<Vec<u8>> {
    if alpha > u128::BITS as usize {
        return None;
    }

    let mut bits = Vec::with_capacity(alpha);
    for _ in 0..alpha {
        bits.push((x & 1) as u8);
        x >>= 1;
    }
    Some(bits)
}

/// FIPS 206 Algorithm 13: decode a little-endian bit string as an integer.
#[allow(dead_code)]
pub(crate) fn bits_to_integer(bits: &[u8]) -> Option<u128> {
    if bits.len() > u128::BITS as usize || bits.iter().any(|&bit| bit > 1) {
        return None;
    }

    let mut value = 0u128;
    for &bit in bits.iter().rev() {
        value = (value << 1) | bit as u128;
    }
    Some(value)
}

pub(crate) const fn bitpacked_len(count: usize, bits: u32) -> usize {
    (count * bits as usize).div_ceil(8)
}

/// Pack the public polynomial as 14-bit values.
///
/// Coefficients use the external representation, i.e. the range `[0, q-1]`.
pub(crate) fn modq_encode(values: &[u16]) -> Option<Vec<u8>> {
    if values.iter().any(|&value| value as u32 >= Q) {
        return None;
    }

    let mut out = Vec::with_capacity(bitpacked_len(values.len(), 14));
    let mut acc = 0u32;
    let mut acc_len = 0u32;
    for &value in values {
        acc |= (value as u32) << acc_len;
        acc_len += 14;
        while acc_len >= 8 {
            out.push(acc as u8);
            acc >>= 8;
            acc_len -= 8;
        }
    }
    if acc_len > 0 {
        out.push(acc as u8);
    }
    Some(out)
}

/// Unpack the public polynomial.
///
/// A coefficient outside `[0, q-1]` makes decoding fail.
pub(crate) fn modq_decode(input: &[u8], logn: u32) -> Option<Vec<u16>> {
    let count = coefficient_count(logn)?;
    if input.len() != bitpacked_len(count, 14) {
        return None;
    }

    let mut values = Vec::with_capacity(count);
    let mut acc = 0u32;
    let mut acc_len = 0u32;
    for &byte in input {
        acc |= (byte as u32) << acc_len;
        acc_len += 8;
        if acc_len >= 14 {
            let value = acc & 0x3FFF;
            acc >>= 14;
            acc_len -= 14;
            if value >= Q {
                return None;
            }
            values.push(value as u16);
        }
    }
    if values.len() != count || acc != 0 {
        return None;
    }
    Some(values)
}

/// Pack signed byte coefficients on `bits` bits each (`trim_i8_encode()`).
pub(crate) fn trim_i8_encode(values: &[i8], bits: u32) -> Option<Vec<u8>> {
    if !(1..=8).contains(&bits) {
        return None;
    }
    let maximum = (1i32 << (bits - 1)) - 1;
    if values
        .iter()
        .any(|&value| (value as i32) < -maximum || (value as i32) > maximum)
    {
        return None;
    }

    let mask = (1u32 << bits) - 1;
    let mut out = Vec::with_capacity(bitpacked_len(values.len(), bits));
    let mut acc = 0u32;
    let mut acc_len = 0u32;
    for &value in values {
        acc |= (value as u8 as u32 & mask) << acc_len;
        acc_len += bits;
        while acc_len >= 8 {
            out.push(acc as u8);
            acc >>= 8;
            acc_len -= 8;
        }
    }
    if acc_len > 0 {
        out.push(acc as u8);
    }
    Some(out)
}

/// Unpack signed byte coefficients.
///
/// The most negative representable value is accepted: the encoders never
/// produce it, but rejecting it here would refuse keys that other conforming
/// implementations emit.
pub(crate) fn trim_i8_decode(input: &[u8], logn: u32, bits: u32) -> Option<Vec<i8>> {
    let count = coefficient_count(logn)?;
    if !(1..=8).contains(&bits) || input.len() != bitpacked_len(count, bits) {
        return None;
    }

    let mask = (1u32 << bits) - 1;
    let sign_bit = 1u32 << (bits - 1);
    let signed_modulus = 1i32 << bits;
    let mut values = Vec::with_capacity(count);
    let mut acc = 0u32;
    let mut acc_len = 0u32;

    for &byte in input {
        acc |= (byte as u32) << acc_len;
        acc_len += 8;
        while acc_len >= bits && values.len() < count {
            let raw = acc & mask;
            acc >>= bits;
            acc_len -= bits;
            let value = if raw & sign_bit == 0 {
                raw as i32
            } else {
                raw as i32 - signed_modulus
            };
            values.push(value as i8);
        }
    }

    if values.len() != count || acc != 0 {
        return None;
    }
    Some(values)
}

/// Compressed (Golomb-Rice) signature encoding (`comp_encode()`).
///
/// The output has exactly `out_len` bytes, zero-padded, as FN-DSA signatures
/// are fixed-size. `None` is returned if a coefficient exceeds [`B_INF`] or
/// if the encoding does not fit.
pub(crate) fn comp_encode(values: &[i16], out_len: usize) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(out_len);
    let mut acc = 0u32;
    let mut acc_len = 0u32;
    for &value in values {
        let negative = value < 0;
        let magnitude = value.unsigned_abs() as u32;
        if magnitude > B_INF {
            return None;
        }

        acc |= (negative as u32 | ((magnitude & 0x7F) << 1)) << acc_len;
        acc_len += 8;
        let high = magnitude >> 7;
        acc |= 1u32 << (acc_len + high);
        acc_len += high + 1;

        while acc_len >= 8 {
            if out.len() >= out_len {
                return None;
            }
            out.push(acc as u8);
            acc >>= 8;
            acc_len -= 8;
        }
    }
    if acc_len > 0 {
        if out.len() >= out_len {
            return None;
        }
        out.push(acc as u8);
    }
    out.resize(out_len, 0);
    Some(out)
}

/// Compressed signature decoding.
///
/// `input` must be exactly the signature's `s2` area; trailing bits and bytes
/// must be zero, encodings must be canonical, and every coefficient must be
/// within [`B_INF`].
pub(crate) fn comp_decode(input: &[u8], logn: u32) -> Option<Vec<i16>> {
    let count = coefficient_count(logn)?;
    let mut values = Vec::with_capacity(count);
    let mut acc = 0u32;
    let mut acc_len = 0u32;
    let mut offset = 0usize;

    for _ in 0..count {
        // Invariant: acc holds acc_len <= 7 pending bits.
        acc |= (*input.get(offset)? as u32) << acc_len;
        offset += 1;
        let negative = acc & 1 != 0;
        let mut magnitude = (acc >> 1) & 0x7F;
        acc >>= 8;

        // Read the unary high part, up to one extra byte.
        if acc == 0 {
            acc |= (*input.get(offset)? as u32) << acc_len;
            offset += 1;
            acc_len += 8;
            if acc == 0 {
                return None;
            }
        }
        let zeros = acc.trailing_zeros();
        magnitude += zeros << 7;
        if magnitude > B_INF {
            return None;
        }
        acc >>= zeros + 1;
        acc_len -= zeros + 1;

        // "-0" is not a canonical encoding.
        if negative && magnitude == 0 {
            return None;
        }
        values.push(if negative {
            -(magnitude as i16)
        } else {
            magnitude as i16
        });
    }

    if acc != 0 || input[offset..].iter().any(|&byte| byte != 0) {
        return None;
    }
    Some(values)
}

fn coefficient_count(logn: u32) -> Option<usize> {
    (1..=10).contains(&logn).then_some(1usize << logn)
}

#[cfg(test)]
mod tests {
    use alloc::{vec, vec::Vec};

    use super::{
        B_INF, bits_to_integer, comp_decode, comp_encode, integer_to_bits, modq_decode,
        modq_encode, trim_i8_decode, trim_i8_encode,
    };

    #[test]
    fn fips_integer_bit_conversion_is_little_endian_and_round_trips() {
        assert_eq!(integer_to_bits(13, 6).unwrap(), [1, 0, 1, 1, 0, 0]);
        assert_eq!(bits_to_integer(&[1, 0, 1, 1, 0, 0]), Some(13));
        assert_eq!(integer_to_bits(0b1_1111, 4).unwrap(), [1, 1, 1, 1]);

        for alpha in [4, 5, 6, 7, 8, 11, 14, 16, 80] {
            let value = (1u128 << (alpha - 1)) | 0b101;
            let bits = integer_to_bits(value, alpha).unwrap();
            assert_eq!(bits_to_integer(&bits), Some(value), "alpha={alpha}");
        }
    }

    #[test]
    fn fips_integer_bit_conversion_rejects_unsupported_inputs() {
        assert_eq!(integer_to_bits(0, 129), None);
        assert_eq!(bits_to_integer(&[0, 2]), None);
        assert_eq!(bits_to_integer(&[0; 129]), None);
    }

    #[test]
    fn modq_packing_is_little_endian() {
        // Four coefficients map to seven bytes; this is the
        // reference layout for h = (1, 2, 3, 4).
        let encoded = modq_encode(&[1, 2, 3, 4]).unwrap();
        assert_eq!(encoded, vec![0x01, 0x80, 0x00, 0x30, 0x00, 0x10, 0x00]);
        assert_eq!(modq_decode(&encoded, 2).unwrap(), vec![1, 2, 3, 4]);
    }

    #[test]
    fn modq_round_trip_and_noncanonical_rejection() {
        let values = (0..512).map(|value| value as u16).collect::<Vec<_>>();
        let encoded = modq_encode(&values).unwrap();
        assert_eq!(modq_decode(&encoded, 9).unwrap(), values);
        assert_eq!(modq_decode(&encoded, 3), None);

        // 12289 is out of range for the external representation; packed
        // least-significant-bit first it is 0x01, 0x30 in the first group.
        assert_eq!(modq_decode(&[0x01, 0x30, 0, 0, 0, 0, 0], 2), None);
    }

    #[test]
    fn trim_round_trip_and_range_rejection() {
        let values = [-15i8, -1, 0, 1, 15, 2, -2, 4];
        let encoded = trim_i8_encode(&values, 5).unwrap();
        assert_eq!(trim_i8_decode(&encoded, 3, 5).unwrap(), values);

        assert!(trim_i8_encode(&[-16], 5).is_none());
        // Eight bits per value is a plain copy, as in trim_i8_encode().
        assert_eq!(trim_i8_encode(&[-1, 2], 8).unwrap(), vec![0xFF, 0x02]);
    }

    #[test]
    fn compressed_round_trip_and_rejections() {
        // A plausible signature: mostly small coefficients, plus both
        // extremes of the allowed L-infinity range.
        let mut values = (0..512)
            .map(|index| match index % 5 {
                0 => -3,
                1 => -128,
                2 => 0,
                3 => 1,
                _ => 2,
            })
            .collect::<Vec<i16>>();
        values[0] = B_INF as i16;
        values[1] = -(B_INF as i16);
        let encoded = comp_encode(&values, 666).unwrap();
        assert_eq!(encoded.len(), 666);
        assert_eq!(comp_decode(&encoded, 9).unwrap(), values);

        // Out-of-range coefficients and encodings that do not fit are refused.
        assert!(comp_encode(&[B_INF as i16 + 1], 666).is_none());
        assert!(comp_encode(&values, 100).is_none());
        assert!(comp_encode(&vec![B_INF as i16; 512], 666).is_none());
        // Non-zero padding is refused.
        let mut padded = encoded.clone();
        *padded.last_mut().unwrap() = 1;
        assert_eq!(comp_decode(&padded, 9), None);
        // "-0" is refused.
        assert_eq!(comp_decode(&[0x01, 0x00], 1), None);
    }
}
