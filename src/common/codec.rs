// SPDX-License-Identifier: MIT

//! Falcon wire-format codecs, ported from the Falcon Project's MIT-licensed
//! `falconFixed/codec.c`.

use alloc::vec::Vec;

use super::verify::Q;

pub(crate) const MAX_FG_BITS: [u32; 11] = [0, 8, 8, 8, 8, 8, 7, 7, 6, 6, 5];
pub(crate) const MAX_FG_BIG_BITS: [u32; 11] = [0, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8];
pub(crate) const MAX_SIG_BITS: [u32; 11] = [0, 10, 11, 11, 12, 12, 12, 12, 12, 12, 12];

/// FIPS 206 Algorithm 12: encode `x mod 2^alpha` as `alpha` bits.
///
/// The returned bit string is little-endian: element zero is the
/// least-significant bit. The FN-DSA uses of this procedure require at most
/// 14 bits; the `u128` interface also covers the 80-bit BaseSampler input.
/// `None` is returned when `alpha` exceeds the native representation.
///
/// This standalone helper is not used by the legacy Falcon byte codecs below:
/// those retain their interoperable MSB-first C packing.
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
///
/// The first bit is the least-significant bit, matching
/// [`integer_to_bits`]. The implementation accepts at most 128 bits and
/// rejects inputs containing values other than zero or one.
///
/// This standalone helper is not used by the legacy Falcon byte codecs below:
/// those retain their interoperable MSB-first C packing.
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

pub(crate) struct Decoded<T> {
    pub(crate) values: Vec<T>,
    pub(crate) bytes_read: usize,
}

pub(crate) const fn bitpacked_len(count: usize, bits: u32) -> usize {
    (count * bits as usize).div_ceil(8)
}

pub(crate) fn modq_encode(values: &[u16]) -> Option<Vec<u8>> {
    if values.iter().any(|&value| value as u32 >= Q) {
        return None;
    }

    let mut out = Vec::with_capacity(bitpacked_len(values.len(), 14));
    let mut acc = 0u32;
    let mut acc_len = 0u32;
    for &value in values {
        acc = (acc << 14) | value as u32;
        acc_len += 14;
        while acc_len >= 8 {
            acc_len -= 8;
            out.push((acc >> acc_len) as u8);
        }
    }
    if acc_len > 0 {
        out.push((acc << (8 - acc_len)) as u8);
    }
    Some(out)
}

pub(crate) fn modq_decode(input: &[u8], logn: u32) -> Option<Vec<u16>> {
    let count = coefficient_count(logn)?;
    if input.len() != bitpacked_len(count, 14) {
        return None;
    }

    let mut values = Vec::with_capacity(count);
    let mut acc = 0u32;
    let mut acc_len = 0u32;
    for &byte in input {
        acc = (acc << 8) | byte as u32;
        acc_len += 8;
        if acc_len >= 14 {
            acc_len -= 14;
            let value = (acc >> acc_len) & 0x3FFF;
            if value >= Q {
                return None;
            }
            values.push(value as u16);
        }
    }
    if values.len() != count || (acc & ((1u32 << acc_len) - 1)) != 0 {
        return None;
    }
    Some(values)
}

#[allow(dead_code)]
pub(crate) fn trim_i8_encode(values: &[i8], bits: u32) -> Option<Vec<u8>> {
    let mut promoted = Vec::with_capacity(values.len());
    promoted.extend(values.iter().map(|&value| value as i16));
    trim_i16_encode(&promoted, bits)
}

#[allow(dead_code)]
pub(crate) fn trim_i16_encode(values: &[i16], bits: u32) -> Option<Vec<u8>> {
    let (minimum, maximum, mask) = trim_parameters(bits)?;
    if values
        .iter()
        .any(|&value| (value as i32) < minimum || (value as i32) > maximum)
    {
        return None;
    }

    let mut out = Vec::with_capacity(bitpacked_len(values.len(), bits));
    let mut acc = 0u32;
    let mut acc_len = 0u32;
    for &value in values {
        acc = (acc << bits) | ((value as u16 as u32) & mask);
        acc_len += bits;
        while acc_len >= 8 {
            acc_len -= 8;
            out.push((acc >> acc_len) as u8);
        }
    }
    if acc_len > 0 {
        out.push((acc << (8 - acc_len)) as u8);
    }
    Some(out)
}

pub(crate) fn trim_i8_decode(input: &[u8], logn: u32, bits: u32) -> Option<Vec<i8>> {
    let decoded = trim_i16_decode(input, logn, bits)?;
    decoded
        .values
        .into_iter()
        .map(|value| i8::try_from(value).ok())
        .collect()
}

pub(crate) fn trim_i16_decode(input: &[u8], logn: u32, bits: u32) -> Option<Decoded<i16>> {
    let count = coefficient_count(logn)?;
    let (_, _, mask) = trim_parameters(bits)?;
    if input.len() != bitpacked_len(count, bits) {
        return None;
    }

    let sign_bit = 1u32 << (bits - 1);
    let signed_modulus = 1i32 << bits;
    let forbidden = -(1i32 << (bits - 1));
    let mut values = Vec::with_capacity(count);
    let mut acc = 0u32;
    let mut acc_len = 0u32;

    for &byte in input {
        acc = (acc << 8) | byte as u32;
        acc_len += 8;
        while acc_len >= bits && values.len() < count {
            acc_len -= bits;
            let raw = (acc >> acc_len) & mask;
            let value = if raw & sign_bit == 0 {
                raw as i32
            } else {
                raw as i32 - signed_modulus
            };
            if value == forbidden {
                return None;
            }
            values.push(value as i16);
        }
    }

    if values.len() != count || (acc & ((1u32 << acc_len) - 1)) != 0 {
        return None;
    }
    Some(Decoded {
        values,
        bytes_read: input.len(),
    })
}

#[allow(dead_code)]
pub(crate) fn comp_encode(values: &[i16]) -> Option<Vec<u8>> {
    if values
        .iter()
        .any(|&value| !(-2_047..=2_047).contains(&value))
    {
        return None;
    }

    let mut out = Vec::new();
    let mut acc = 0u32;
    let mut acc_len = 0u32;
    for &value in values {
        let negative = value < 0;
        let magnitude = value.unsigned_abs() as u32;
        acc = (acc << 1) | negative as u32;
        acc = (acc << 7) | (magnitude & 127);
        acc_len += 8;
        let high = magnitude >> 7;
        acc = (acc << (high + 1)) | 1;
        acc_len += high + 1;

        while acc_len >= 8 {
            acc_len -= 8;
            out.push((acc >> acc_len) as u8);
        }
    }
    if acc_len > 0 {
        out.push((acc << (8 - acc_len)) as u8);
    }
    Some(out)
}

pub(crate) fn comp_decode(input: &[u8], logn: u32) -> Option<Decoded<i16>> {
    let count = coefficient_count(logn)?;
    let mut values = Vec::with_capacity(count);
    let mut acc = 0u32;
    let mut acc_len = 0u32;
    let mut offset = 0usize;

    for _ in 0..count {
        let byte = *input.get(offset)?;
        offset += 1;
        acc = (acc << 8) | byte as u32;
        let first = acc >> acc_len;
        let negative = first & 128 != 0;
        let mut magnitude = first & 127;

        loop {
            if acc_len == 0 {
                let byte = *input.get(offset)?;
                offset += 1;
                acc = (acc << 8) | byte as u32;
                acc_len = 8;
            }
            acc_len -= 1;
            if (acc >> acc_len) & 1 != 0 {
                break;
            }
            magnitude += 128;
            if magnitude > 2_047 {
                return None;
            }
        }

        if negative && magnitude == 0 {
            return None;
        }
        values.push(if negative {
            -(magnitude as i16)
        } else {
            magnitude as i16
        });
    }

    if (acc & ((1u32 << acc_len) - 1)) != 0 {
        return None;
    }
    Some(Decoded {
        values,
        bytes_read: offset,
    })
}

fn coefficient_count(logn: u32) -> Option<usize> {
    (1..=10).contains(&logn).then_some(1usize << logn)
}

fn trim_parameters(bits: u32) -> Option<(i32, i32, u32)> {
    if !(1..=15).contains(&bits) {
        return None;
    }
    let maximum = (1i32 << (bits - 1)) - 1;
    Some((-maximum, maximum, (1u32 << bits) - 1))
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::{
        bits_to_integer, comp_decode, comp_encode, integer_to_bits, modq_decode, modq_encode,
        trim_i16_decode, trim_i16_encode,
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
    fn modq_round_trip_and_noncanonical_rejection() {
        let values = [0, 1, 12_288, 17, 999];
        let encoded = modq_encode(&values).unwrap();
        assert_eq!(modq_decode(&encoded, 3), None);

        let values = (0..512).map(|value| value as u16).collect::<Vec<_>>();
        let encoded = modq_encode(&values).unwrap();
        assert_eq!(modq_decode(&encoded, 9).unwrap(), values);
    }

    #[test]
    fn trim_round_trip_and_forbidden_minimum_rejection() {
        let values = [-15, -1, 0, 1, 15, 2, -2, 4];
        let encoded = trim_i16_encode(&values, 5).unwrap();
        assert_eq!(trim_i16_decode(&encoded, 3, 5).unwrap().values, values);

        assert!(trim_i16_encode(&[-16], 5).is_none());
    }

    #[test]
    fn compressed_round_trip_and_negative_zero_rejection() {
        let values = (0..512)
            .map(|index| match index % 5 {
                0 => -2_047,
                1 => -128,
                2 => 0,
                3 => 127,
                _ => 2_047,
            })
            .collect::<Vec<i16>>();
        let encoded = comp_encode(&values).unwrap();
        assert_eq!(comp_decode(&encoded, 9).unwrap().values, values);

        assert!(comp_decode(&[0x80, 0x80], 1).is_none());
    }
}
