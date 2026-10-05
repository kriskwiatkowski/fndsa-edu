// SPDX-License-Identifier: MIT

//! SHAKE256 primitives shared by the FN-DSA implementation.

use alloc::vec::Vec;
use sha3::{
    Shake256,
    digest::{ExtendableOutput, Update, XofReader},
};

use crate::fndsa::KEYGEN_SEED_LEN;

use super::verify::Q;

/// Derive the 48-byte seed consumed by deterministic key generation.
pub(crate) fn derive_keygen_seed(seed_material: &[u8]) -> [u8; KEYGEN_SEED_LEN] {
    let mut shake = Shake256::default();
    shake.update(seed_material);

    let mut reader = shake.finalize_xof();
    let mut seed = [0u8; KEYGEN_SEED_LEN];
    reader.read(&mut seed);
    seed
}

/// Hash byte-string parts to a uniform polynomial in `Z_q[X]/(X^n + 1)`.
///
/// This is the rejection-sampling `hash_to_point_vartime()` procedure from
/// `falconFixed/common.c`. Verification processes only public inputs, so this
/// straightforward variant is appropriate here.
pub(crate) fn hash_to_point(parts: &[&[u8]], logn: u32) -> Option<Vec<u16>> {
    if !(1..=10).contains(&logn) {
        return None;
    }

    let mut shake = Shake256::default();
    for part in parts {
        shake.update(part);
    }
    let mut reader = shake.finalize_xof();
    let mut point = Vec::with_capacity(1usize << logn);
    let mut sample = [0u8; 2];

    while point.len() < (1usize << logn) {
        reader.read(&mut sample);
        let value = u16::from_be_bytes(sample) as u32;
        if value < 61_445 {
            point.push((value % Q) as u16);
        }
    }
    Some(point)
}

#[cfg(test)]
mod tests {
    use super::{derive_keygen_seed, hash_to_point};

    #[test]
    fn seed_derivation_is_stable() {
        assert_eq!(
            derive_keygen_seed(b"fixed-point-fndsa-portable rust keygen seed"),
            [
                0x9D, 0xCF, 0x0C, 0x45, 0x12, 0xB0, 0xE0, 0x49, 0xBA, 0x46, 0x0D, 0x35, 0xA5, 0x02,
                0x76, 0x6A, 0x70, 0xB8, 0x73, 0x14, 0xC8, 0xB2, 0x5B, 0xA0, 0xAE, 0x52, 0x22, 0x68,
                0x4F, 0x2C, 0xA5, 0xCF, 0xD6, 0xEE, 0x8C, 0xC6, 0x1D, 0xD4, 0x7F, 0x33, 0xC5, 0xB4,
                0x9F, 0x96, 0x57, 0x24, 0x44, 0xE2,
            ]
        );
    }

    #[test]
    fn hash_to_point_is_deterministic_and_reduced() {
        let first = hash_to_point(&[b"nonce", b"message"], 9).unwrap();
        let second = hash_to_point(&[b"nonce", b"message"], 9).unwrap();

        assert_eq!(first, second);
        assert_eq!(first.len(), 512);
        assert!(first.iter().all(|&coefficient| coefficient < 12_289));
    }
}
