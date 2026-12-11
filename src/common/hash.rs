// SPDX-License-Identifier: MIT

//! SHAKE256 primitives shared by the FN-DSA implementation.
//!
//! The message representative binds the hashed verifying key, the domain
//! separation context and the message; hash-to-point expands a nonce and that
//! representative into a polynomial modulo `q`.

use alloc::vec::Vec;
use sha3::{
    Shake256,
    digest::{ExtendableOutput, Update, XofReader},
};

use crate::fndsa::KEYGEN_SEED_LEN;

use super::verify::Q;

/// Length of the hashed verifying key and of the message representative.
pub(crate) const MU_LEN: usize = 64;

/// Derive the 48-byte seed consumed by deterministic key generation.
pub(crate) fn derive_keygen_seed(seed_material: &[u8]) -> [u8; KEYGEN_SEED_LEN] {
    let mut shake = Shake256::default();
    shake.update(seed_material);

    let mut reader = shake.finalize_xof();
    let mut seed = [0u8; KEYGEN_SEED_LEN];
    reader.read(&mut seed);
    seed
}

/// `SHAKE256(vrfy_key)[0..64]`.
pub(crate) fn hashed_vrfy_key(vrfy_key: &[u8]) -> [u8; MU_LEN] {
    let mut shake = Shake256::default();
    shake.update(vrfy_key);
    let mut reader = shake.finalize_xof();
    let mut out = [0u8; MU_LEN];
    reader.read(&mut out);
    out
}

/// Compute the message representative `mu`, as `fndsa_compute_mu()`.
///
/// `id` is the DER-encoded OID of the pre-hash function (tag `0x06`), or an
/// empty slice for the raw-message case; `hv` is the pre-hash value or the
/// raw message. `None` is returned for an over-long context string or a
/// syntactically invalid identifier.
pub(crate) fn compute_mu(
    hashed_vrfy_key: &[u8; MU_LEN],
    context: &[u8],
    id: &[u8],
    hv: &[u8],
) -> Option<[u8; MU_LEN]> {
    if context.len() > 255 {
        return None;
    }
    // Header byte: 0x00 for a raw message, 0x01 for a pre-hashed one.
    let prehash_flag = match id.first() {
        None => 0u8,
        Some(&0x06) => {
            let length = *id.get(1)? as usize;
            if length > 127 || id.len() != length + 2 {
                return None;
            }
            1u8
        }
        Some(_) => return None,
    };

    let mut shake = Shake256::default();
    shake.update(hashed_vrfy_key);
    shake.update(&[prehash_flag, context.len() as u8]);
    shake.update(context);
    shake.update(id);
    shake.update(hv);

    let mut reader = shake.finalize_xof();
    let mut mu = [0u8; MU_LEN];
    reader.read(&mut mu);
    Some(mu)
}

/// Hash a nonce and message representative to a polynomial in
/// `Z_q[X]/(X^n + 1)`, as `hash_to_point()`.
///
/// `krm` selects the key-recovery-mode domain separation; it is `false` for
/// standard signatures. Note that the 16-bit samples are little-endian.
pub(crate) fn hash_to_point(
    nonce: &[u8],
    mu: &[u8; MU_LEN],
    krm: bool,
    logn: u32,
) -> Option<Vec<u16>> {
    if !(1..=10).contains(&logn) || nonce.len() != 40 {
        return None;
    }

    let mut shake = Shake256::default();
    shake.update(nonce);
    shake.update(mu);
    if krm {
        shake.update(&[1u8]);
    }
    let mut reader = shake.finalize_xof();
    let mut point = Vec::with_capacity(1usize << logn);
    let mut sample = [0u8; 2];

    while point.len() < (1usize << logn) {
        reader.read(&mut sample);
        let value = u16::from_le_bytes(sample) as u32;
        if value < 61_445 {
            point.push((value % Q) as u16);
        }
    }
    Some(point)
}

#[cfg(test)]
mod tests {
    use super::{compute_mu, derive_keygen_seed, hash_to_point, hashed_vrfy_key};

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
    fn mu_rejects_bad_identifiers_and_contexts() {
        let hashed = hashed_vrfy_key(b"vkey");
        assert!(compute_mu(&hashed, &[0u8; 256], &[], b"msg").is_none());
        assert!(compute_mu(&hashed, &[], &[0x05, 0x01, 0x02], b"msg").is_none());
        // Truncated OID (claims 9 content bytes but carries 2).
        assert!(compute_mu(&hashed, &[], &[0x06, 0x09, 0x01, 0x02], b"msg").is_none());
        assert!(compute_mu(&hashed, b"ctx", &[], b"msg").is_some());
    }

    #[test]
    fn hash_to_point_is_deterministic_and_reduced() {
        let mu = [7u8; 64];
        let first = hash_to_point(&[1u8; 40], &mu, false, 9).unwrap();
        let second = hash_to_point(&[1u8; 40], &mu, false, 9).unwrap();

        assert_eq!(first, second);
        assert_eq!(first.len(), 512);
        assert!(first.iter().all(|&coefficient| coefficient < 12_289));
        assert_ne!(hash_to_point(&[1u8; 40], &mu, true, 9).unwrap(), first);
        assert!(hash_to_point(&[1u8; 39], &mu, false, 9).is_none());
    }
}
