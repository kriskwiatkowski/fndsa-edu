// SPDX-License-Identifier: MIT

//! Public FN-DSA API backed by the crate's first-party integer core.
//!
//! Key generation, decoding, canonical private-key validation, public-key
//! derivation, Falcon wire codecs, verification, and standard CT signing are
//! implemented locally.

use alloc::vec::Vec;
use core::fmt;

use zeroize::{Zeroize, Zeroizing};

use crate::common::{
    codec::{
        MAX_FG_BIG_BITS, MAX_FG_BITS, MAX_SIG_BITS, bitpacked_len, comp_decode, modq_decode,
        modq_encode, trim_i8_decode, trim_i8_encode, trim_i16_decode, trim_i16_encode,
    },
    fixed_keygen::{accepts_fg as accepts_fixed_fg, accepts_solution as accepts_fixed_solution},
    fixed_signer::sign_raw as fixed_sign_raw,
    hash::{derive_keygen_seed as derive_keygen_seed_inner, hash_to_point},
    keygen::{KeygenRng, accepts_fg, sample_fg_from_rng, solve_ntru, solve_ntru_fixed},
    sampler::SamplingRng,
    signer::sign_raw,
    verify::{complete_private, compute_public, validate_private_key, verify_raw},
};

pub const FALCON_512_LOGN: u32 = 9;
pub const FALCON_1024_LOGN: u32 = 10;
pub const KEYGEN_SEED_LEN: usize = 48;
pub const SUPPORTED_LOGN: [u32; 2] = [FALCON_512_LOGN, FALCON_1024_LOGN];

const OID_SHA256: &[u8] = &[0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x01];
const OID_SHA512: &[u8] = &[0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x03];

/// The arithmetic implementation used by a key pair.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ArithmeticBackend {
    /// The existing IEEE-754 dynamic-tree implementation.
    Standard,
    /// Q64.64 arithmetic corresponding to `FALCON_FPR_MODE=2`.
    FixedPoint,
}

/// Pre-hash algorithm selector for HashFN-DSA.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PreHashAlgorithm {
    Sha256,
    Sha512,
}

impl PreHashAlgorithm {
    const fn oid(self) -> &'static [u8] {
        match self {
            Self::Sha256 => OID_SHA256,
            Self::Sha512 => OID_SHA512,
        }
    }
}

/// FIPS 206 message-domain separator.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DomainSeparation<'a> {
    /// Pure FN-DSA with an empty context string.
    None,
    /// Pure FN-DSA with an application context string.
    Context(&'a [u8]),
    /// HashFN-DSA with an application context and pre-hash identifier.
    ///
    /// This variant is retained in the API, but requires the SHA-256/SHA-512
    /// pre-hash implementation that has not yet been ported.
    Prehashed {
        alg: PreHashAlgorithm,
        context: &'a [u8],
    },
}

impl DomainSeparation<'_> {
    fn validate(self) -> Result<(), FalconError> {
        let context = match self {
            Self::None => &[][..],
            Self::Context(context) | Self::Prehashed { context, .. } => context,
        };
        if context.len() > u8::MAX as usize {
            return Err(FalconError::BadArgument);
        }
        Ok(())
    }

    fn hash_to_point(
        self,
        nonce: &[u8],
        message: &[u8],
        logn: u32,
    ) -> Result<Vec<u16>, FalconError> {
        self.validate()?;
        let (flag, context) = match self {
            Self::None => (0u8, &[][..]),
            Self::Context(context) => (0u8, context),
            Self::Prehashed { alg, context } => {
                let _ = alg.oid();
                let _ = context;
                return Err(FalconError::UnsupportedOperation);
            }
        };
        let header = [flag, context.len() as u8];
        hash_to_point(&[nonce, &header, context, message], logn).ok_or(FalconError::InternalError)
    }
}

/// Errors returned by the first-party FN-DSA API.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FalconError {
    RandomError,
    SizeError,
    FormatError,
    BadSignature,
    BadArgument,
    InternalError,
    UnsupportedOperation,
}

impl fmt::Display for FalconError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self {
            Self::RandomError => "random number generation failed",
            Self::SizeError => "buffer size error",
            Self::FormatError => "invalid format",
            Self::BadSignature => "invalid signature",
            Self::BadArgument => "invalid argument",
            Self::InternalError => "internal error",
            Self::UnsupportedOperation => "operation is not yet implemented",
        };
        formatter.write_str(message)
    }
}

#[cfg(feature = "std")]
impl std::error::Error for FalconError {}

/// A serialized FN-DSA signature.
#[derive(Clone, Debug)]
pub struct FnDsaSignature {
    data: Vec<u8>,
}

impl FnDsaSignature {
    pub fn from_bytes(data: Vec<u8>) -> Result<Self, FalconError> {
        if data.len() < 41 {
            return Err(FalconError::FormatError);
        }
        let high = data[0] & 0xF0;
        if high != 0x30 && high != 0x50 {
            return Err(FalconError::FormatError);
        }
        if !is_supported_logn((data[0] & 0x0F) as u32) {
            return Err(FalconError::BadArgument);
        }
        Ok(Self { data })
    }

    pub fn to_bytes(&self) -> &[u8] {
        &self.data
    }

    pub fn into_bytes(self) -> Vec<u8> {
        self.data
    }

    pub fn verify(
        signature: &[u8],
        public_key: &[u8],
        message: &[u8],
        domain: &DomainSeparation<'_>,
    ) -> Result<(), FalconError> {
        verify(signature, public_key, message, domain)
    }
}

#[derive(Debug)]
pub struct EncodedKeypair {
    logn: u32,
    backend: ArithmeticBackend,
    private_key: Zeroizing<Vec<u8>>,
    public_key: Vec<u8>,
}

impl EncodedKeypair {
    /// Generate a key pair using OS randomness.
    ///
    /// Callers that require reproducible test keys should use
    /// [`Self::generate_from_seed`].
    #[cfg(feature = "std")]
    pub fn generate(logn: u32) -> Result<Self, FalconError> {
        Self::generate_with_backend(logn, ArithmeticBackend::Standard)
    }

    /// Generate a key pair with the selected arithmetic backend.
    #[cfg(feature = "std")]
    pub fn generate_with_backend(
        logn: u32,
        backend: ArithmeticBackend,
    ) -> Result<Self, FalconError> {
        validate_logn(logn)?;
        use std::io::Read;

        let mut seed = [0u8; KEYGEN_SEED_LEN];
        std::fs::File::open("/dev/urandom")
            .and_then(|mut file| file.read_exact(&mut seed))
            .map_err(|_| FalconError::RandomError)?;
        let result = Self::generate_from_seed_with_backend(logn, &seed, backend);
        seed.zeroize();
        result
    }

    /// Generate a deterministic standard Falcon key pair from seed material.
    ///
    /// A SHAKE256 stream expands the seed and is consumed continuously across
    /// rejected candidates, matching the reference generator's retry model.
    pub fn generate_from_seed(logn: u32, seed_material: &[u8]) -> Result<Self, FalconError> {
        Self::generate_from_seed_with_backend(logn, seed_material, ArithmeticBackend::Standard)
    }

    /// Generate a deterministic key pair using an explicitly selected
    /// arithmetic backend.
    ///
    /// `FixedPoint` uses Q64.64 FFT checks and its own fixed Babai reduction;
    /// it does not fall back to the standard signer's floating-point path.
    pub fn generate_from_seed_with_backend(
        logn: u32,
        seed_material: &[u8],
        backend: ArithmeticBackend,
    ) -> Result<Self, FalconError> {
        validate_logn(logn)?;
        let mut seed = derive_keygen_seed_inner(seed_material);
        let mut rng = KeygenRng::from_seed(&seed);
        seed.zeroize();

        loop {
            let (mut f, mut g) =
                sample_fg_from_rng(&mut rng, logn).ok_or(FalconError::InternalError)?;
            let accepted = match backend {
                ArithmeticBackend::Standard => accepts_fg(&f, &g, logn),
                ArithmeticBackend::FixedPoint => accepts_fixed_fg(&f, &g, logn),
            };
            if !accepted {
                f.zeroize();
                g.zeroize();
                continue;
            }
            let big_f = match backend {
                ArithmeticBackend::Standard => solve_ntru(&f, &g, logn),
                ArithmeticBackend::FixedPoint => solve_ntru_fixed(&f, &g, logn),
            };
            let Some(mut big_f) = big_f else {
                f.zeroize();
                g.zeroize();
                continue;
            };
            let Some(mut big_g) = complete_private(&f, &g, &big_f, logn) else {
                f.zeroize();
                g.zeroize();
                big_f.zeroize();
                continue;
            };
            if !validate_private_key(&f, &g, &big_f, &big_g, logn) {
                f.zeroize();
                g.zeroize();
                big_f.zeroize();
                big_g.zeroize();
                continue;
            }
            if backend == ArithmeticBackend::FixedPoint
                && !accepts_fixed_solution(&f, &g, &big_f, &big_g, logn)
            {
                f.zeroize();
                g.zeroize();
                big_f.zeroize();
                big_g.zeroize();
                continue;
            }
            let Some(public_coefficients) = compute_public(&f, &g, logn) else {
                f.zeroize();
                g.zeroize();
                big_f.zeroize();
                big_g.zeroize();
                continue;
            };

            let private_key = (|| {
                let mut encoded = Vec::with_capacity(falcon_private_key_size(logn));
                encoded.push(0x50 | logn as u8);
                encoded.extend(trim_i8_encode(&f, MAX_FG_BITS[logn as usize])?);
                encoded.extend(trim_i8_encode(&g, MAX_FG_BITS[logn as usize])?);
                encoded.extend(trim_i8_encode(&big_f, MAX_FG_BIG_BITS[logn as usize])?);
                Some(encoded)
            })()
            .ok_or(FalconError::InternalError)?;
            let public_key = (|| {
                let mut encoded = Vec::with_capacity(falcon_public_key_size(logn));
                encoded.push(logn as u8);
                encoded.extend(modq_encode(&public_coefficients)?);
                Some(encoded)
            })()
            .ok_or(FalconError::InternalError)?;

            f.zeroize();
            g.zeroize();
            big_f.zeroize();
            big_g.zeroize();
            if private_key.len() != falcon_private_key_size(logn)
                || public_key.len() != falcon_public_key_size(logn)
            {
                return Err(FalconError::InternalError);
            }
            return Ok(Self {
                logn,
                backend,
                private_key: Zeroizing::new(private_key),
                public_key,
            });
        }
    }

    /// Import a serialized key pair, checking that both encodings agree.
    pub fn from_keys(private_key: &[u8], public_key: &[u8]) -> Result<Self, FalconError> {
        Self::from_keys_with_backend(private_key, public_key, ArithmeticBackend::Standard)
    }

    /// Import keys for an explicitly selected signer backend.
    pub fn from_keys_with_backend(
        private_key: &[u8],
        public_key: &[u8],
        backend: ArithmeticBackend,
    ) -> Result<Self, FalconError> {
        let keypair = Self::from_private_key_with_backend(private_key, backend)?;
        if keypair.public_key != public_key {
            return Err(FalconError::FormatError);
        }
        Ok(keypair)
    }

    /// Import a canonical serialized private key and recompute its public key.
    ///
    /// In addition to checking the encoding, this validates the recovered
    /// `G` and the exact NTRU relation. This rejects malformed key material
    /// before a future signer can use it.
    pub fn from_private_key(private_key: &[u8]) -> Result<Self, FalconError> {
        Self::from_private_key_with_backend(private_key, ArithmeticBackend::Standard)
    }

    /// Import a canonical private key for an explicitly selected backend.
    ///
    /// Fixed-point imports additionally require the NTRUGEN range checks that
    /// bound every fixed FFT intermediate used during signing.
    pub fn from_private_key_with_backend(
        private_key: &[u8],
        backend: ArithmeticBackend,
    ) -> Result<Self, FalconError> {
        let (logn, mut f, mut g, mut big_f) = decode_private_key(private_key)?;
        let mut big_g = match complete_private(&f, &g, &big_f, logn) {
            Some(big_g) => big_g,
            None => {
                f.zeroize();
                g.zeroize();
                big_f.zeroize();
                return Err(FalconError::FormatError);
            }
        };
        if !validate_private_key(&f, &g, &big_f, &big_g, logn) {
            f.zeroize();
            g.zeroize();
            big_f.zeroize();
            big_g.zeroize();
            return Err(FalconError::FormatError);
        }
        if backend == ArithmeticBackend::FixedPoint
            && (!accepts_fixed_fg(&f, &g, logn)
                || !accepts_fixed_solution(&f, &g, &big_f, &big_g, logn))
        {
            f.zeroize();
            g.zeroize();
            big_f.zeroize();
            big_g.zeroize();
            return Err(FalconError::FormatError);
        }
        let public_coefficients = match compute_public(&f, &g, logn) {
            Some(public_coefficients) => public_coefficients,
            None => {
                f.zeroize();
                g.zeroize();
                big_f.zeroize();
                big_g.zeroize();
                return Err(FalconError::FormatError);
            }
        };
        f.zeroize();
        g.zeroize();
        big_f.zeroize();
        big_g.zeroize();

        let mut public_key = Vec::with_capacity(falcon_public_key_size(logn));
        public_key.push(logn as u8);
        public_key.extend(modq_encode(&public_coefficients).ok_or(FalconError::InternalError)?);
        if public_key.len() != falcon_public_key_size(logn) {
            return Err(FalconError::InternalError);
        }

        Ok(Self {
            logn,
            backend,
            private_key: Zeroizing::new(private_key.to_vec()),
            public_key,
        })
    }

    pub fn public_key_from_private(private_key: &[u8]) -> Result<Vec<u8>, FalconError> {
        Ok(Self::from_private_key(private_key)?.public_key)
    }

    pub const fn logn(&self) -> u32 {
        self.logn
    }

    pub const fn backend(&self) -> ArithmeticBackend {
        self.backend
    }

    pub fn private_key(&self) -> &[u8] {
        &self.private_key
    }

    pub fn public_key(&self) -> &[u8] {
        &self.public_key
    }

    /// Deterministically generate a standard FIPS 206 CT signature.
    ///
    /// `signing_seed` is expanded with SHAKE256 together with this key and
    /// message. The resulting stream supplies both the 40-byte nonce and the
    /// Gaussian sampler; equal inputs therefore yield equal signatures.
    pub fn sign_deterministic(
        &self,
        message: &[u8],
        signing_seed: &[u8],
        domain: &DomainSeparation<'_>,
    ) -> Result<FnDsaSignature, FalconError> {
        domain.validate()?;
        let (logn, mut f, mut g, mut big_f) = decode_private_key(&self.private_key)?;
        let mut big_g = complete_private(&f, &g, &big_f, logn).ok_or(FalconError::FormatError)?;
        let public = modq_decode(&self.public_key[1..], logn).ok_or(FalconError::InternalError)?;
        let context = match domain {
            DomainSeparation::None => &[][..],
            DomainSeparation::Context(context) | DomainSeparation::Prehashed { context, .. } => {
                *context
            }
        };
        let domain_header = [0u8, context.len() as u8];
        let mut rng = SamplingRng::from_parts(&[
            signing_seed,
            &self.private_key,
            &self.public_key,
            &domain_header,
            context,
            message,
        ]);

        let result = loop {
            let mut nonce = [0u8; 40];
            rng.fill(&mut nonce);
            let challenge = match domain.hash_to_point(&nonce, message, logn) {
                Ok(challenge) => challenge,
                Err(error) => break Err(error),
            };
            let s2 = match self.backend {
                ArithmeticBackend::Standard => {
                    sign_raw(&f, &g, &big_f, &big_g, &challenge, &public, logn, &mut rng)
                }
                ArithmeticBackend::FixedPoint => {
                    fixed_sign_raw(&f, &g, &big_f, &big_g, &challenge, &public, logn, &mut rng)
                }
            };
            let Some(s2) = s2 else {
                continue;
            };
            let Some(encoded_s2) = trim_i16_encode(&s2, MAX_SIG_BITS[logn as usize]) else {
                continue;
            };
            let mut data = Vec::with_capacity(falcon_signature_ct_size(logn));
            data.push(0x50 | logn as u8);
            data.extend(nonce);
            data.extend(encoded_s2);
            if data.len() != falcon_signature_ct_size(logn) {
                break Err(FalconError::InternalError);
            }
            break Ok(FnDsaSignature { data });
        };

        f.zeroize();
        g.zeroize();
        big_f.zeroize();
        big_g.zeroize();
        result
    }

    /// Sign using OS randomness.
    #[cfg(feature = "std")]
    pub fn sign(
        &self,
        message: &[u8],
        domain: &DomainSeparation<'_>,
    ) -> Result<FnDsaSignature, FalconError> {
        use std::io::Read;

        let mut seed = [0u8; KEYGEN_SEED_LEN];
        std::fs::File::open("/dev/urandom")
            .and_then(|mut file| file.read_exact(&mut seed))
            .map_err(|_| FalconError::RandomError)?;
        let result = self.sign_deterministic(message, &seed, domain);
        seed.zeroize();
        result
    }

    pub fn verify(
        &self,
        signature: &[u8],
        message: &[u8],
        domain: &DomainSeparation<'_>,
    ) -> Result<(), FalconError> {
        verify(signature, &self.public_key, message, domain)
    }
}

/// Verify a serialized FN-DSA signature.
pub fn verify(
    signature: &[u8],
    public_key: &[u8],
    message: &[u8],
    domain: &DomainSeparation<'_>,
) -> Result<(), FalconError> {
    domain.validate()?;
    let (logn, public) = decode_public_key(public_key)?;
    if signature.len() < 41 || (signature[0] & 0x0F) as u32 != logn {
        return Err(FalconError::FormatError);
    }

    let signature_values = match signature[0] & 0xF0 {
        0x50 => {
            if signature.len() != falcon_signature_ct_size(logn) {
                return Err(FalconError::FormatError);
            }
            trim_i16_decode(&signature[41..], logn, MAX_SIG_BITS[logn as usize])
                .ok_or(FalconError::FormatError)?
                .values
        }
        0x30 => {
            if signature.len() > falcon_signature_compressed_max_size(logn) {
                return Err(FalconError::FormatError);
            }
            let decoded = comp_decode(&signature[41..], logn).ok_or(FalconError::FormatError)?;
            if decoded.bytes_read + 41 != signature.len() {
                let padded = signature.len() == falcon_signature_padded_size(logn);
                if !padded
                    || signature[41 + decoded.bytes_read..]
                        .iter()
                        .any(|&byte| byte != 0)
                {
                    return Err(FalconError::FormatError);
                }
            }
            decoded.values
        }
        _ => return Err(FalconError::FormatError),
    };

    let challenge = domain.hash_to_point(&signature[1..41], message, logn)?;
    if verify_raw(&challenge, &signature_values, &public, logn) {
        Ok(())
    } else {
        Err(FalconError::BadSignature)
    }
}

/// Derive the 48-byte seed consumed by deterministic key generation.
pub fn derive_keygen_seed(seed_material: &[u8]) -> [u8; KEYGEN_SEED_LEN] {
    derive_keygen_seed_inner(seed_material)
}

pub const fn falcon_private_key_size(logn: u32) -> usize {
    if logn < 1 || logn > 10 {
        return 0;
    }
    let encoded = if logn <= 3 {
        3usize << logn
    } else {
        (10usize - (logn as usize >> 1)) << (logn - 2)
    };
    encoded + (1usize << logn) + 1
}

pub const fn falcon_public_key_size(logn: u32) -> usize {
    if logn < 1 || logn > 10 {
        return 0;
    }
    1 + bitpacked_len(1usize << logn, 14)
}

const fn falcon_signature_compressed_max_size(logn: u32) -> usize {
    let n = 1usize << logn;
    (((11 * n) + (101usize >> (10 - logn)) + 7) >> 3) + 41
}

const fn falcon_signature_padded_size(logn: u32) -> usize {
    let shift = 10 - logn;
    44 + 3 * (256usize >> shift)
        + 2 * (128usize >> shift)
        + 3 * (64usize >> shift)
        + 2 * (16usize >> shift)
        - 2 * (2usize >> shift)
        - 8 * (1usize >> shift)
}

const fn falcon_signature_ct_size(logn: u32) -> usize {
    (3usize << (logn - 1)) - if logn == 3 { 1 } else { 0 } + 41
}

fn decode_private_key(private_key: &[u8]) -> Result<(u32, Vec<i8>, Vec<i8>, Vec<i8>), FalconError> {
    let (&header, encoded) = private_key.split_first().ok_or(FalconError::FormatError)?;
    if header & 0xF0 != 0x50 {
        return Err(FalconError::FormatError);
    }
    let logn = (header & 0x0F) as u32;
    validate_logn(logn)?;
    if private_key.len() != falcon_private_key_size(logn) {
        return Err(FalconError::FormatError);
    }

    let n = 1usize << logn;
    let fg_len = bitpacked_len(n, MAX_FG_BITS[logn as usize]);
    let big_len = bitpacked_len(n, MAX_FG_BIG_BITS[logn as usize]);
    let (f_bytes, remaining) = encoded.split_at(fg_len);
    let (g_bytes, remaining) = remaining.split_at(fg_len);
    let (big_bytes, trailing) = remaining.split_at(big_len);
    if !trailing.is_empty() {
        return Err(FalconError::FormatError);
    }

    let f = trim_i8_decode(f_bytes, logn, MAX_FG_BITS[logn as usize])
        .ok_or(FalconError::FormatError)?;
    let g = trim_i8_decode(g_bytes, logn, MAX_FG_BITS[logn as usize])
        .ok_or(FalconError::FormatError)?;
    let big = trim_i8_decode(big_bytes, logn, MAX_FG_BIG_BITS[logn as usize])
        .ok_or(FalconError::FormatError)?;
    Ok((logn, f, g, big))
}

fn decode_public_key(public_key: &[u8]) -> Result<(u32, Vec<u16>), FalconError> {
    let (&header, encoded) = public_key.split_first().ok_or(FalconError::FormatError)?;
    if header & 0xF0 != 0x00 {
        return Err(FalconError::FormatError);
    }
    let logn = (header & 0x0F) as u32;
    validate_logn(logn)?;
    if public_key.len() != falcon_public_key_size(logn) {
        return Err(FalconError::FormatError);
    }
    let coefficients = modq_decode(encoded, logn).ok_or(FalconError::FormatError)?;
    Ok((logn, coefficients))
}

const fn is_supported_logn(logn: u32) -> bool {
    matches!(logn, FALCON_512_LOGN | FALCON_1024_LOGN)
}

fn validate_logn(logn: u32) -> Result<(), FalconError> {
    is_supported_logn(logn)
        .then_some(())
        .ok_or(FalconError::BadArgument)
}

#[cfg(test)]
mod tests {
    use alloc::{vec, vec::Vec};

    use super::{
        DomainSeparation, EncodedKeypair, FALCON_512_LOGN, FALCON_1024_LOGN, FalconError,
        falcon_private_key_size, falcon_public_key_size, verify,
    };
    use crate::common::codec::{MAX_FG_BIG_BITS, MAX_FG_BITS, trim_i8_encode};

    #[test]
    fn deterministic_key_generation_encodes_a_valid_keypair() {
        let first = EncodedKeypair::generate_from_seed(FALCON_512_LOGN, b"seed").unwrap();
        let second = EncodedKeypair::generate_from_seed(FALCON_512_LOGN, b"seed").unwrap();
        assert_eq!(first.private_key(), second.private_key());
        assert_eq!(first.public_key(), second.public_key());
        assert_eq!(
            first.private_key().len(),
            falcon_private_key_size(FALCON_512_LOGN)
        );
        assert_eq!(
            first.public_key().len(),
            falcon_public_key_size(FALCON_512_LOGN)
        );
        assert!(EncodedKeypair::from_keys(first.private_key(), first.public_key()).is_ok());

        // Generated with falconFixed/keygen_ref/keygen.c after expanding
        // `b"seed"` with the same SHAKE256 seed derivation.
        assert_eq!(
            first.public_key(),
            decode_hex(concat!(
                "0935014eca3f4de958a5bd64c3047b5386c39237127244612409b8865f7d354fd0ef47b1192d102ac1c9b6618c9d217d63a65b4a03a0ef8e700386c9746ade20",
                "b6101f3801a52770c996e8629df63b6a9d8091264b313556ca0bd0fa4d0ed1142b6dcd8b10c1a8860981379e75c39259d33221556b6c100ab11abc76492fba51",
                "966e650c96225a7ee9e88166fe1e15f219961068914db8a54853365302fb28e85bdc899574a3826a4f5f916bc8526ea353f208d81620022f10f5726adec66070",
                "a9d8679bc937cd1df013afd2b504a07222258932811f77dacca9a42df4d6312b7c54050c09ec8a7297461d6b4f4941b0e1babaefd6629359b4039b05994aa6ca",
                "15a50c3c6c81feb9aa23f065a454c2c95f985c85f613090e74603627e69ca86c14619ac87c967d43d8a0d4c1104315a820a264a526ad34b510f694d0af8587a7",
                "9e83f100b5848b55db4170812b25f36c4286727078e009bc5a501bba82e5b70f9a66c79c555d720120891f920d9d657bd05c8b2f47d63248dbe5062a504f55d1",
                "6b3c80dc54a83d5fcc3962cfe0b044a6af6d6e41ec553a78de8204bc5964a1e9f9198d19453dbcfe410153c922444bb7c5682f1c8199c19f5fe478965c2785e3",
                "a939c9fb6b30a8d067c106e6ade5eebf9956752d0b31397e17d00a1cd61b1cec43396b7ebcb56df806ae69b4d014f8836baf8c063287a0a4dd57f1e318f6cfd4",
                "3da000c74e1afe3ded42e63f52ea9780b1141551a63fc51c4726627408b56457f5022654115ef5424f611ab899f80307bba07e49db519fba95fac4b2ef9b201c",
                "aa4d46d3e5a6b44e5019be473428ce70eabf540d81c256b0f20ae73da107368349c3bfac2855c4588528224e035f05ce7f05b7b28e16da52f16ed32642f236cd",
                "135809590606f65aea9c9884904037882d4a8d6699b9a9896a731dea29b57fcda89685325b93e1cd3124fb466ae92a04a8b9a071801136f13ec9a8d4a6611956",
                "06fa18288090e8867803514b7daf289a20ff83221e67c262e904fc9da36e1a6c2d2c9a49ae9c6181e8d303c7dfdb9c48ad4512685018fefa0670ad9f5d685629",
                "a75869ba8c4e1942670d24c9c55ac52a22b7199d68fa0e0b1c49c0d6779a8b13053a48461e90495a0b36e4c7b256e0f98acf0da44b72ecb9bc8324054c02b7fa",
                "43d08874857a461e5c7d2202515c443078f1723576824412393e60902e2c31797435efc51812d1e6803ccbcbad440e597905fba69a6195e9678573e97dc7419f",
                "55",
            ))
        );
    }

    #[test]
    fn deterministic_falcon_1024_key_generation_encodes_a_valid_keypair() {
        let keypair = EncodedKeypair::generate_from_seed(
            FALCON_1024_LOGN,
            b"falcon-1024 deterministic keygen",
        )
        .unwrap();
        assert_eq!(
            keypair.private_key().len(),
            falcon_private_key_size(FALCON_1024_LOGN)
        );
        assert_eq!(
            keypair.public_key().len(),
            falcon_public_key_size(FALCON_1024_LOGN)
        );
        assert!(EncodedKeypair::from_keys(keypair.private_key(), keypair.public_key()).is_ok());
    }

    #[test]
    fn deterministic_falcon_512_ct_signing_verifies_and_binds_message_and_domain() {
        let keypair =
            EncodedKeypair::generate_from_seed(FALCON_512_LOGN, b"falcon-512 signing key").unwrap();
        let domain = DomainSeparation::Context(b"invoice-v1");
        let first = keypair
            .sign_deterministic(
                b"approve invoice #739",
                b"falcon-512 signing coins",
                &domain,
            )
            .unwrap();
        let second = keypair
            .sign_deterministic(
                b"approve invoice #739",
                b"falcon-512 signing coins",
                &domain,
            )
            .unwrap();

        assert_eq!(first.to_bytes(), second.to_bytes());
        assert_eq!(first.to_bytes().len(), 809);
        keypair
            .verify(first.to_bytes(), b"approve invoice #739", &domain)
            .unwrap();
        assert_eq!(
            keypair
                .verify(first.to_bytes(), b"approve invoice #740", &domain)
                .unwrap_err(),
            FalconError::BadSignature
        );
        assert_eq!(
            keypair
                .verify(
                    first.to_bytes(),
                    b"approve invoice #739",
                    &DomainSeparation::Context(b"invoice-v2"),
                )
                .unwrap_err(),
            FalconError::BadSignature
        );
    }

    #[test]
    fn deterministic_falcon_1024_ct_signing_verifies() {
        let keypair =
            EncodedKeypair::generate_from_seed(FALCON_1024_LOGN, b"falcon-1024 signing key")
                .unwrap();
        let domain = DomainSeparation::Context(b"release-v1");
        let signature = keypair
            .sign_deterministic(
                b"sign the FN-DSA release",
                b"falcon-1024 signing coins",
                &domain,
            )
            .unwrap();

        assert_eq!(signature.to_bytes().len(), 1_577);
        keypair
            .verify(signature.to_bytes(), b"sign the FN-DSA release", &domain)
            .unwrap();
    }

    #[test]
    fn fixed_point_backend_generates_and_signs_deterministically() {
        let keypair = EncodedKeypair::generate_from_seed_with_backend(
            FALCON_512_LOGN,
            b"fixed-point FN-DSA key",
            super::ArithmeticBackend::FixedPoint,
        )
        .unwrap();
        assert_eq!(keypair.backend(), super::ArithmeticBackend::FixedPoint);
        let domain = DomainSeparation::Context(b"fixed-backend");
        let first = keypair
            .sign_deterministic(b"fixed backend message", b"fixed backend coins", &domain)
            .unwrap();
        let second = keypair
            .sign_deterministic(b"fixed backend message", b"fixed backend coins", &domain)
            .unwrap();
        assert_eq!(first.to_bytes(), second.to_bytes());
        keypair
            .verify(first.to_bytes(), b"fixed backend message", &domain)
            .unwrap();

        let imported = EncodedKeypair::from_private_key_with_backend(
            keypair.private_key(),
            super::ArithmeticBackend::FixedPoint,
        )
        .unwrap();
        assert_eq!(imported.public_key(), keypair.public_key());
    }

    #[test]
    fn fixed_point_backend_supports_falcon_1024() {
        let keypair = EncodedKeypair::generate_from_seed_with_backend(
            FALCON_1024_LOGN,
            b"fixed-point FN-DSA 1024 key",
            super::ArithmeticBackend::FixedPoint,
        )
        .unwrap();
        let domain = DomainSeparation::Context(b"fixed-backend-1024");
        let signature = keypair
            .sign_deterministic(
                b"fixed backend 1024 message",
                b"fixed backend 1024 coins",
                &domain,
            )
            .unwrap();
        keypair
            .verify(signature.to_bytes(), b"fixed backend 1024 message", &domain)
            .unwrap();
    }

    #[test]
    fn malformed_private_key_is_rejected_before_public_derivation() {
        let logn = FALCON_512_LOGN;
        let mut f = vec![0i8; 1 << logn];
        let mut g = vec![0i8; 1 << logn];
        let big = vec![0i8; 1 << logn];
        f[0] = 1;
        g[0] = -3;
        g[4] = 7;

        let mut private = Vec::with_capacity(falcon_private_key_size(logn));
        private.push(0x50 | logn as u8);
        private.extend(trim_i8_encode(&f, MAX_FG_BITS[logn as usize]).unwrap());
        private.extend(trim_i8_encode(&g, MAX_FG_BITS[logn as usize]).unwrap());
        private.extend(trim_i8_encode(&big, MAX_FG_BIG_BITS[logn as usize]).unwrap());

        assert_eq!(private.len(), falcon_private_key_size(logn));
        assert_eq!(
            EncodedKeypair::from_private_key(&private).unwrap_err(),
            FalconError::FormatError
        );
    }

    #[test]
    fn imports_a_private_key_with_a_valid_ntru_relation() {
        let private_key = decode_hex(concat!(
            "59e3eefd0bdf4114110113e101ff90440b62fd000000080fbe23ef41ec2fff13ffbbfc2105f48ff90fa03c000ebbf75042ffd102041eb8f8023d00a1010c50ff",
            "10100a08007f1c113ff3e07d082f810c103c03b0030bef4510004110313f0fe1bef4607b20414727eec3f02f810fe23efc71810bd03cdfe04018713d0fafc6ef",
            "e045002f3ff40001fbfefff83e42e80f81fb90c4f7c0fdf41e791b907efbf1400c2e80ffdf3b044ec0f7bf890040bff3b13fec2e03080f4003ff8107ffbdf061",
            "07343efdf8404503af7b0c30fe03de7eeff24524003dfc1044f7aec003befc0fd0bf00a1051bf14110414207f0bef03f46002149101f40d81081ffc07b1b70be",
            "100fc0f04fb703bebcf87000efadc5f87fbb041007eceffbffc07bf790020bcffe0bf1410bd20603e0bb046ffd0bef7d080f82fb8fbbe85f86f00ec40430fcfc",
            "70fef7e044100ffe17f002fc3f47045f750bf17efbf07ff41ffa07e184040fc317ee7d0bfffb0410fc0bd081ffc17f0bd03d13dffcfc3043ec30400811390be1",
            "c1e83eb80800f7f81fc3302044e8003f10113ef83ec6dfef432b9f41145fbd101fc40c10420bef02ef8f870b713cf02f7d07f141240e06ec3f0114300107d039",
            "f0313e0f8f84082eff03e0ca13bffdf44f03f7e142fc1008046141f0207f044f39042201f82f3d13efc9ec0fbd10010307bf00ec1f40f03fc8187e42ffefc6ff",
            "f0bb0bff00fbc041f450bc10317fd0204503ceca101002fc50bd07f0bc07ff010020c30020421bd042ec2ffeec20c600217e24107e07fef8f44001136081085f",
            "b6ec1ffe00200107a1bce88181f7b042180f05fc2fc0d3dfc40c218007b1bef83fbcf40e44e7e0fe1c60fefc00c0fc707ef4103f03f13ff420fffc30fff03085",
            "080f80002037f81046241f0307f1fc0fff06f870bff44204fc11371c0ec2ffb0bf1420850bc101ec003ff05fc90c1f3dec1105f801071ffe47ffeefcf7b181ef",
            "f13df000c10420bcf4110af86ec50bf081085102f7e30303f0c5fc0048e3c07afc0043f3f1bdfc3f4408603703afc4182143f011430fb0bb0bcf7d1831bf2410",
            "c1ec2cf8f40aea01fff8d4d3d4eff8120115ebfa00081b06ee2d162525ed22f510132e0f19dce7f53ffc3dfe0d07d9f608145010f236f11deae60106f603ff23",
            "cf090217de180e071729fbebf7f2e417e30be4f5e10c10e839e8ec330edcf8f617f710f502f22bdadfee0feb1ef2fd29f6fd18f80adbcfe601eaf5dffef8f301",
            "fbf606f715f2110c0614ef1524d80ffdf5e537ffe42401fbe4fceb09ec04fc0c04f6290bd71cef090c10e3f3410d28ebdd1ed82df6dde618f803e0e5e0ff0429",
            "e3fcdfedf106f0e103e0062406f7f60026ea1e190ae5000a16211c1eef0eec0b19fd04d3ef0a0914f6dff01f07ff320ffce40713feeee0cc3123f30cf2f1e90f",
            "d617fd1609e3fd03d116d40cfa13caec0b0e0cf8f104e9070af6060d2904f4e708ee16fafbf420150e11f4e42213f61a02d5e7e9f015ec030b0a1008d20c18df",
            "0ce91c0c15f90dffeb17020224e1142103dadaed2d241f15fdeff9d1091912c7f71e0efb1ce4b3080c04f7f91e0a1819cd0deccce6050ce5fc0315d328fe17fe",
            "0edae1f806e40110440d08fde51702d71b1118eb00061811000fe918fbdc2b0ff01307fd0cebfb0cf1033009e3f9c00fdd14e91f0eff091cfd0cdf050a16f118",
            "1b131bc61ffcf4e8e2e22108f7ff0310eae6131dda100a110210e1fb281c18ecf114ed1af21016020ee3fcf10217fd05c6cad301100b110413f80afc08ddf610",
            "01"
        ));

        let keypair = EncodedKeypair::from_private_key(&private_key).unwrap();
        assert_eq!(keypair.private_key(), private_key);
        assert_eq!(
            keypair.public_key().len(),
            falcon_public_key_size(FALCON_512_LOGN)
        );
        assert!(EncodedKeypair::from_keys(&private_key, keypair.public_key()).is_ok());
    }

    #[test]
    fn rejects_oversized_context_before_hashing() {
        let public = [FALCON_512_LOGN as u8];
        let signature = [0u8; 41];
        assert_eq!(
            verify(
                &signature,
                &public,
                b"message",
                &DomainSeparation::Context(&[0u8; 256]),
            )
            .unwrap_err(),
            FalconError::BadArgument
        );
    }

    #[test]
    fn verifies_standard_port_interoperability_vector() {
        let public_key = decode_hex(concat!(
            "097c3def78122d0b78ade0a0b5096d675ee27124e263bfb2be302de2ec9c52403656a4076da084f5f6495031c03ab73716471ad9ad09a295628ae0786208a6900df62d037e0fa969e224e38bd8bc54b18aab45ef6b1dae9df99018eea04595f157d7a6bb723903169ad49fde514a124ecb8619f5921095cfa7f1e15546ad81104553198ea4f12410fff6c72def1529e9d93fc57abbf4af92635d48b66da32ba58906698899665111df411033ca0e8307ad213f7b4dd0319cbe51eb0cd2de5c867f91d3e935807dacf8938da2b7a8ecabecd5bf0a5eb95aab14c97bc64e7ba8196f65ec5b591e56701eaadda39414a611f58579c5a28202d65b489e87916d229e2b40c9000ac5c264a4aa260d895df7d009771780f3b906a4ca70d4b2d9d40a5531f41f41cb5bcc85151b2926c122097d13100b6154276e5e13558d9f376692e3978bc13fa4fc33ee5d5415c936324ee6d438755db4bfc21079b933c2e351cc61bc3d78b92e942b64b8f4c4056b3f697708f6171273fd760036512b8b4210333e49f225a41da0c5cc8e3f009492ec1afe7b89e828ff6a29aa46e9c2dd8dfe1dc95583c3e723aede786b6a072e1b7012e822cbc7ba08865741c359115eaf142e867071d1dbd4550622891d105713eee960d93f9211a5a05dddf87adf6c6750e6dd155547c0893c50a0f6907faa6197f21d512548709ce103d82250f21c05e4eb244d42dea84754a1551cc13a9f5ef6ad9e9d01a59cac5efed3e9a1d342a900d5781b51f1a3301b2a73ea1756d288141f0621400e74287aa7273fb262b465cb361a608c80e924e51c868727cd5a06a2829961cf29869c8dd9849604fb3e8d1cd729da3a11dc56355c55304e6d0ae7afefba38d178c752cbb93e8646b7dddfb990f411a8c08efcab640241c36b0f42ccdac66b64d91b56e4b33e8f809141ca7447c031ba25569b01469053a457129fa3161a318329770ee7a54ebdb68b864405752a254c8f200c54b2b6f1c46d717d9ca76f622bbbad4e5781a71c32c2b041b941ae9f8dd8a6eeac275b569041bcc24e087451b39509aabd2abb56f6a209a7e19de7880b118f25f12aa1db49ba527c43cea114566dffe7f562d9902d94b1f4022a38b58bf03703a653603688c02bcd089421723f8bbe7d6dbb71fd2a055bc115f375d71f0ac6afe525448db709837195e98269a982f63a57376de66a56b6d787b862d6abf0c52e2c399ee852054e1499708391d32a71885a2141ea895090d144e30d2f"
        ));
        let signature = decode_hex(concat!(
            "59c2b68ef9ca0adc45f43c1f709a7b7c8fa27d5d24d7a84ac4ff50649ff3bd6b5dad46151fb584ff99faf04cf8c09df88044ff40cafaaf86ee904f032fcc0a8155fea09affdff5162034f8dfe712505dff201df51fe1fd7071fbf02b031fea05a04501eee9048f651470a3093f5401501508b03810c01c08f01cf05fd5f4001dfe3f72060f32f4a0de045fe2fe1fbafbe01e02b0e008c02c04703deeef90f7a02400205eff6fb2fd6f7deb0ffbf2df8ef7500df7d0fdf26e9b085f7cf68f08f62f57fbf048f530ae0b2ff5fe9fcff69064edee77072e8bf530affe9fd5fd6072ec1041fd4013084ff6ef0080091083fb304e0131050bbff5fe30bb0300570a90aefad02b07b0ddeaa02ceedfa9fc2048ff8017fd7f79fcb01bf17f90004016fd008b0570d9f8d09d09809d113e67f8a0700460d701d04f004fb702109f049fd307ffd8f73faa078eccff4f3a0a30ebf9aff30e504f170140013ff6ebff13f9101f09bf79eecf47faaf88ffe086ff1092fb4f3efa9031fb1f7810107af8afc0f2af4801c08bf8600903e042093094029f6b0acef1ebdf2205c00cf5305f0550b2fa9007e8805df9800a0ca053fc6149070fa111ffe4064f0b0b1ea408ff640be10a0c40d2f75ff9011fb8018f14f97054f12079ff8023f95ffa06aff9f3600a03bfd506a001fac04bf1f0a8036015fe7f8cfda03f02b0130cf02309d102fb9fe6fe8014fe9f3ff32f1bf71f04ee2f2f02ffd203d00f0bdfb0fd0f3fff3fe0f6b039efd0b2fdc049ed9001f9304df490cd138ed7f41080f11f4c0a8f5f01b046f1d06ffe0f8ffe91a3fa612a10afcdf460a7ea0f7106af4af7205cfa1045fccfce09e02709416c023fd5fa7fc2ffc1ae01c065fdf101ee40b9fae09ff20f29018095f85fba0a10abfc20fc0a8fcd029027050fcd04d018f9ef79033f8df62150017f48fe004915a0160f0f9ef6af7ef7600102ef12054ec8082fcef9dfa3f4809ef3907102bfae03fff5f34155f9f068f8ff23ff5f4ff75042050014ed1feafd9fd7005fbbf8202cfe008afd215a03efb4f5dfaaf69f7d02ef1a067fa2f32f25f84fe0ffa06104f035049fa7e9df25f68f59f14ebb0e4f970dcf97052f5609406f096ef6077009faa018"
        ));

        verify(
            &signature,
            &public_key,
            b"first-party Rust verifier interoperability vector",
            &DomainSeparation::Context(b"interop"),
        )
        .unwrap();

        assert_eq!(
            verify(
                &signature,
                &public_key,
                b"first-party Rust verifier interoperability vector!",
                &DomainSeparation::Context(b"interop"),
            )
            .unwrap_err(),
            FalconError::BadSignature
        );
    }

    fn decode_hex(input: &str) -> Vec<u8> {
        assert_eq!(input.len() % 2, 0);
        input
            .as_bytes()
            .chunks_exact(2)
            .map(|pair| {
                let high = (pair[0] as char).to_digit(16).unwrap();
                let low = (pair[1] as char).to_digit(16).unwrap();
                ((high << 4) | low) as u8
            })
            .collect()
    }
}
