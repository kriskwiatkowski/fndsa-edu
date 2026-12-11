// SPDX-License-Identifier: MIT

//! Public FN-DSA API backed by the crate's first-party integer core.
//!
//! Key generation, decoding, canonical private-key validation, public-key
//! derivation, the FN-DSA wire codecs, verification and signing are
//! implemented locally. Signing keys carry the 64-byte hashed verifying key,
//! verifying keys store `h` in NTT representation, and signatures are the
//! fixed-size compressed form with a `0x30 | logn` header byte.

use alloc::vec::Vec;
use core::fmt;

use zeroize::{Zeroize, Zeroizing};

use crate::common::{
    codec::{
        MAX_FG_BIG_BITS, MAX_FG_BITS, bitpacked_len, comp_decode, comp_encode, modq_decode,
        modq_encode, trim_i8_decode, trim_i8_encode,
    },
    fixed_keygen::{accepts_fg as accepts_fixed_fg, accepts_solution as accepts_fixed_solution},
    fixed_signer::sign_raw as fixed_sign_raw,
    hash::{
        MU_LEN, compute_mu as compute_mu_inner, derive_keygen_seed as derive_keygen_seed_inner,
        hash_to_point, hashed_vrfy_key as hashed_vrfy_key_inner,
    },
    keygen::{KeygenRng, accepts_fg, sample_fg_from_rng, solve_ntru, solve_ntru_fixed},
    sampler::SamplingRng,
    signer::sign_raw,
    verify::{complete_private, compute_public, validate_private_key, verify_raw},
};

pub const FALCON_512_LOGN: u32 = 9;
pub const FALCON_1024_LOGN: u32 = 10;
pub const KEYGEN_SEED_LEN: usize = 48;
pub const SUPPORTED_LOGN: [u32; 2] = [FALCON_512_LOGN, FALCON_1024_LOGN];

/// Length of the nonce stored in a signature.
pub const NONCE_LEN: usize = 40;

/// Length of the hashed verifying key and of the message representative.
pub const MU_SIZE: usize = MU_LEN;

/// Top four bits of the leading byte of a standard signature (`SIG_TYPE_STD`).
const SIG_TYPE_STD: u8 = 0x30;

/// DER-encoded OID of a NIST hash function, i.e. an `FNDSA_HASH_ID_*`
/// OID, with its ASN.1 tag and length included.
const fn nist_hash_oid(identifier: u8) -> [u8; 11] {
    [
        0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, identifier,
    ]
}

const OID_SHA256: [u8; 11] = nist_hash_oid(0x01);
const OID_SHA384: [u8; 11] = nist_hash_oid(0x02);
const OID_SHA512: [u8; 11] = nist_hash_oid(0x03);
const OID_SHA512_256: [u8; 11] = nist_hash_oid(0x06);
const OID_SHA3_256: [u8; 11] = nist_hash_oid(0x08);
const OID_SHA3_384: [u8; 11] = nist_hash_oid(0x09);
const OID_SHA3_512: [u8; 11] = nist_hash_oid(0x0A);
const OID_SHAKE128: [u8; 11] = nist_hash_oid(0x0B);
const OID_SHAKE256: [u8; 11] = nist_hash_oid(0x0C);

/// The arithmetic implementation used by a key pair.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ArithmeticBackend {
    /// The existing IEEE-754 dynamic-tree implementation.
    Standard,
    /// Fixed-point arithmetic: Q32.32 for key generation, Q32.64 for
    /// signing.
    FixedPoint,
}

/// Pre-hash algorithm selector for HashFN-DSA.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PreHashAlgorithm {
    Sha256,
    Sha384,
    Sha512,
    Sha512_256,
    Sha3_256,
    Sha3_384,
    Sha3_512,
    Shake128,
    Shake256,
}

impl PreHashAlgorithm {
    /// The DER-encoded OID injected into the message representative.
    pub const fn oid(self) -> &'static [u8] {
        match self {
            Self::Sha256 => &OID_SHA256,
            Self::Sha384 => &OID_SHA384,
            Self::Sha512 => &OID_SHA512,
            Self::Sha512_256 => &OID_SHA512_256,
            Self::Sha3_256 => &OID_SHA3_256,
            Self::Sha3_384 => &OID_SHA3_384,
            Self::Sha3_512 => &OID_SHA3_512,
            Self::Shake128 => &OID_SHAKE128,
            Self::Shake256 => &OID_SHAKE256,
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
    /// The caller computes the digest itself: the `message` argument of the
    /// signing and verification entry points is then the pre-hash value, not
    /// the message.
    Prehashed {
        alg: PreHashAlgorithm,
        context: &'a [u8],
    },
    /// "External mu": the `message` argument is the 64-byte message
    /// representative, as computed by [`compute_mu`].
    ///
    /// The caller supplies the message representative directly.
    ExternalMu,
}

impl DomainSeparation<'_> {
    fn validate(self) -> Result<(), FalconError> {
        let context = match self {
            Self::None | Self::ExternalMu => &[][..],
            Self::Context(context) | Self::Prehashed { context, .. } => context,
        };
        if context.len() > u8::MAX as usize {
            return Err(FalconError::BadArgument);
        }
        Ok(())
    }

    /// Compute the message representative for this domain separator.
    ///
    /// `hashed_vrfy_key` is `SHAKE256(vrfy_key)[0..64]`; `message` is the raw
    /// message, the pre-hash value, or mu itself, depending on the variant.
    fn mu(
        self,
        hashed_vrfy_key: &[u8; MU_LEN],
        message: &[u8],
    ) -> Result<[u8; MU_LEN], FalconError> {
        self.validate()?;
        let (context, id) = match self {
            Self::None => (&[][..], &[][..]),
            Self::Context(context) => (context, &[][..]),
            Self::Prehashed { alg, context } => (context, alg.oid()),
            Self::ExternalMu => {
                let mu: [u8; MU_LEN] = message.try_into().map_err(|_| FalconError::BadArgument)?;
                return Ok(mu);
            }
        };
        compute_mu_inner(hashed_vrfy_key, context, id, message).ok_or(FalconError::BadArgument)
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
        if data.is_empty() || data[0] & 0xF0 != SIG_TYPE_STD {
            return Err(FalconError::FormatError);
        }
        let logn = (data[0] & 0x0F) as u32;
        if !is_supported_logn(logn) {
            return Err(FalconError::BadArgument);
        }
        if data.len() != falcon_signature_size(logn) {
            return Err(FalconError::FormatError);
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
    /// `FixedPoint` uses Q32.32 FFT checks and its own fixed Babai reduction;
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

            let public_key = (|| {
                let mut encoded = Vec::with_capacity(falcon_public_key_size(logn));
                encoded.push(logn as u8);
                encoded.extend(modq_encode(&public_coefficients)?);
                Some(encoded)
            })()
            .ok_or(FalconError::InternalError)?;
            // The signing key carries SHAKE256(vrfy_key) as its last 64
            // bytes, exactly as fndsa_keygen() writes it.
            let private_key = (|| {
                let mut encoded = Vec::with_capacity(falcon_private_key_size(logn));
                encoded.push(0x50 | logn as u8);
                encoded.extend(trim_i8_encode(&f, MAX_FG_BITS[logn as usize])?);
                encoded.extend(trim_i8_encode(&g, MAX_FG_BITS[logn as usize])?);
                encoded.extend(trim_i8_encode(&big_f, MAX_FG_BIG_BITS[logn as usize])?);
                encoded.extend(hashed_vrfy_key_inner(&public_key));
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
    /// Fixed-point imports additionally require the range checks that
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
        // The signing key's trailing hash must match the derived verifying
        // key, otherwise mu would be computed from a different key.
        if private_key[private_key.len() - MU_SIZE..] != hashed_vrfy_key_inner(&public_key) {
            return Err(FalconError::FormatError);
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

    /// The hashed verifying key stored in the last 64 bytes of the signing
    /// key, i.e. `fndsa_hashed_vrfykey_from_signkey()`.
    pub fn hashed_vrfy_key(&self) -> &[u8; MU_SIZE] {
        let tail = &self.private_key[self.private_key.len() - MU_SIZE..];
        tail.try_into().expect("signing key carries a 64-byte hash")
    }

    /// Deterministically generate a standard FN-DSA signature.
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
        // mu binds the verifying key, the context and the message, as in
        // fndsa_compute_mu(); the per-signature nonce is hashed with mu only.
        let mu = domain.mu(self.hashed_vrfy_key(), message)?;
        let mut rng =
            SamplingRng::from_parts(&[signing_seed, &self.private_key, &self.public_key, &mu]);

        let result = loop {
            let mut nonce = [0u8; NONCE_LEN];
            rng.fill(&mut nonce);
            let challenge = match hash_to_point(&nonce, &mu, false, logn) {
                Some(challenge) => challenge,
                None => break Err(FalconError::InternalError),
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
            // Signatures have a fixed size; a candidate whose compressed
            // encoding does not fit is rejected, as in sign_core().
            let Some(encoded_s2) = comp_encode(&s2, falcon_signature_size(logn) - 41) else {
                continue;
            };
            let mut data = Vec::with_capacity(falcon_signature_size(logn));
            data.push(SIG_TYPE_STD | logn as u8);
            data.extend(nonce);
            data.extend(encoded_s2);
            if data.len() != falcon_signature_size(logn) {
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
    if signature.len() != falcon_signature_size(logn) || signature[0] != SIG_TYPE_STD | logn as u8 {
        return Err(FalconError::FormatError);
    }

    // Decoding also enforces the L-infinity bound on s2.
    let s2 = comp_decode(&signature[41..], logn).ok_or(FalconError::FormatError)?;

    let mu = domain.mu(&hashed_vrfy_key_inner(public_key), message)?;
    let challenge =
        hash_to_point(&signature[1..41], &mu, false, logn).ok_or(FalconError::InternalError)?;
    if verify_raw(&challenge, &s2, &public, logn) {
        Ok(())
    } else {
        Err(FalconError::BadSignature)
    }
}

/// `SHAKE256(vrfy_key)[0..64]`, the hashed verifying key bound into mu.
///
/// This is `fndsa_hashed_vrfykey_from_vrfykey()`.
pub fn hashed_vrfy_key(public_key: &[u8]) -> [u8; MU_SIZE] {
    hashed_vrfy_key_inner(public_key)
}

/// Compute the 64-byte message representative mu.
///
/// This is `fndsa_compute_mu()`: `hashed_vrfy_key` comes from
/// [`hashed_vrfy_key`] (or from the last 64 bytes of a signing key), and
/// `message` is the raw message or the pre-hash value, depending on
/// `domain`. [`DomainSeparation::ExternalMu`] is not accepted here.
pub fn compute_mu(
    hashed_vrfy_key: &[u8; MU_SIZE],
    message: &[u8],
    domain: &DomainSeparation<'_>,
) -> Result<[u8; MU_SIZE], FalconError> {
    if matches!(domain, DomainSeparation::ExternalMu) {
        return Err(FalconError::BadArgument);
    }
    domain.mu(hashed_vrfy_key, message)
}

/// Derive the 48-byte seed consumed by deterministic key generation.
pub fn derive_keygen_seed(seed_material: &[u8]) -> [u8; KEYGEN_SEED_LEN] {
    derive_keygen_seed_inner(seed_material)
}

/// Size of an encoded signing key, i.e. `FNDSA_SIGN_KEY_SIZE()`.
///
/// This includes the trailing 64-byte hashed verifying key.
pub const fn falcon_private_key_size(logn: u32) -> usize {
    if logn < 1 || logn > 10 {
        return 0;
    }
    let encoded = if logn <= 3 {
        3usize << logn
    } else {
        (10usize - (logn as usize >> 1)) << (logn - 2)
    };
    encoded + (1usize << logn) + 1 + MU_SIZE
}

pub const fn falcon_public_key_size(logn: u32) -> usize {
    if logn < 1 || logn > 10 {
        return 0;
    }
    1 + bitpacked_len(1usize << logn, 14)
}

/// Size of a signature, i.e. `FNDSA_SIGNATURE_SIZE()`.
///
/// FN-DSA signatures have a fixed size: the compressed `s2` area is
/// zero-padded to fill it.
pub const fn falcon_signature_size(logn: u32) -> usize {
    if logn < 2 || logn > 10 {
        return 0;
    }
    let shift = 10 - logn;
    44 + 3 * (256usize >> shift)
        + 2 * (128usize >> shift)
        + 3 * (64usize >> shift)
        + 2 * (16usize >> shift)
        - 2 * (2usize >> shift)
        - 8 * (1usize >> shift)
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
    // The remainder is the hashed verifying key; its value is checked
    // against the derived verifying key by the callers.
    if trailing.len() != MU_SIZE {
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

        // The signing key ends with SHAKE256(verifying key), as in
        // FNDSA_SIGN_KEY_SIZE/fndsa_hashed_vrfykey_from_signkey().
        assert_eq!(
            first.hashed_vrfy_key().as_slice(),
            super::hashed_vrfy_key(first.public_key())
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
    fn deterministic_falcon_512_signing_verifies_and_binds_message_and_domain() {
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
        assert_eq!(first.to_bytes().len(), 666);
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
    fn deterministic_falcon_1024_signing_verifies() {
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

        assert_eq!(signature.to_bytes().len(), 1_280);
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
        private.extend([0u8; 64]);

        assert_eq!(private.len(), falcon_private_key_size(logn));
        assert_eq!(
            EncodedKeypair::from_private_key(&private).unwrap_err(),
            FalconError::FormatError
        );
    }

    /// Interoperability vector: a signing key produced by an independent
    /// FN-DSA implementation for `logn = 9` and the seed `"vec1"`.
    fn external_signing_key() -> Vec<u8> {
        decode_hex(concat!(
            "59ff0e2c77f0fbbd700884010447e007c04008bfe0fb455008407000032f14bcbff3bf91034110003b910b44f0ffffffe301e10b4901f4fe3e04bf7ffc7ab00b",
            "c81fe8400fe000f1137e4f187cd0e787ef130221043d21fcbb120c423efcff0f04fd60003bbff780c0f3407e0c7d30fcc5401004cf1f43300481cdeb7ebfff02",
            "70f804ffffc12ff8828f03f3a00c81f0ffbd101482701fffae07bc01f882eeff3fb10777dff3820ff841f1ff7c11f0802214cc0e14ba7e10ff3f04c2cf07bf11",
            "1c4230f88022f0b920fc811ffc4401ec027004bb3f00feef1701b10b010000414100875ffcfcffeb41010cffdf0bc030104a00f001f007c14ff8c43f0c03fe0b",
            "be3fec0442f804e10f023000c31f0c00e1f70310ecc660f080f10bbd40143e010084e1f77f80087ee00f75f00bc61fe484ffffbee0077ebfeb8160e4045008c3",
            "e0f300c003fb42083f6f04c2c0133c4fec000f003ad0e300e1ff0640ccf93e043f201c4410f4befff7c11f0c7e010004c0134531f8beb003c71fecb8f0fb8330",
            "18fac00fc0c10b0221f0411008bd61fb84c01b8560fc84eeff039f04c170183da0fb011ff00120fc3f11f4c1defbbff1fb4640fc829013838e04026ff4c2700c",
            "7e0000feef137612fc42500cbcb103befdff819004890f1c0510043effff8331f8c61f0001defbc33f00bcae1bc051f44491f4fb4ed83f61078220f4fefe07c4",
            "3114451f00baa0ff00bf13fbe00b80f0e3ba1f04bf2f0c7c0100c4201c7eef0f40c00fc0ae04011008820000ff1fe4fb2f2079a00f453f04840008825100042e",
            "28fe81e38170e88521fc43e0ebf4f0f7c2ff0f802e003da1f7bfd0f7021200c510e4464004c3010c79b0f77dbf0388f0ffbcef03c12014bf4efc3f5208bab0ff",
            "f650f886100c46cffb41f0ff07bf0fc25010bf9ee782df0fc090073fd0ff3e110c813ff4c0200cc51e0c7cef03c12e00821f007f40188340f4834028c3c10b81",
            "eff7c1cf073a9003fa00f8fbc0fb838e0fc09f2ffd7f04bfcf084070fcc7ef0f7df20b3de10bbec1ebb84dfcff0f0c0060f040300801cf037d21080190eb8631",
            "eccd1928ecd303ee0cfcdfde33effa21e524f0df0500221b18eae6ed08291d49fdf40a29fef1deea10ec06f8d4ccecfffdf6f82c27fd06132ffefbe6100bfe13",
            "d62ffef816ef05ff25ee2ef9de10140afbf5131e040b27d00afd26f502f7fa0606d2d63bfa141ef1281608f90e131c230cfee80eeedd2118f911060af2f9e9db",
            "0617f6fae7e8f2f5e9f60317321d1407072605e503fc1dea06dcd81807eb471f021de3bbfcf80421190012e6f20cf31cf7141c170325f8020deb180a16ff0b04",
            "0b051742fa3410e4e5e012f706f10dfcff06ae2f0af70f1a1b1116e6120dd6dc0438f90ceafc0b050a0d2b0015f8e7bfddfe02170313d80c20e90e33fce011f3",
            "0207f3e8fedffaed160202192720320ad01013e8181de008e9f8191703e50213f1fb11fed61a0c0df6e9f40d00e6fb170d22ce181c0b0be6e522110e0b141bf2",
            "0afceef702000d02facc1fd1fa0915e81abbd81fe528da53f7350ccbe3dcfbef1b01e3fbf613d700f112eb1905f6f2e7f4df0127fb0df1e9d50ae6f4feea0703",
            "f7e017c1fe35f81b3dee1908210afc1af034da0fff11f71df2e741dfd9fcdf1f38eef4010efb07ebe9010eed0518150d1400011bf806d30af71a05e92f05150d",
            "21defd16ccf0dde8d8f9dbe9d4f1fedd1e0e11edea43dddff70cfcf5e00e21001a1021fcfcee0c01f101fff10cf0e5eff513fce5fc1ad906db0c0a131df9f0eb",
            "fe61ca16274f55ee444b830ce1f9b59fefefc88fa5e70a9c20328e57438521f7abbf860a74e1df15859e39670b8dc4137c3c7610e54580d05a656e3ace7e4adb",
            "eb",
        ))
    }

    /// The matching verifying key, as that implementation encodes it.
    fn external_verifying_key() -> Vec<u8> {
        decode_hex(concat!(
            "0989d93fe7b469a98d8c49b95f4440bcce426bfcc00d9fc3fa5116f9327bea595b5a7a2dd4e04f0a3cee0ffb97d87399748226a11691317a333893a1c925b880",
            "00115b918d0c56880ce63921dcbdd3c55d141a9a4b4464d4393a017dcf2b4ce089194afea99b426e7694f80bba467e961fd0adf47aa5e2687a059315b13e80e3",
            "4278a5818222030de343b0648b439e0104dc943008a885e35ac9042e2c8ae1c2e407388c99a47b7e75c3a85de15909598206a7c92b9c10a2e895453bc47f0a59",
            "513bee4e1379c5a46b92e27f90626921038914ade25f25fdec7a4e51afd5e4e0985f5a13657a211efb2385160aa10cd45d0fe0087c78a96ce6e5c6c27123027e",
            "dbb85606cf6931043be9a728e97f78af1d4150d655d45d152658d0b1b13d0c58318db3ba01e1afdfc52ea473027287836075e822495386f20815c96df8e21a4a",
            "f6ed94ce063cc0d69846fc1c28abc21050722c7d42224c3a8eac4f8379fc43d96e7f4b1e528eced4d7c66e846d9d9f5fa1a784b1e8c3afd455f077f127f37025",
            "fa5b71610046724d23dccb5ffb2dbd519d4a11d983e53b86d3cc1b05222fd8600a5593504798220688413c6ef9c9d3699a85a46c413ab867a561776898682aa9",
            "925ce7d084ac6c0ff254e5c27eac11d09077823f5e92dc8807d93c6e18f6ab50b65f9d6a559c2fa986a185b1a01445d84563884312825b5a1087e03dd192125c",
            "3093dd8944162aae6a19fa76201d8c5fd278456c79bf98a151e9ae772364914473d52907dc5c930c52899f15be2559cc6b3e1f699851014cb95363cb9bd04fb2",
            "1d70c36f3576ba6f622b6efe178de78129544e2ed607e709b9096487e13358602e1e048acd06393697669249d23d3636b4007af1828c0694d14a4a9f646cac0f",
            "0139d4f462a905862091f27c9c490b18404cab3525fcf9e6c58ed252e4070665674fdf9662a42920c96006e1a23a073cddefe819884a5f25762b80118c5f64bd",
            "066e7cb57b45a8439b945d07109b84b7618e11147123d28d4a7c42e22117544143a8e2c715d8380c98b6b3b5d82a83e5d639d7453747a74a9af1881a7a2895b9",
            "3d65188484687716f2736a8ebf52bd0994f7de17b9d7428d19a71d0998802fb0cb1aa42b0c6c761d0d90ace603fbec1faa545c1c0649535506fcb6c461b80907",
            "7a1f0e0efda0a09e2f52087cd4e010a3e9a314d37a86008751cca217c6215119762b3b68940e588b487f15599d985ec25d383ac0995239711d8943e7548665f4",
            "59",
        ))
    }

    #[test]
    fn imports_an_external_signing_key_and_derives_its_verifying_key() {
        let private_key = external_signing_key();
        let keypair = EncodedKeypair::from_private_key(&private_key).unwrap();
        assert_eq!(keypair.private_key(), private_key);
        assert_eq!(keypair.public_key(), external_verifying_key());
        assert!(EncodedKeypair::from_keys(&private_key, keypair.public_key()).is_ok());
    }

    #[test]
    fn verifies_an_external_signature() {
        // fndsa_sign_seeded() over the message below, with context
        // "unit-vector" and no pre-hashing.
        let signature = decode_hex(concat!(
            "39f706e2c1ea470e1dc4c23dc18b1107b7a359e8714ba8008c25022d359d1a5e8a3e429cc8b4ebf0c8d054167d4ebbb142b22117098bbbd5812518b32bec023b",
            "8f90f1857765f2dc50fc88413b56ac1d2a7120cadf2c51fa81c447fd6c6838bd1fd83df02bd1c28d71c224f4343e457981a975f4890ff23051581d3892a38573",
            "5d84e7af96f21d32e9985d1a66fcd341c9f4bb7e0f1f3d27bc5c0776efddde22310524cce2f66197afbecc266ebb605502b9ff76ea85515a0f51e8dd7d2337b3",
            "4de76c8d160fdbf0591db903ee7db88242c702d9239185b9457074d906bbfcb5626210497e0b3bd9129aed2e6619b997ad09e084a05434b55432e19b48ebe714",
            "cdfbe7495b83311113dcd9e67518f27d9aa5c0a7290e0c4511d5fe591b30a4005315bc10e0817e817877d0727e15d47c576b017874c6b78b9b6fc0813a292ec8",
            "e3af5999dfa6fa76812f245b26932787483a68a70aefad96e046b5e0b50b86714127a69d2eafe9ba551f7c2ff1957637829360d14fa707ed41146f72b5957277",
            "5ba2e4f0a917a55e6df7e79be4db23841492549acefeacfcad66eacb2b53d110e34a1c60fa860f22547d481053aa60998e3f4823be0b1fd4f7cc54ebdcaafce7",
            "c812ffdb2530fa68530bbe883bc2245f9315a4739acdc9e34712328bcec6b9b60999227c1bac4aab0c1b1efa43411b58c40a36a526ea92ccc72ede9c9589320b",
            "f77628d8b980063cf45ace51c247f2663215fe956114a3377148e5463bfe65691f58eebcb33c6f7d96bad9dcbaf1305c390d12adee317981202b83b6d3a5f482",
            "516eac3235a1eb3379a28034fcaf39c286e37b5926a43f7186b781c2b2e85e9a8426a414acac635677527203e7f3999525d1278f34e1cfa60733d4315706d55c",
            "9e1335894fd58c2e20eddc2fb811000000000000000000000000",
        ));
        let public_key = external_verifying_key();
        // The literal below is the exact byte string this vector was signed
        // over, so it is fixed test data rather than a description.
        let message = b"FN-DSA C reference unit-test vector";
        let domain = DomainSeparation::Context(b"unit-vector");

        assert_eq!(
            signature.len(),
            super::falcon_signature_size(FALCON_512_LOGN)
        );
        verify(&signature, &public_key, message, &domain).unwrap();

        // Bound to the message, to the context and to every signature bit.
        assert_eq!(
            verify(&signature, &public_key, b"other message", &domain).unwrap_err(),
            FalconError::BadSignature
        );
        assert_eq!(
            verify(
                &signature,
                &public_key,
                message,
                &DomainSeparation::Context(b"other-vector")
            )
            .unwrap_err(),
            FalconError::BadSignature
        );
        let mut tampered = signature.clone();
        tampered[300] ^= 0x01;
        assert!(verify(&tampered, &public_key, message, &domain).is_err());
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
