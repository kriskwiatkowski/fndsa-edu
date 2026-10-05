//! FN-DSA signature scheme.
//!
//! This module owns the public FN-DSA API and re-exports it so callers may
//! use either `rust_keygen::fndsa::*` or the crate-root re-exports.

pub mod api;

pub use api::{
    ArithmeticBackend, DomainSeparation, EncodedKeypair, FALCON_512_LOGN, FALCON_1024_LOGN,
    FalconError, FnDsaSignature, KEYGEN_SEED_LEN, PreHashAlgorithm, SUPPORTED_LOGN,
    derive_keygen_seed, falcon_private_key_size, falcon_public_key_size, verify,
};
