#![cfg_attr(not(feature = "std"), no_std)]

//! Educational `no_std` FN-DSA implementation.
//!
//! The crate exposes the FN-DSA API from [`fndsa`]. Its first-party core
//! implements SHAKE256 hashing, Falcon codecs, deterministic key generation,
//! public-key derivation, verification, and standard CT signing.
//! Shared implementation-only primitives live under `common`.

extern crate alloc;

pub mod fndsa;

pub(crate) mod common;

pub use fndsa::{
    ArithmeticBackend, DomainSeparation, EncodedKeypair, FALCON_512_LOGN, FALCON_1024_LOGN,
    FalconError, FnDsaSignature, KEYGEN_SEED_LEN, PreHashAlgorithm, SUPPORTED_LOGN,
    derive_keygen_seed, falcon_private_key_size, falcon_public_key_size, verify,
};
