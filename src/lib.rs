#![cfg_attr(not(feature = "std"), no_std)]

//! Educational `no_std` FN-DSA implementation.
//!
//! The crate exposes the FN-DSA API from [`fndsa`]. Its first-party core
//! implements SHAKE256 hashing, the FN-DSA codecs, deterministic key
//! generation, public-key derivation, verification, and signing. The wire
//! formats follow the FN-DSA draft, so keys and signatures interoperate with
//! other conforming implementations. Shared implementation-only primitives
//! live under `common`.

extern crate alloc;

pub mod fndsa;

pub(crate) mod common;

pub use fndsa::{
    ArithmeticBackend, DomainSeparation, EncodedKeypair, FALCON_512_LOGN, FALCON_1024_LOGN,
    FalconError, FnDsaSignature, KEYGEN_SEED_LEN, MU_SIZE, NONCE_LEN, PreHashAlgorithm,
    SUPPORTED_LOGN, compute_mu, derive_keygen_seed, falcon_private_key_size,
    falcon_public_key_size, falcon_signature_size, hashed_vrfy_key, verify,
};
