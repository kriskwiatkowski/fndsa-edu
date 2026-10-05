//! Differential and interoperability coverage for the in-tree C reference.
//!
//! Run explicitly with:
//! `cargo test --test falcon_fixed_interop -- --ignored`
//!
//! It is ignored because it builds a disposable copy of `../falconFixed`
//! with `make` and `clang`; normal `cargo test` must not require a C toolchain.

use std::{
    collections::BTreeMap,
    env, fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

use rust_keygen::{
    ArithmeticBackend, DomainSeparation, EncodedKeypair, FALCON_512_LOGN, FALCON_1024_LOGN,
    FalconError, derive_keygen_seed, verify,
};

const MESSAGE: &[u8] = b"rust-keygen C differential message v1";

struct Workspace {
    path: PathBuf,
}

impl Workspace {
    fn new(label: &str) -> Self {
        let tests = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests");
        for suffix in 0..100 {
            let path = tests.join(format!(
                ".falcon-fixed-interop-{}-{label}-{suffix}",
                std::process::id()
            ));
            match fs::create_dir(&path) {
                Ok(()) => return Self { path },
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => panic!("could not create {}: {error}", path.display()),
            }
        }
        panic!("could not allocate a disposable C interop workspace");
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[derive(Debug, Eq, PartialEq)]
struct CVector {
    private_key: Vec<u8>,
    public_key: Vec<u8>,
    fips_signature: Vec<u8>,
    legacy_signature: Vec<u8>,
}

struct CReference {
    _workspace: Workspace,
    harness: PathBuf,
}

impl CReference {
    fn build(label: &str, fpr_mode: u8, reference_keygen: bool) -> Self {
        require_command("make");
        require_command("clang");

        let workspace = Workspace::new(label);
        let source_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("rust-keygen must have a repository parent")
            .join("falconFixed");
        assert!(
            source_root.join("Makefile").is_file(),
            "missing in-tree C reference at {}",
            source_root.display()
        );

        let reference = workspace.path.join("falconFixed");
        copy_reference_tree(&source_root, &reference);
        configure_reference_for_fpr_mode(&reference);
        let mut cflags = format!("-DFALCON_FPR_MODE={fpr_mode}");
        if reference_keygen {
            cflags.push_str(" -DTEST_REFERENCE");
        }
        let libraries = format!(
            "{} {} -lm",
            reference.join("ntrugen/src/libntrugen.a").display(),
            reference.join("keygen_ref/build/libkeygen.a").display(),
        );

        /*
         * `falconFixed/Makefile` uses $(PWD) for LIBS. Command::current_dir
         * alone does not update the inherited PWD, so set both explicitly.
         * The source is copied first so this never rebuilds user artifacts.
         */
        run_checked(
            Command::new("make")
                .current_dir(&reference)
                .env("PWD", &reference)
                .arg(format!("CFLAGS={cflags}"))
                .arg(format!("LIBS={libraries}"))
                .arg("build")
                .arg("build/test_falcon"),
            "build falconFixed reference",
        );

        let harness_source =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/falcon_fixed_interop.c");
        fs::copy(&harness_source, reference.join("interop_harness.c")).unwrap_or_else(|error| {
            panic!(
                "could not copy C harness {}: {error}",
                harness_source.display()
            )
        });
        let harness = reference.join("interop_harness");
        let object_dir = reference.join("build");
        let objects = [
            "codec.o",
            "common.o",
            "falcon.o",
            "fft.o",
            "fpr.o",
            "rng.o",
            "shake.o",
            "sign.o",
            "sign_ref.o",
            "vrfy.o",
        ];
        let mut compile = Command::new("clang");
        compile
            .current_dir(&reference)
            .arg("-Wall")
            .arg("-Wextra")
            .arg("-Wshadow")
            .arg("-Wundef")
            .arg("-O3")
            .arg(format!("-DFALCON_FPR_MODE={fpr_mode}"));
        if reference_keygen {
            compile.arg("-DTEST_REFERENCE");
        }
        compile.arg("-I.").arg("interop_harness.c");
        for object in objects {
            compile.arg(object_dir.join(object));
        }
        compile
            .arg(reference.join("ntrugen/src/libntrugen.a"))
            .arg(reference.join("keygen_ref/build/libkeygen.a"))
            .arg("-lm")
            .arg("-o")
            .arg(&harness);
        run_checked(&mut compile, "link C interop harness");

        Self {
            _workspace: workspace,
            harness,
        }
    }

    fn generate(&self, logn: u32, key_seed: &[u8; 48], sign_seed: &[u8; 48]) -> CVector {
        let output = run_checked(
            Command::new(&self.harness)
                .arg("generate")
                .arg(logn.to_string())
                .arg(hex(key_seed))
                .arg(hex(sign_seed)),
            "generate deterministic C vector",
        );
        let fields = parse_fields(&output.stdout);
        CVector {
            private_key: required_field(&fields, "PRIVATE"),
            public_key: required_field(&fields, "PUBLIC"),
            fips_signature: required_field(&fields, "FIPS_SIGNATURE"),
            legacy_signature: required_field(&fields, "LEGACY_SIGNATURE"),
        }
    }

    fn verify_fips(&self, public_key: &[u8], signature: &[u8]) {
        run_checked(
            Command::new(&self.harness)
                .arg("verify")
                .arg("fips")
                .arg(hex(public_key))
                .arg(hex(signature)),
            "verify Rust FN-DSA-domain signature in C",
        );
    }
}

#[test]
#[ignore = "requires make, clang, and ../falconFixed; run `cargo test --test falcon_fixed_interop -- --ignored`"]
fn c_reference_and_rust_interoperate_at_512_and_1024() {
    /*
     * Mode 0 with TEST_REFERENCE selects falconFixed/keygen_ref, which uses
     * the same deterministic f/g sampler as Rust's Standard backend. Its
     * public-key encoding must therefore match byte-for-byte.
     */
    let standard = CReference::build("standard", 0, true);
    for logn in [FALCON_512_LOGN, FALCON_1024_LOGN] {
        check_standard_case(&standard, logn);
    }
    drop(standard);

    /*
     * The normal fixed C build uses falcon_ntrugen_keygen(), while Rust's
     * FixedPoint backend has its own direct NTRU solver. Their valid keys
     * need not have identical bytes for the same SHAKE stream, so this
     * deliberately tests deterministic generation plus cross-verification,
     * not a false key-equality claim.
     */
    let fixed = CReference::build("fixed", 2, false);
    for logn in [FALCON_512_LOGN, FALCON_1024_LOGN] {
        check_fixed_case(&fixed, logn);
    }
}

fn check_standard_case(reference: &CReference, logn: u32) {
    let (key_material, signing_material) = test_material(logn, "standard");
    let key_seed = derive_keygen_seed(&key_material);
    let sign_seed = derive_keygen_seed(&signing_material);
    let first = reference.generate(logn, &key_seed, &sign_seed);
    let second = reference.generate(logn, &key_seed, &sign_seed);
    assert_eq!(
        first, second,
        "C mode 0/reference keygen and signing must be reproducible for logn={logn}"
    );

    let keypair = EncodedKeypair::generate_from_seed_with_backend(
        logn,
        &key_material,
        ArithmeticBackend::Standard,
    )
    .unwrap_or_else(|error| panic!("Rust Standard keygen failed for logn={logn}: {error:?}"));
    if keypair.private_key() != first.private_key {
        /*
         * NTRU solutions are not unique. C keygen_ref and the Rust direct
         * completion can encode distinct F polynomials for equal f/g, so a
         * private-key byte comparison would be a false requirement.
         */
        eprintln!(
            "logn={logn}: C mode 0 and Rust Standard selected distinct valid \
             NTRU completions; asserting the matching public key and signatures"
        );
    }
    assert_eq!(
        keypair.public_key(),
        first.public_key,
        "Rust Standard public key diverged from C mode 0 reference at logn={logn}"
    );
    check_cross_verification(
        reference,
        &keypair,
        &first,
        logn,
        ArithmeticBackend::Standard,
    );
}

fn check_fixed_case(reference: &CReference, logn: u32) {
    let (key_material, signing_material) = test_material(logn, "fixed");
    let key_seed = derive_keygen_seed(&key_material);
    let sign_seed = derive_keygen_seed(&signing_material);
    let first = reference.generate(logn, &key_seed, &sign_seed);
    let second = reference.generate(logn, &key_seed, &sign_seed);
    assert_eq!(
        first, second,
        "C mode 2/NTRUGEN keygen and signing must be reproducible for logn={logn}"
    );

    let keypair = EncodedKeypair::generate_from_seed_with_backend(
        logn,
        &key_material,
        ArithmeticBackend::FixedPoint,
    )
    .unwrap_or_else(|error| panic!("Rust FixedPoint keygen failed for logn={logn}: {error:?}"));
    if keypair.private_key() != first.private_key || keypair.public_key() != first.public_key {
        eprintln!(
            "logn={logn}: C mode 2 NTRUGEN and Rust FixedPoint produced distinct valid keys; \
             checking wire-format interoperability instead of asserting byte equality"
        );
    }
    check_cross_verification(
        reference,
        &keypair,
        &first,
        logn,
        ArithmeticBackend::FixedPoint,
    );
}

fn check_cross_verification(
    reference: &CReference,
    keypair: &EncodedKeypair,
    c_vector: &CVector,
    logn: u32,
    backend: ArithmeticBackend,
) {
    let domain = DomainSeparation::None;
    verify(
        &c_vector.fips_signature,
        &c_vector.public_key,
        MESSAGE,
        &domain,
    )
    .unwrap_or_else(|error| {
        panic!("Rust rejected C {backend:?} FIPS-domain signature for logn={logn}: {error:?}")
    });
    assert_eq!(
        verify(
            &c_vector.legacy_signature,
            &c_vector.public_key,
            MESSAGE,
            &domain,
        ),
        Err(FalconError::BadSignature),
        "Rust must not accept C falcon_sign_dyn()'s nonce||message domain for logn={logn}"
    );

    let signing_material = format!("Rust {backend:?} C interop signing seed, logn={logn}");
    let rust_signature = keypair
        .sign_deterministic(MESSAGE, signing_material.as_bytes(), &domain)
        .unwrap_or_else(|error| {
            panic!("Rust {backend:?} signing failed for logn={logn}: {error:?}")
        });
    reference.verify_fips(keypair.public_key(), rust_signature.to_bytes());
}

fn test_material(logn: u32, backend: &str) -> (Vec<u8>, Vec<u8>) {
    (
        format!("C/Rust {backend} deterministic key seed at logn={logn}").into_bytes(),
        format!("C/Rust {backend} deterministic signing seed at logn={logn}").into_bytes(),
    )
}

fn require_command(command: &str) {
    let output = Command::new(command).arg("--version").output();
    assert!(
        matches!(output, Ok(ref output) if output.status.success()),
        "C interop test requires `{command}`; it is explicitly ignored by default"
    );
}

fn copy_reference_tree(source: &Path, destination: &Path) {
    fs::create_dir_all(destination)
        .unwrap_or_else(|error| panic!("could not create {}: {error}", destination.display()));
    for entry in fs::read_dir(source)
        .unwrap_or_else(|error| panic!("could not read {}: {error}", source.display()))
    {
        let entry = entry.unwrap_or_else(|error| panic!("could not read C source entry: {error}"));
        let file_name = entry.file_name();
        let file_name = file_name.to_string_lossy();
        let path = entry.path();
        if path.is_dir() {
            if file_name == "build" {
                continue;
            }
            copy_reference_tree(&path, &destination.join(&*file_name));
        } else if !matches!(
            path.extension().and_then(|extension| extension.to_str()),
            Some("a" | "o" | "bak")
        ) && file_name != "a.out"
        {
            fs::copy(&path, destination.join(&*file_name))
                .unwrap_or_else(|error| panic!("could not copy {}: {error}", path.display()));
        }
    }
}

fn configure_reference_for_fpr_mode(reference: &Path) {
    /*
     * This tree's checked-in debug.h includes fpr.h before inner.h, while
     * fpr.h/fpr.c force FALCON_FXP to 1. Normalize only the disposable copy
     * so the requested -DFALCON_FPR_MODE controls both builds. The source
     * tree and its build artifacts are never edited.
     */
    let header = reference.join("fpr.h");
    let contents = fs::read_to_string(&header)
        .unwrap_or_else(|error| panic!("could not read {}: {error}", header.display()));
    let configured = contents.replacen(
        "#define FALCON_FXP 1",
        r#"#include "config.h"
#include <stdint.h>
#if FALCON_FPR_MODE == 0 && defined __SSE2_MATH__
#include <immintrin.h>
#endif
#ifndef TARGET_AVX2
#define TARGET_AVX2
#endif
#ifndef FALCON_PREFIX
#define FALCON_PREFIX falcon_inner
#endif
#define Zf(name) Zf_(FALCON_PREFIX, name)
#define Zf_(prefix, name) Zf__(prefix, name)
#define Zf__(prefix, name) prefix##_##name
#define FALCON_FPNATIVE FALCON_FPR_MODE == 0
#define FALCON_FPEMU FALCON_FPR_MODE == 1
#define FALCON_FXP FALCON_FPR_MODE == 2"#,
        1,
    );
    assert_ne!(
        configured, contents,
        "C reference copy no longer contains the expected forced FALCON_FXP header setting"
    );
    fs::write(&header, configured)
        .unwrap_or_else(|error| panic!("could not configure {}: {error}", header.display()));

    let implementation = reference.join("fpr.c");
    let contents = fs::read_to_string(&implementation)
        .unwrap_or_else(|error| panic!("could not read {}: {error}", implementation.display()));
    let configured = contents.replacen("#define FALCON_FXP 1\n", "", 1);
    assert_ne!(
        configured, contents,
        "C reference copy no longer contains the expected forced FALCON_FXP implementation setup"
    );
    fs::write(&implementation, configured).unwrap_or_else(|error| {
        panic!("could not configure {}: {error}", implementation.display())
    });
}

fn run_checked(command: &mut Command, description: &str) -> Output {
    let output = command
        .output()
        .unwrap_or_else(|error| panic!("could not {description}: {error}"));
    assert!(
        output.status.success(),
        "{description} failed with {}:\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    output
}

fn parse_fields(output: &[u8]) -> BTreeMap<String, Vec<u8>> {
    let output = std::str::from_utf8(output).expect("C harness emitted non-UTF-8 output");
    let mut fields = BTreeMap::new();
    for line in output.lines() {
        let (name, value) = line
            .split_once(' ')
            .unwrap_or_else(|| panic!("malformed C harness output line: {line:?}"));
        assert!(
            fields.insert(name.to_owned(), decode_hex(value)).is_none(),
            "duplicate C harness output field: {name}"
        );
    }
    fields
}

fn required_field(fields: &BTreeMap<String, Vec<u8>>, name: &str) -> Vec<u8> {
    fields
        .get(name)
        .unwrap_or_else(|| panic!("C harness omitted {name}"))
        .clone()
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut encoded = String::with_capacity(2 * bytes.len());
    for &byte in bytes {
        encoded.push(DIGITS[(byte >> 4) as usize] as char);
        encoded.push(DIGITS[(byte & 0x0F) as usize] as char);
    }
    encoded
}

fn decode_hex(text: &str) -> Vec<u8> {
    assert_eq!(
        text.len() % 2,
        0,
        "C harness emitted an odd-length hex string"
    );
    text.as_bytes()
        .chunks_exact(2)
        .map(|pair| {
            let high = hex_digit(pair[0]).expect("C harness emitted invalid hex");
            let low = hex_digit(pair[1]).expect("C harness emitted invalid hex");
            (high << 4) | low
        })
        .collect()
}

fn hex_digit(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}
