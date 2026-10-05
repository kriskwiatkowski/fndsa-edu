// SPDX-License-Identifier: MIT

//! Floating-point primitives used only by the Falcon signing sampler.
//!
//! These operations correspond to the `fpr` abstraction used by
//! `falconFixed/fpr.c`.  The public-key and verification paths deliberately
//! remain integer-only.  The primitive operations use IEEE-754 binary64,
//! which Rust supports in `core`, and avoid a `std` or `libm` dependency.

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Fpr(pub(crate) f64);

impl Fpr {
    pub(crate) const ZERO: Self = Self(0.0);
    pub(crate) const ONE: Self = Self(1.0);

    pub(crate) fn from_i64(value: i64) -> Self {
        Self(value as f64)
    }

    pub(crate) fn add(self, other: Self) -> Self {
        Self(self.0 + other.0)
    }

    pub(crate) fn sub(self, other: Self) -> Self {
        Self(self.0 - other.0)
    }

    pub(crate) fn neg(self) -> Self {
        Self(-self.0)
    }

    pub(crate) fn half(self) -> Self {
        Self(self.0 * 0.5)
    }

    pub(crate) fn mul(self, other: Self) -> Self {
        Self(self.0 * other.0)
    }

    pub(crate) fn sqr(self) -> Self {
        Self(self.0 * self.0)
    }

    pub(crate) fn inv(self) -> Self {
        Self(1.0 / self.0)
    }

    /// Square root through Newton iteration, avoiding a `libm` dependency.
    ///
    /// Falcon only supplies finite, positive values. Starting from `x` (or
    /// one for sub-unit values) converges sufficiently for the 512/1024
    /// parameter sets and keeps this crate `no_std + alloc`.
    pub(crate) fn sqrt(self) -> Self {
        if self.0 == 0.0 {
            return Self::ZERO;
        }
        let mut estimate = if self.0 < 1.0 { 1.0 } else { self.0 };
        for _ in 0..20 {
            estimate = 0.5 * (estimate + self.0 / estimate);
        }
        Self(estimate)
    }

    pub(crate) fn floor(self) -> i64 {
        let truncated = self.0 as i64;
        truncated - i64::from(self.0 < truncated as f64)
    }

    /// Round to nearest with ties to even, matching the Falcon `fpr_rint`.
    pub(crate) fn rint(self) -> i64 {
        const TWO_52: f64 = 4_503_599_627_370_496.0;
        if self.0 >= 0.0 {
            ((self.0 + TWO_52) as i64) - (TWO_52 as i64)
        } else {
            ((self.0 - TWO_52) as i64) + (TWO_52 as i64)
        }
    }
}
