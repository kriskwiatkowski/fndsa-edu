// SPDX-License-Identifier: MIT

//! Signed Q64.64 arithmetic for the fixed FN-DSA backend.
//!
//! `falconFixed`'s `FALCON_FPR_MODE=2` stores a value in a signed 128-bit
//! two's-complement pair of 64-bit words. Rust has `i128`, so it expresses
//! that representation directly. Products are split into 64-bit terms: this
//! deliberately avoids relying on a non-existent 256-bit integer type.

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct Fxp(pub(crate) i128);

impl Fxp {
    pub(crate) const ZERO: Self = Self(0);
    pub(crate) const ONE: Self = Self(1i128 << 64);

    pub(crate) const fn from_raw(raw: i128) -> Self {
        Self(raw)
    }

    pub(crate) const fn from_i64(value: i64) -> Self {
        Self((value as i128) << 64)
    }

    pub(crate) const fn raw(self) -> i128 {
        self.0
    }

    pub(crate) fn add(self, other: Self) -> Self {
        Self(self.0.wrapping_add(other.0))
    }

    pub(crate) fn sub(self, other: Self) -> Self {
        Self(self.0.wrapping_sub(other.0))
    }

    pub(crate) fn neg(self) -> Self {
        Self(self.0.wrapping_neg())
    }

    pub(crate) fn shl(self, count: u32) -> Self {
        Self(self.0.wrapping_shl(count))
    }

    /// Divide by a power of two with the `fpr_div2e()` rounding rule.
    pub(crate) fn div_pow2(self, count: u32) -> Self {
        if count == 0 {
            return self;
        }
        if count >= 128 {
            return Self(if self.0 < 0 { -1 } else { 0 });
        }
        Self(self.0.wrapping_add(1i128 << (count - 1)) >> count)
    }

    pub(crate) fn half(self) -> Self {
        self.div_pow2(1)
    }

    /// Multiply two Q64.64 values, retaining the same low 128 bits as the C
    /// implementation. The decomposition is `(hi * 2^64 + lo)` for each
    /// operand, followed by a scale-down by 64 bits.
    pub(crate) fn mul(self, other: Self) -> Self {
        let bits_a = self.0 as u128;
        let bits_b = other.0 as u128;
        let ah = (bits_a >> 64) as u64 as i64;
        let al = bits_a as u64;
        let bh = (bits_b >> 64) as u64 as i64;
        let bl = bits_b as u64;

        let low = ((al as u128).wrapping_mul(bl as u128)) >> 64;
        let cross_a = (ah as i128).wrapping_mul(bl as i128) as u128;
        let cross_b = (bh as i128).wrapping_mul(al as i128) as u128;
        let high = ((ah as i128).wrapping_mul(bh as i128) as u128).wrapping_shl(64);
        Self(
            low.wrapping_add(cross_a)
                .wrapping_add(cross_b)
                .wrapping_add(high) as i128,
        )
    }

    pub(crate) fn sqr(self) -> Self {
        self.mul(self)
    }

    /// Q64.64 division using the bit-by-bit portable division from the
    /// fixed-point Falcon code. It computes `(numerator * 2^64) / divisor`
    /// without forming a 192-bit intermediate.
    pub(crate) fn div(self, divisor: Self) -> Option<Self> {
        let (x, sx) = unsigned_abs(self.0);
        let (y, sy) = unsigned_abs(divisor.0);
        if y == 0 {
            return None;
        }

        let mut quotient = 0u128;
        let mut remainder = x >> 63;
        for bit in (65..=127).rev() {
            let take = 1 ^ (remainder.wrapping_sub(y) >> 127);
            quotient |= take << bit;
            remainder = remainder.wrapping_sub(y & 0u128.wrapping_sub(take));
            remainder = remainder.wrapping_shl(1) | ((x >> (bit - 65)) & 1);
        }
        for bit in (0..=64).rev() {
            let take = 1 ^ (remainder.wrapping_sub(y) >> 127);
            quotient |= take << bit;
            remainder = remainder.wrapping_sub(y & 0u128.wrapping_sub(take));
            remainder = remainder.wrapping_shl(1);
        }
        let round = 1 ^ (remainder.wrapping_sub(y) >> 127);
        quotient = quotient.wrapping_add(round);
        if sx != sy {
            quotient = quotient.wrapping_neg();
        }
        Some(Self(quotient as i128))
    }

    pub(crate) fn floor(self) -> i64 {
        (self.0 >> 64) as i64
    }

    /// Falcon fixed-point rounding: ties are rounded towards positive
    /// infinity, exactly like `fpr_rint()` in the mode-2 implementation.
    pub(crate) fn rint(self) -> i64 {
        (self.0.wrapping_add(1i128 << 63) >> 64) as i64
    }

    pub(crate) fn is_negative(self) -> bool {
        self.0 < 0
    }

    pub(crate) fn max_zero(self) -> Self {
        if self.0 < 0 { Self::ZERO } else { self }
    }

    /// This is the reciprocal-square-root Newton iteration used by
    /// `falconFixed/fpr.c` in `FALCON_FPR_MODE=2`. Tree leaves are positive
    /// and close enough to the documented operating range for its 0.01 seed.
    pub(crate) fn sqrt_tree(self) -> Option<Self> {
        if self.0 < 0 {
            return None;
        }
        if self.0 == 0 {
            return Some(Self::ZERO);
        }
        let mut inverse = Self(0x028F_5C28_F5C2_8F5D);
        let three = Self::from_i64(3);
        for _ in 0..8 {
            inverse = inverse.mul(three.sub(self.mul(inverse.sqr())).half());
        }
        Some(inverse.mul(self))
    }
}

fn unsigned_abs(value: i128) -> (u128, u128) {
    let bits = value as u128;
    let sign = bits >> 127;
    ((bits ^ 0u128.wrapping_sub(sign)).wrapping_add(sign), sign)
}

#[cfg(test)]
mod tests {
    use super::Fxp;

    #[test]
    fn mode_two_constants_and_basic_arithmetic_match_the_c_representation() {
        // These encodings are from falconFixed/fpr.h's FALCON_FXP branch.
        assert_eq!(
            Fxp::ONE.raw() as u128,
            0x0000_0000_0000_0001_0000_0000_0000_0000
        );
        assert_eq!(
            Fxp::from_raw(1i128 << 63).raw() as u128,
            0x0000_0000_0000_0000_8000_0000_0000_0000
        );
        assert_eq!(
            Fxp::from_raw(0xB504_F333_F9DE_6485).raw() as u128,
            0x0000_0000_0000_0000_B504_F333_F9DE_6485
        );
        assert_eq!(Fxp::from_i64(-7).add(Fxp::from_i64(12)).rint(), 5);
        assert_eq!(Fxp::from_i64(-7).mul(Fxp::from_i64(12)).rint(), -84);
    }

    #[test]
    fn division_and_rounding_preserve_signed_q64_values() {
        let three_halves = Fxp::from_i64(3).div(Fxp::from_i64(2)).unwrap();
        assert_eq!(three_halves.raw(), 3i128 << 63);
        assert_eq!(three_halves.rint(), 2);
        assert_eq!(Fxp::from_raw(-(1i128 << 63)).floor(), -1);
    }
}
