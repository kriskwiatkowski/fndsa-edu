// SPDX-License-Identifier: MIT

//! Deterministic Falcon key generation.
//!
//! `(f, g)` are drawn from a discrete Gaussian seeded by SHAKE256. The NTRU
//! solver then runs a resultant recursion: reduce the input polynomials to
//! their resultants, solve the scalar Bezout equation, lift the solution, and
//! apply Babai reduction at every level. Big integers are local, base-`2^31`
//! values rather than a host bigint library, so the crate stays
//! `no_std + alloc`.

use alloc::vec::Vec;

use sha3::{
    Shake256, Shake256Reader,
    digest::{ExtendableOutput, Update, XofReader},
};

use super::{
    fixed_fft::{fft as fixed_fft, ifft as fixed_ifft},
    fxr::Fxr,
};

const Q: i64 = 12_289;
const LIMB_BITS: u32 = 31;
const LIMB_MASK: u64 = (1u64 << LIMB_BITS) - 1;

const GAUSS_1024_12289: [u64; 27] = [
    1_283_868_770_400_643_928,
    6_416_574_995_475_331_444,
    4_078_260_278_032_692_663,
    2_353_523_528_988_687_585,
    1_227_179_971_233_311_331,
    575_931_623_374_121_527,
    242_543_240_509_105_209,
    91_437_049_221_049_666,
    30_799_446_372_117_173,
    9_255_273_791_179_340,
    2_478_152_334_821_640,
    590_642_893_610_164,
    125_206_034_929_641,
    23_590_435_611_403,
    3_948_334_036_941,
    586_753_615_614,
    77_390_354_539,
    9_056_793_210,
    940_121_950,
    86_539_696,
    7_062_824,
    510_971,
    32_764,
    1_862,
    94,
    4,
    0,
];

/// SHAKE256 stream used by the reference key generator by default.
pub(crate) struct KeygenRng {
    reader: Shake256Reader,
}

impl KeygenRng {
    pub(crate) fn from_seed(seed: &[u8; 48]) -> Self {
        let mut shake = Shake256::default();
        shake.update(seed);
        Self {
            reader: shake.finalize_xof(),
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut bytes = [0u8; 8];
        self.reader.read(&mut bytes);
        u64::from_le_bytes(bytes)
    }
}

/// Sample `f` and `g` exactly as the reference key generator does before
/// its acceptance checks and NTRU solving.
#[cfg(test)]
pub(crate) fn sample_fg(seed: &[u8; 48], logn: u32) -> Option<(Vec<i8>, Vec<i8>)> {
    let mut rng = KeygenRng::from_seed(seed);
    sample_fg_from_rng(&mut rng, logn)
}

pub(crate) fn sample_fg_from_rng(rng: &mut KeygenRng, logn: u32) -> Option<(Vec<i8>, Vec<i8>)> {
    if !(1..=10).contains(&logn) {
        return None;
    }
    Some((sample_polynomial(rng, logn), sample_polynomial(rng, logn)))
}

fn sample_polynomial(rng: &mut KeygenRng, logn: u32) -> Vec<i8> {
    let n = 1usize << logn;
    let mut polynomial = Vec::with_capacity(n);
    let mut parity = 0u32;

    for index in 0..n {
        loop {
            let sample = sample_gaussian(rng, logn);
            if !(-127..=127).contains(&sample) {
                continue;
            }
            let sample_parity = (sample as u32) & 1;
            if index + 1 == n {
                if parity ^ sample_parity == 0 {
                    continue;
                }
            } else {
                parity ^= sample_parity;
            }
            polynomial.push(sample as i8);
            break;
        }
    }
    polynomial
}

fn sample_gaussian(rng: &mut KeygenRng, logn: u32) -> i32 {
    let mut value = 0i32;
    for _ in 0..(1usize << (10 - logn)) {
        let mut word = rng.next_u64();
        let negative = word >> 63;
        word &= !(1u64 << 63);
        let mut is_zero = u32::from(word < GAUSS_1024_12289[0]);

        let word = rng.next_u64() & !(1u64 << 63);
        let mut magnitude = 0u32;
        for (index, &threshold) in GAUSS_1024_12289.iter().enumerate().skip(1) {
            let reached = u32::from(word >= threshold);
            magnitude |= (index as u32) & (0u32.wrapping_sub(reached & (is_zero ^ 1)));
            is_zero |= reached;
        }

        value += if negative == 0 {
            magnitude as i32
        } else {
            -(magnitude as i32)
        };
    }
    value
}

/// Solve `f*G - g*F = q` and return the serializable `F` component.
///
/// The solver is variable-time because key generation processes fresh secret
/// randomness and discards failed candidates.  It is not used while handling
/// attacker-controlled inputs.
pub(crate) fn solve_ntru(f: &[i8], g: &[i8], logn: u32) -> Option<Vec<i8>> {
    let n = 1usize << logn;
    if !(1..=10).contains(&logn) || f.len() != n || g.len() != n {
        return None;
    }

    let mut fs = Vec::with_capacity(logn as usize + 1);
    let mut gs = Vec::with_capacity(logn as usize + 1);
    fs.push(f.iter().copied().map(Big::from_i8).collect::<Vec<_>>());
    gs.push(g.iter().copied().map(Big::from_i8).collect::<Vec<_>>());
    for depth in 0..logn as usize {
        fs.push(poly_resultant_step(&fs[depth]));
        gs.push(poly_resultant_step(&gs[depth]));
    }

    let deepest_f = fs.last()?.first()?.clone();
    let deepest_g = gs.last()?.first()?.clone();
    let (_, bezout_g) = binary_bezout(deepest_f.abs(), deepest_g.abs())?;
    let bezout_g = if deepest_g.negative {
        bezout_g.negated()
    } else {
        bezout_g
    };
    let mut big_f = alloc::vec![bezout_g.mul_small(-Q)];

    for depth in (0..logn as usize).rev() {
        big_f = lift_f(&gs[depth], &big_f);
        if !babai_reduce(&fs[depth], &mut big_f) {
            return None;
        }
    }

    big_f.iter().map(Big::to_i8).collect()
}

/// Fixed-point variant of the NTRU solver's Babai stage.
///
/// Resultant construction, Bézout lifting and coefficient bounds are exact
/// integer operations shared with the standard solver. The only approximate
/// operation is the Babai quotient; this entry point evaluates it through the
/// Q32.32 FFT, for the fixed-point Babai reduction.
pub(crate) fn solve_ntru_fixed(f: &[i8], g: &[i8], logn: u32) -> Option<Vec<i8>> {
    let n = 1usize << logn;
    if !(1..=10).contains(&logn) || f.len() != n || g.len() != n {
        return None;
    }

    let mut fs = Vec::with_capacity(logn as usize + 1);
    let mut gs = Vec::with_capacity(logn as usize + 1);
    fs.push(f.iter().copied().map(Big::from_i8).collect::<Vec<_>>());
    gs.push(g.iter().copied().map(Big::from_i8).collect::<Vec<_>>());
    for depth in 0..logn as usize {
        fs.push(poly_resultant_step(&fs[depth]));
        gs.push(poly_resultant_step(&gs[depth]));
    }

    let deepest_f = fs.last()?.first()?.clone();
    let deepest_g = gs.last()?.first()?.clone();
    let (_, bezout_g) = binary_bezout(deepest_f.abs(), deepest_g.abs())?;
    let bezout_g = if deepest_g.negative {
        bezout_g.negated()
    } else {
        bezout_g
    };
    let mut big_f = alloc::vec![bezout_g.mul_small(-Q)];

    for depth in (0..logn as usize).rev() {
        big_f = lift_f(&gs[depth], &big_f);
        if !babai_reduce_fixed(&fs[depth], &mut big_f) {
            return None;
        }
    }
    big_f.iter().map(Big::to_i8).collect()
}

/// Apply the Falcon key-generation norm checks before NTRU solving.
pub(crate) fn accepts_fg(f: &[i8], g: &[i8], logn: u32) -> bool {
    let n = 1usize << logn;
    if f.len() != n || g.len() != n {
        return false;
    }
    let norm = f
        .iter()
        .chain(g)
        .map(|&value| {
            let value = value as i32;
            value * value
        })
        .sum::<i32>();
    if norm >= 16_823 {
        return false;
    }

    let f = f.iter().copied().map(Big::from_i8).collect::<Vec<_>>();
    let g = g.iter().copied().map(Big::from_i8).collect::<Vec<_>>();
    let f_eval = negacyclic_dft(&f, 0);
    let g_eval = negacyclic_dft(&g, 0);
    let inverse_norm_sum =
        f_eval
            .into_iter()
            .zip(g_eval)
            .try_fold(0.0, |sum, (f_value, g_value)| {
                let denominator = f_value.re * f_value.re
                    + f_value.im * f_value.im
                    + g_value.re * g_value.re
                    + g_value.im * g_value.im;
                (denominator > 0.0).then_some(sum + (Q as f64 * Q as f64) / denominator)
            });
    inverse_norm_sum.is_some_and(|sum| sum / (n as f64) < 16_822.4121)
}

/// A signed base-2^31 integer.  The magnitude is little-endian and canonical.
#[derive(Clone, Debug, Eq, PartialEq)]
struct Big {
    negative: bool,
    limbs: Vec<u32>,
}

impl Big {
    fn zero() -> Self {
        Self {
            negative: false,
            limbs: Vec::new(),
        }
    }

    fn one() -> Self {
        Self {
            negative: false,
            limbs: alloc::vec![1],
        }
    }

    fn from_i8(value: i8) -> Self {
        Self::from_i64(value as i64)
    }

    fn from_i64(value: i64) -> Self {
        if value == 0 {
            return Self::zero();
        }
        let negative = value < 0;
        let mut magnitude = value.unsigned_abs();
        let mut limbs = Vec::new();
        while magnitude != 0 {
            limbs.push((magnitude & LIMB_MASK) as u32);
            magnitude >>= LIMB_BITS;
        }
        Self { negative, limbs }
    }

    fn from_u64_shift(value: u64, shift: u32, negative: bool) -> Self {
        if value == 0 {
            return Self::zero();
        }
        let mut limbs = Vec::with_capacity((shift / LIMB_BITS + 3) as usize);
        limbs.resize((shift / LIMB_BITS) as usize, 0);
        let bit_shift = shift % LIMB_BITS;
        let mut carry = 0u64;
        let mut source = value;
        while source != 0 {
            let word = (source & LIMB_MASK) << bit_shift | carry;
            limbs.push((word & LIMB_MASK) as u32);
            carry = word >> LIMB_BITS;
            source >>= LIMB_BITS;
        }
        if carry != 0 {
            limbs.push(carry as u32);
        }
        let mut result = Self { negative, limbs };
        result.normalize();
        result
    }

    fn from_scaled_f64(value: f64, scale: i32) -> Self {
        if !value.is_finite() || value == 0.0 {
            return Self::zero();
        }
        let bits = value.to_bits();
        let negative = bits >> 63 != 0;
        let exponent = ((bits >> 52) & 0x7FF) as i32;
        if exponent == 0 {
            return Self::zero();
        }
        let mantissa = (bits & ((1u64 << 52) - 1)) | (1u64 << 52);
        let shift = exponent - 1023 - 52 + scale;
        if shift >= 0 {
            return Self::from_u64_shift(mantissa, shift as u32, negative);
        }

        let right = (-shift) as u32;
        if right >= 64 {
            return Self::zero();
        }
        let mut rounded = mantissa >> right;
        if right != 0 && ((mantissa >> (right - 1)) & 1) != 0 {
            rounded += 1;
        }
        Self::from_u64_shift(rounded, 0, negative)
    }

    fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    fn is_even(&self) -> bool {
        self.limbs.first().is_none_or(|word| word & 1 == 0)
    }

    fn abs(&self) -> Self {
        let mut value = self.clone();
        value.negative = false;
        value
    }

    fn negated(&self) -> Self {
        let mut value = self.clone();
        if !value.is_zero() {
            value.negative = !value.negative;
        }
        value
    }

    fn normalize(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
        if self.limbs.is_empty() {
            self.negative = false;
        }
    }

    fn bit_len(&self) -> u32 {
        self.limbs.last().map_or(0, |word| {
            ((self.limbs.len() - 1) as u32 * LIMB_BITS) + (u32::BITS - word.leading_zeros())
        })
    }

    fn cmp_abs(&self, other: &Self) -> core::cmp::Ordering {
        self.limbs
            .len()
            .cmp(&other.limbs.len())
            .then_with(|| self.limbs.iter().rev().cmp(other.limbs.iter().rev()))
    }

    fn add_abs(&self, other: &Self) -> Self {
        let len = self.limbs.len().max(other.limbs.len());
        let mut limbs = Vec::with_capacity(len + 1);
        let mut carry = 0u64;
        for index in 0..len {
            let left = self.limbs.get(index).copied().unwrap_or(0) as u64;
            let right = other.limbs.get(index).copied().unwrap_or(0) as u64;
            let value = left + right + carry;
            limbs.push((value & LIMB_MASK) as u32);
            carry = value >> LIMB_BITS;
        }
        if carry != 0 {
            limbs.push(carry as u32);
        }
        Self {
            negative: false,
            limbs,
        }
    }

    /// Absolute subtraction, requiring `self >= other`.
    fn sub_abs(&self, other: &Self) -> Self {
        debug_assert!(self.cmp_abs(other).is_ge());
        let mut limbs = Vec::with_capacity(self.limbs.len());
        let mut borrow = 0i64;
        for index in 0..self.limbs.len() {
            let mut value = self.limbs[index] as i64
                - other.limbs.get(index).copied().unwrap_or(0) as i64
                - borrow;
            if value < 0 {
                value += 1i64 << LIMB_BITS;
                borrow = 1;
            } else {
                borrow = 0;
            }
            limbs.push(value as u32);
        }
        let mut result = Self {
            negative: false,
            limbs,
        };
        result.normalize();
        result
    }

    fn add(&self, other: &Self) -> Self {
        if self.negative == other.negative {
            let mut result = self.add_abs(other);
            result.negative = self.negative;
            result
        } else {
            match self.cmp_abs(other) {
                core::cmp::Ordering::Equal => Self::zero(),
                core::cmp::Ordering::Greater => {
                    let mut result = self.sub_abs(other);
                    result.negative = self.negative;
                    result
                }
                core::cmp::Ordering::Less => {
                    let mut result = other.sub_abs(self);
                    result.negative = other.negative;
                    result
                }
            }
        }
    }

    fn sub(&self, other: &Self) -> Self {
        self.add(&other.negated())
    }

    fn mul(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::zero();
        }
        let mut limbs = alloc::vec![0u32; self.limbs.len() + other.limbs.len() + 1];
        for (left_index, &left) in self.limbs.iter().enumerate() {
            let mut carry = 0u64;
            for (right_index, &right) in other.limbs.iter().enumerate() {
                let index = left_index + right_index;
                let value = limbs[index] as u64 + left as u64 * right as u64 + carry;
                limbs[index] = (value & LIMB_MASK) as u32;
                carry = value >> LIMB_BITS;
            }
            let mut index = left_index + other.limbs.len();
            while carry != 0 {
                let value = limbs[index] as u64 + carry;
                limbs[index] = (value & LIMB_MASK) as u32;
                carry = value >> LIMB_BITS;
                index += 1;
            }
        }
        let mut result = Self {
            negative: self.negative ^ other.negative,
            limbs,
        };
        result.normalize();
        result
    }

    fn mul_small(&self, value: i64) -> Self {
        if value == 0 || self.is_zero() {
            return Self::zero();
        }
        let multiplier = value.unsigned_abs();
        let mut limbs = Vec::with_capacity(self.limbs.len() + 2);
        let mut carry = 0u64;
        for &word in &self.limbs {
            let product = word as u64 * multiplier + carry;
            limbs.push((product & LIMB_MASK) as u32);
            carry = product >> LIMB_BITS;
        }
        while carry != 0 {
            limbs.push((carry & LIMB_MASK) as u32);
            carry >>= LIMB_BITS;
        }
        let mut result = Self {
            negative: self.negative ^ (value < 0),
            limbs,
        };
        result.normalize();
        result
    }

    fn shr1(&mut self) {
        debug_assert!(self.is_even());
        let mut carry = 0u32;
        for word in self.limbs.iter_mut().rev() {
            let next_carry = *word & 1;
            *word = (*word >> 1) | (carry << (LIMB_BITS - 1));
            carry = next_carry;
        }
        self.normalize();
    }

    fn to_i8(&self) -> Option<i8> {
        if self.bit_len() > 8 {
            return None;
        }
        let value = self.limbs.first().copied().unwrap_or(0) as i16;
        let value = if self.negative { -value } else { value };
        (-127..=127).contains(&value).then_some(value as i8)
    }

    fn to_f64_scaled(&self, scale: i32) -> f64 {
        if self.is_zero() {
            return 0.0;
        }
        let take = self.limbs.len().min(3);
        let start = self.limbs.len() - take;
        let mut value = 0.0;
        for &word in self.limbs[start..].iter().rev() {
            value = value * (1u64 << LIMB_BITS) as f64 + word as f64;
        }
        let exponent = start as i32 * LIMB_BITS as i32 - scale;
        let factor = if (-1022..=1023).contains(&exponent) {
            f64::from_bits(((exponent + 1023) as u64) << 52)
        } else if exponent < -1022 {
            0.0
        } else {
            f64::INFINITY
        };
        if self.negative {
            -(value * factor)
        } else {
            value * factor
        }
    }

    /// Return a Q32.32 approximation of `self / 2^scale`, using the high
    /// limbs only. The fixed Babai transform needs a bounded mantissa, not a
    /// host floating-point conversion.
    fn to_fxr_scaled(&self, scale: i32) -> Fxr {
        if self.is_zero() {
            return Fxr::ZERO;
        }
        // The raw Q32.32 pattern is `self * 2^32 / 2^scale`.
        let shift = scale - 32;
        let magnitude = if shift >= 0 {
            self.shr_to_u64(shift as u32)
        } else if -shift < 64 {
            self.shr_to_u64(0) << (-shift as u32)
        } else {
            0
        };
        Fxr::from_scaled32(if self.negative {
            magnitude.wrapping_neg()
        } else {
            magnitude
        })
    }

    /// Convert a Q32.32 value times `2^scale` into an integer, rounding the
    /// discarded fractional bits to nearest.
    fn from_fxr_scaled(value: Fxr, scale: i32) -> Self {
        let raw = value.to_bits() as i64;
        if raw == 0 {
            return Self::zero();
        }
        let negative = raw < 0;
        let magnitude = u128::from(raw.unsigned_abs());
        let exponent = scale - 32;
        if exponent >= 0 {
            return Self::from_u128_shift(magnitude, exponent as u32, negative);
        }
        let shift = (-exponent) as u32;
        let magnitude = if shift >= 128 {
            0
        } else {
            let rounded = magnitude >> shift;
            rounded.wrapping_add(u128::from(
                shift != 0 && ((magnitude >> (shift - 1)) & 1) != 0,
            ))
        };
        Self::from_u128_shift(magnitude, 0, negative)
    }

    fn from_u128_shift(value: u128, shift: u32, negative: bool) -> Self {
        if value == 0 {
            return Self::zero();
        }
        let word_shift = (shift / LIMB_BITS) as usize;
        let bit_shift = shift % LIMB_BITS;
        let mut limbs = alloc::vec![0u32; word_shift];
        let mut source = value;
        let mut carry = 0u64;
        while source != 0 {
            let word = ((source & LIMB_MASK as u128) as u64) << bit_shift | carry;
            limbs.push((word & LIMB_MASK) as u32);
            carry = word >> LIMB_BITS;
            source >>= LIMB_BITS;
        }
        while carry != 0 {
            limbs.push((carry & LIMB_MASK) as u32);
            carry >>= LIMB_BITS;
        }
        let mut result = Self { negative, limbs };
        result.normalize();
        result
    }

    fn shr_to_u64(&self, shift: u32) -> u64 {
        let limb_index = (shift / LIMB_BITS) as usize;
        let bit_index = shift % LIMB_BITS;
        let mut window = 0u128;
        for index in 0..5 {
            if let Some(&limb) = self.limbs.get(limb_index + index) {
                window |= (limb as u128) << (index * LIMB_BITS as usize);
            }
        }
        (window >> bit_index) as u64
    }
}

/// Return `x,y` such that `a*x + b*y = 1` for positive, odd `a,b`.
fn binary_bezout(a: Big, b: Big) -> Option<(Big, Big)> {
    if a.is_zero() || b.is_zero() || a.is_even() || b.is_even() {
        return None;
    }
    let mut u = a.clone();
    let mut v = b.clone();
    let mut aa = Big::one();
    let mut ab = Big::zero();
    let mut ba = Big::zero();
    let mut bb = Big::one();

    while !u.is_zero() {
        while u.is_even() {
            u.shr1();
            if aa.is_even() && ab.is_even() {
                aa.shr1();
                ab.shr1();
            } else {
                aa = aa.add(&b);
                aa.shr1();
                ab = ab.sub(&a);
                ab.shr1();
            }
        }
        while v.is_even() {
            v.shr1();
            if ba.is_even() && bb.is_even() {
                ba.shr1();
                bb.shr1();
            } else {
                ba = ba.add(&b);
                ba.shr1();
                bb = bb.sub(&a);
                bb.shr1();
            }
        }
        if u.cmp_abs(&v).is_ge() {
            u = u.sub_abs(&v);
            aa = aa.sub(&ba);
            ab = ab.sub(&bb);
        } else {
            v = v.sub_abs(&u);
            ba = ba.sub(&aa);
            bb = bb.sub(&ab);
        }
    }
    (v == Big::one()).then_some((ba, bb))
}

/// Compute `f(x) * f(-x)` as a polynomial in `x^2`.
fn poly_resultant_step(source: &[Big]) -> Vec<Big> {
    let half = source.len() / 2;
    let even = source.iter().step_by(2).cloned().collect::<Vec<_>>();
    let odd = source
        .iter()
        .skip(1)
        .step_by(2)
        .cloned()
        .collect::<Vec<_>>();
    debug_assert_eq!(even.len(), half);
    debug_assert_eq!(odd.len(), half);
    let mut result = negacyclic_mul(&even, &even);
    let odd_square = negacyclic_mul(&odd, &odd);
    for (index, coefficient) in odd_square.into_iter().enumerate() {
        if index + 1 < half {
            result[index + 1] = result[index + 1].sub(&coefficient);
        } else {
            result[0] = result[0].add(&coefficient);
        }
    }
    result
}

/// Lift an `F` from the `x^2` subring: `F <- g(-x) * F(x^2)`.
fn lift_f(g: &[Big], child_f: &[Big]) -> Vec<Big> {
    let mut embedded = alloc::vec![Big::zero(); g.len()];
    for (index, coefficient) in child_f.iter().enumerate() {
        embedded[2 * index] = coefficient.clone();
    }
    let g_minus_x = g
        .iter()
        .enumerate()
        .map(|(index, coefficient)| {
            if index & 1 == 0 {
                coefficient.clone()
            } else {
                coefficient.negated()
            }
        })
        .collect::<Vec<_>>();
    negacyclic_mul(&g_minus_x, &embedded)
}

fn negacyclic_mul(left: &[Big], right: &[Big]) -> Vec<Big> {
    debug_assert_eq!(left.len(), right.len());
    let n = left.len();
    let mut result = alloc::vec![Big::zero(); n];
    for (left_index, left_value) in left.iter().enumerate() {
        if left_value.is_zero() {
            continue;
        }
        for (right_index, right_value) in right.iter().enumerate() {
            if right_value.is_zero() {
                continue;
            }
            let product = left_value.mul(right_value);
            let index = left_index + right_index;
            if index < n {
                result[index] = result[index].add(&product);
            } else {
                result[index - n] = result[index - n].sub(&product);
            }
        }
    }
    result
}

/// Babai-reduce `F` modulo `f`.  Reducing only `F` is sufficient because
/// `G = (q + gF)/f`, which avoids solving for `G` separately.
fn babai_reduce(f: &[Big], big_f: &mut Vec<Big>) -> bool {
    let f_bits = poly_bit_len(f);
    if f_bits == 0 {
        return false;
    }

    let mut low_gap_rounds = 0;
    for _ in 0..192 {
        let big_f_bits = poly_bit_len(big_f);
        if big_f_bits == 0 {
            return true;
        }
        let gap = big_f_bits.saturating_sub(f_bits);
        if gap <= 8 {
            low_gap_rounds += 1;
            if low_gap_rounds == 3 {
                return true;
            }
        } else {
            low_gap_rounds = 0;
        }

        let Some(k) = approximate_quotient(big_f, f) else {
            return false;
        };
        if k.iter().all(Big::is_zero) {
            return gap <= 8;
        }
        let correction = negacyclic_mul(&k, f);
        for (value, correction) in big_f.iter_mut().zip(correction) {
            *value = value.sub(&correction);
        }
    }
    false
}

fn babai_reduce_fixed(f: &[Big], big_f: &mut Vec<Big>) -> bool {
    let f_bits = poly_bit_len(f);
    if f_bits == 0 {
        return false;
    }

    let mut low_gap_rounds = 0;
    for _ in 0..192 {
        let big_f_bits = poly_bit_len(big_f);
        if big_f_bits == 0 {
            return true;
        }
        let gap = big_f_bits.saturating_sub(f_bits);
        if gap <= 8 {
            low_gap_rounds += 1;
            if low_gap_rounds == 3 {
                return true;
            }
        } else {
            low_gap_rounds = 0;
        }

        let Some(k) = approximate_quotient_fixed(big_f, f) else {
            return false;
        };
        if k.iter().all(Big::is_zero) {
            return gap <= 8;
        }
        let correction = negacyclic_mul(&k, f);
        for (value, correction) in big_f.iter_mut().zip(correction) {
            *value = value.sub(&correction);
        }
    }
    false
}

fn poly_bit_len(poly: &[Big]) -> u32 {
    poly.iter().map(Big::bit_len).max().unwrap_or(0)
}

/// Compute a rounded approximation of `F/f` in `Z[x]/(x^n+1)`.
fn approximate_quotient(big_f: &[Big], f: &[Big]) -> Option<Vec<Big>> {
    let f_bits = poly_bit_len(f);
    let big_f_bits = poly_bit_len(big_f);
    if f_bits == 0 || big_f_bits == 0 {
        return None;
    }
    let f_eval = negacyclic_dft(f, f_bits as i32);
    let big_f_eval = negacyclic_dft(big_f, big_f_bits as i32);
    let mut quotient = Vec::with_capacity(f.len());
    for (numerator, denominator) in big_f_eval.into_iter().zip(f_eval) {
        let norm = denominator.re * denominator.re + denominator.im * denominator.im;
        if !norm.is_finite() || norm < f64::MIN_POSITIVE {
            return None;
        }
        quotient.push(numerator.div(denominator));
    }
    let values = negacyclic_idft(&quotient);
    let scale = big_f_bits as i32 - f_bits as i32;
    Some(
        values
            .into_iter()
            .map(|value| Big::from_scaled_f64(value.re, scale))
            .collect(),
    )
}

/// Compute a rounded approximation of `F/f` using only fixed-point
/// arithmetic.
///
/// Q32.32 leaves 31 usable integral bits, so the inputs are first scaled so
/// that the largest coefficient is just under `2^headroom`. A degree-`n`
/// transform raises a coefficient bound of `2^headroom` to `n * 2^headroom`,
/// and `f * adj(f)` squares that, so `headroom` must satisfy
/// `n^2 * 2^(2 * headroom) <= 2^31`, i.e. `headroom <= 15.5 - logn`.
///
/// Both polynomials use the same headroom, so the two scalings cancel and the
/// quotient is recovered at `big_f_bits - f_bits` as it would be otherwise.
fn approximate_quotient_fixed(big_f: &[Big], f: &[Big]) -> Option<Vec<Big>> {
    let f_bits = poly_bit_len(f);
    let big_f_bits = poly_bit_len(big_f);
    if f_bits == 0 || big_f_bits == 0 || f.len() != big_f.len() {
        return None;
    }

    let logn = f.len().trailing_zeros();
    let headroom = (15u32.saturating_sub(logn)).min(f_bits).min(big_f_bits);
    let f_scale = (f_bits - headroom) as i32;
    let big_f_scale = (big_f_bits - headroom) as i32;

    let mut f_eval = f
        .iter()
        .map(|value| value.to_fxr_scaled(f_scale))
        .collect::<Vec<_>>();
    let mut big_f_eval = big_f
        .iter()
        .map(|value| value.to_fxr_scaled(big_f_scale))
        .collect::<Vec<_>>();
    fixed_fft(&mut f_eval, logn);
    fixed_fft(&mut big_f_eval, logn);

    let hn = f.len() >> 1;
    for u in 0..hn {
        let denominator = f_eval[u].sqr().add(f_eval[u + hn].sqr());
        let re = big_f_eval[u]
            .mul(f_eval[u])
            .add(big_f_eval[u + hn].mul(f_eval[u + hn]))
            .div(denominator)?;
        let im = big_f_eval[u + hn]
            .mul(f_eval[u])
            .sub(big_f_eval[u].mul(f_eval[u + hn]))
            .div(denominator)?;
        big_f_eval[u] = re;
        big_f_eval[u + hn] = im;
    }
    fixed_ifft(&mut big_f_eval, logn);
    let scale = big_f_bits as i32 - f_bits as i32;
    Some(
        big_f_eval
            .into_iter()
            .map(|value| Big::from_fxr_scaled(value, scale))
            .collect(),
    )
}

#[derive(Clone, Copy)]
struct Complex {
    re: f64,
    im: f64,
}

impl Complex {
    const ONE: Self = Self { re: 1.0, im: 0.0 };

    fn add(self, other: Self) -> Self {
        Self {
            re: self.re + other.re,
            im: self.im + other.im,
        }
    }

    fn mul(self, other: Self) -> Self {
        Self {
            re: self.re * other.re - self.im * other.im,
            im: self.re * other.im + self.im * other.re,
        }
    }

    fn div(self, other: Self) -> Self {
        let norm = other.re * other.re + other.im * other.im;
        Self {
            re: (self.re * other.re + self.im * other.im) / norm,
            im: (self.im * other.re - self.re * other.im) / norm,
        }
    }
}

/// Direct evaluation at the roots of `x^n + 1`.  Key generation is
/// variable-time and this compact transform keeps the bigint solver
/// independent from a table-driven floating-point backend.
fn negacyclic_dft(poly: &[Big], scale: i32) -> Vec<Complex> {
    let n = poly.len();
    let mut result = Vec::with_capacity(n);
    for point in 0..n {
        let angle = core::f64::consts::PI * (2 * point + 1) as f64 / n as f64;
        let (sin, cos) = sin_cos(angle);
        let root = Complex { re: cos, im: sin };
        let mut power = Complex::ONE;
        let mut sum = Complex { re: 0.0, im: 0.0 };
        for coefficient in poly {
            sum = sum.add(Complex {
                re: coefficient.to_f64_scaled(scale) * power.re,
                im: coefficient.to_f64_scaled(scale) * power.im,
            });
            power = power.mul(root);
        }
        result.push(sum);
    }
    result
}

fn negacyclic_idft(values: &[Complex]) -> Vec<Complex> {
    let n = values.len();
    let mut result = Vec::with_capacity(n);
    for coefficient in 0..n {
        let mut sum = Complex { re: 0.0, im: 0.0 };
        for (point, value) in values.iter().enumerate() {
            let angle =
                -core::f64::consts::PI * (2 * point + 1) as f64 * coefficient as f64 / n as f64;
            let (sin, cos) = sin_cos(angle);
            sum = sum.add(value.mul(Complex { re: cos, im: sin }));
        }

        result.push(Complex {
            re: sum.re / n as f64,
            im: sum.im / n as f64,
        });
    }
    result
}

/// `core` intentionally does not expose transcendental operations in
/// `no_std`; the direct transform only needs roots of unity, so a reduced
/// Taylor expansion is sufficient and keeps the dependency set unchanged.
fn sin_cos(angle: f64) -> (f64, f64) {
    const HALF_PI: f64 = core::f64::consts::FRAC_PI_2;
    const TAU: f64 = core::f64::consts::TAU;

    let mut angle = angle % TAU;
    if angle < 0.0 {
        angle += TAU;
    }
    let quadrant = (angle / HALF_PI) as u32;
    let reduced = angle - quadrant as f64 * HALF_PI;
    let square = reduced * reduced;

    let mut sin_term = reduced;
    let mut sin = reduced;
    for index in 1..=12 {
        sin_term *= -square / ((2 * index) * (2 * index + 1)) as f64;
        sin += sin_term;
    }
    let mut cos_term = 1.0;
    let mut cos = 1.0;
    for index in 1..=12 {
        cos_term *= -square / ((2 * index - 1) * (2 * index)) as f64;
        cos += cos_term;
    }

    match quadrant {
        0 => (sin, cos),
        1 => (cos, -sin),
        2 => (-sin, -cos),
        _ => (-cos, sin),
    }
}

#[cfg(test)]
mod tests {
    use super::{Big, binary_bezout, sample_fg, solve_ntru};

    #[test]
    fn sampling_is_deterministic_and_enforces_odd_resultants() {
        let seed = core::array::from_fn(|index| index as u8);
        let (f, g) = sample_fg(&seed, 9).unwrap();
        assert_eq!(f.len(), 512);
        assert_eq!(g.len(), 512);
        assert_eq!((f.iter().map(|&value| value as i32).sum::<i32>() & 1), 1);
        assert_eq!((g.iter().map(|&value| value as i32).sum::<i32>() & 1), 1);
        assert_eq!(sample_fg(&seed, 9).unwrap(), (f, g));
    }

    #[test]
    fn sampling_matches_the_falcon_reference_stream() {
        let seed = core::array::from_fn(|index| index as u8);
        let (f, g) = sample_fg(&seed, 9).unwrap();

        assert_eq!(
            &f[..32],
            &[
                -2, -2, 3, 6, -2, 2, 0, 5, 0, -7, -4, -7, 2, 1, 2, 3, -3, 3, -1, -5, 1, 0, -3, -6,
                0, 2, 1, 2, 2, 2, 2, 1,
            ]
        );
        assert_eq!(
            &g[..32],
            &[
                -4, 5, 2, -1, -4, 0, 1, 2, -1, 2, -2, 0, -3, -2, -2, 7, 5, 4, -2, 1, -4, -2, -7,
                -4, -1, 4, -6, -5, -7, 2, 6, -6,
            ]
        );
    }

    #[test]
    fn binary_bezout_handles_multilimb_values() {
        let a = Big::from_i64(1_073_741_827);
        let b = Big::from_i64(1_073_741_825);
        let (x, y) = binary_bezout(a.clone(), b.clone()).unwrap();
        assert_eq!(a.mul(&x).add(&b.mul(&y)), Big::one());
    }

    #[test]
    fn solver_handles_a_unit_polynomial() {
        let mut f = [0i8; 4];
        let mut g = [0i8; 4];
        f[0] = 1;
        g[0] = 3;
        g[1] = -2;
        assert_eq!(solve_ntru(&f, &g, 2).unwrap(), [0; 4]);
    }
}
