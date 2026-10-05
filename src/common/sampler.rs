// SPDX-License-Identifier: MIT

//! Falcon discrete-Gaussian sampling.
//!
//! The half-Gaussian CDT and rejection sampler are direct scalar ports of
//! `gaussian0_sampler()`, `BerExp()` and `sampler()` in
//! `falconFixed/sign_ref.c`.  SHAKE256 supplies the uniform byte stream,
//! retaining the crate's `no_std + alloc` dependency surface.

use sha3::{
    Shake256, Shake256Reader,
    digest::{ExtendableOutput, Update, XofReader},
};

use super::fpr::Fpr;

const INV_2_SQRSIGMA0: Fpr = Fpr(0.150_865_048_875_372_72);
const LOG2: Fpr = Fpr(0.693_147_180_559_945_3);
const INV_LOG2: Fpr = Fpr(1.442_695_040_888_963_4);

pub(crate) const SIGMA_MIN: [Fpr; 11] = [
    Fpr(0.0),
    Fpr(1.116_508_507_232_910_3),
    Fpr(1.132_124_769_232_527_2),
    Fpr(1.147_528_535_373_366_8),
    Fpr(1.170_254_078_853_482_9),
    Fpr(1.192_546_635_839_034_4),
    Fpr(1.214_430_050_776_614),
    Fpr(1.235_926_056_771_980_9),
    Fpr(1.257_054_528_406_321_4),
    Fpr(1.277_833_696_912_833_6),
    Fpr(1.298_280_334_344_291_8),
];

/// Deterministic byte stream for a signing operation.
pub(crate) struct SamplingRng {
    reader: Shake256Reader,
}

impl SamplingRng {
    pub(crate) fn from_parts(parts: &[&[u8]]) -> Self {
        let mut shake = Shake256::default();
        shake.update(b"FN-DSA deterministic signing v1");
        for part in parts {
            shake.update(part);
        }
        Self {
            reader: shake.finalize_xof(),
        }
    }

    pub(crate) fn fill(&mut self, output: &mut [u8]) {
        self.reader.read(output);
    }

    fn next_u8(&mut self) -> u8 {
        let mut byte = [0u8; 1];
        self.fill(&mut byte);
        byte[0]
    }

    fn next_u64(&mut self) -> u64 {
        let mut bytes = [0u8; 8];
        self.fill(&mut bytes);
        u64::from_le_bytes(bytes)
    }
}

pub(crate) struct Sampler<'a> {
    rng: &'a mut SamplingRng,
    sigma_min: Fpr,
}

impl<'a> Sampler<'a> {
    pub(crate) fn new(rng: &'a mut SamplingRng, logn: u32) -> Self {
        Self {
            rng,
            sigma_min: SIGMA_MIN[logn as usize],
        }
    }

    /// Sample a lattice coefficient at `mu` with inverse deviation `isigma`.
    pub(crate) fn sample(&mut self, mu: Fpr, isigma: Fpr) -> i64 {
        let integer = mu.floor();
        let fractional = mu.sub(Fpr::from_i64(integer));
        let dss = isigma.sqr().half();
        let ccs = self.sigma_min.mul(isigma);

        loop {
            let z0 = gaussian0_sampler(self.rng);
            let bit = i64::from(self.rng.next_u8() & 1);
            let z = bit + ((bit << 1) - 1) * z0;
            let delta = Fpr::from_i64(z).sub(fractional);
            let exponent = delta
                .sqr()
                .mul(dss)
                .sub(Fpr::from_i64(z0 * z0).mul(INV_2_SQRSIGMA0));
            if ber_exp(self.rng, exponent, ccs) {
                return integer + z;
            }
        }
    }
}

fn gaussian0_sampler(rng: &mut SamplingRng) -> i64 {
    // Three 24-bit limbs, least significant first. This is the scalar CDT
    // from sign_ref.c; the vector implementation has the same table.
    const DIST: [u32; 57] = [
        10_745_844, 3_068_844, 3_741_698, 5_559_083, 1_580_863, 8_248_194, 2_260_429, 13_669_192,
        2_736_639, 708_981, 4_421_575, 10_046_180, 169_348, 7_122_675, 4_136_815, 30_538,
        13_063_405, 7_650_655, 4_132, 14_505_003, 7_826_148, 417, 16_768_101, 11_363_290, 31,
        8_444_042, 8_086_568, 1, 12_844_466, 265_321, 0, 1_232_676, 13_644_283, 0, 38_047,
        9_111_839, 0, 870, 6_136_264, 0, 14, 12_574_923, 0, 0, 3_104_126, 0, 0, 28_824, 0, 0, 198,
        0, 0, 1, 0, 0, 0,
    ];

    let low = rng.next_u64();
    let high = u32::from(rng.next_u8());
    let value = [
        low as u32 & 0x00FF_FFFF,
        (low >> 24) as u32 & 0x00FF_FFFF,
        ((low >> 48) as u32 & 0xFFFF) | (high << 16),
    ];
    let mut result = 0i64;
    for threshold in DIST.chunks_exact(3) {
        // The table is stored low-to-high.  This lexical comparison is
        // equivalent to the borrow chain in the portable C implementation.
        let less = value[2] < threshold[0]
            || (value[2] == threshold[0]
                && (value[1] < threshold[1]
                    || (value[1] == threshold[1] && value[0] < threshold[2])));
        result += i64::from(less);
    }
    result
}

fn ber_exp(rng: &mut SamplingRng, exponent: Fpr, ccs: Fpr) -> bool {
    // The exact value is non-negative. Clamp a minute negative rounding
    // error before reducing modulo log(2).
    let exponent = Fpr(exponent.0.max(0.0));
    let mut shift = exponent.mul(INV_LOG2).0 as u32;
    let remainder = exponent.sub(Fpr::from_i64(shift as i64).mul(LOG2));
    shift = shift.min(63);
    let z = (expm_p63(remainder, ccs) << 1).wrapping_sub(1) >> shift;

    for bit in (0..64).step_by(8).rev() {
        let draw = rng.next_u8();
        let threshold = (z >> bit) as u8;
        if draw != threshold || bit == 0 {
            return draw < threshold;
        }
    }
    false
}

/// FACCT's `exp(-x)` polynomial from `falconFixed/fpr.c`, scaled to `2^63`.
fn expm_p63(x: Fpr, ccs: Fpr) -> u64 {
    let mut y = 0.000_000_002_073_772_366_009_083;
    y = 0.000_000_025_299_506_379_442_07 - y * x.0;
    y = 0.000_000_275_607_356_160_477_8 - y * x.0;
    y = 0.000_002_755_586_350_219_122_5 - y * x.0;
    y = 0.000_024_801_566_833_585_382 - y * x.0;
    y = 0.000_198_412_739_277_311_9 - y * x.0;
    y = 0.001_388_888_894_063_187 - y * x.0;
    y = 0.008_333_333_327_800_836 - y * x.0;
    y = 0.041_666_666_666_110_49 - y * x.0;
    y = 0.166_666_666_666_984 - y * x.0;
    y = 0.500_000_000_000_019_2 - y * x.0;
    y = 0.999_999_999_999_994_9 - y * x.0;
    y = 1.0 - y * x.0;
    let scaled = (y * ccs.0.min(1.0)) * 9_223_372_036_854_775_808.0;
    scaled as u64
}

#[cfg(test)]
mod tests {
    use super::{Sampler, SamplingRng};
    use crate::common::fpr::Fpr;

    #[test]
    fn sampler_is_seed_deterministic() {
        let mut first_rng = SamplingRng::from_parts(&[b"sampler seed"]);
        let mut second_rng = SamplingRng::from_parts(&[b"sampler seed"]);
        let mut first = Sampler::new(&mut first_rng, 9);
        let mut second = Sampler::new(&mut second_rng, 9);
        for _ in 0..32 {
            assert_eq!(
                first.sample(Fpr(12.75), Fpr(0.7)),
                second.sample(Fpr(12.75), Fpr(0.7))
            );
        }
    }

    #[test]
    fn sampler_has_the_expected_small_spread() {
        let mut rng = SamplingRng::from_parts(&[b"sampler spread"]);
        let mut sampler = Sampler::new(&mut rng, 9);
        let squared_norm = (0..4_096)
            .map(|_| {
                let value = sampler.sample(Fpr::ZERO, Fpr(0.7));
                value * value
            })
            .sum::<i64>();
        let variance = squared_norm as f64 / 4_096.0;
        assert!((1.0..3.0).contains(&variance), "variance: {variance}");
    }
}
