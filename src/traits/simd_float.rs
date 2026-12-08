use std::marker::PhantomData;

use fearless_simd::{Simd, SimdCvtTruncate, SimdFloat};

use crate::MultiVec;

impl<const N: usize, S: Simd, V: SimdFloat<S>> MultiVec<N, S, V> {
    pub fn to_bits(self) -> MultiVec<N, S, V::Bits> {
        MultiVec { 
            vectors: self.vectors.map(|v| v.to_bits()), 
            simd_marker: PhantomData
        }
    }

    pub fn from_bits(bits: [V::Bits; N]) -> Self {
        MultiVec { 
            vectors: bits.map(|bits| V::from_bits(bits)), 
            simd_marker: PhantomData
        }
    }

    pub fn to_int<T: SimdCvtTruncate<V>>(self) -> MultiVec<N, S, T> {
        MultiVec {
            vectors: self.vectors.map(|v| v.to_int()),
            simd_marker: PhantomData
        }
    }

    pub fn to_int_precise<T: SimdCvtTruncate<V>>(self) -> MultiVec<N, S, T> {
        MultiVec {
            vectors: self.vectors.map(|v| v.to_int_precise()),
            simd_marker: PhantomData
        }
    }

    pub fn recip(self) -> Self {
        Self {
            vectors: self.vectors.map(|v| v.recip()),
            ..self
        }
    }

    pub fn sqrt(self) -> Self {
        Self {
            vectors: self.vectors.map(|v| v.sqrt()),
            ..self
        }
    }

    pub fn approximate_recip(self) -> Self {
        Self {
            vectors: self.vectors.map(|v| v.approximate_recip()),
            ..self
        }
    }

    pub fn copysign(self, rhs: Self) -> Self {
        Self {
            vectors: std::array::from_fn(|i| self.vectors[i].copysign(rhs.vectors[i])),
            ..self
        }
    }

    pub fn mul_add(self, a: Self, b: Self) -> Self {
        Self {
            vectors: std::array::from_fn(|i| self.vectors[i].mul_add(a.vectors[i], b.vectors[i])),
            ..self
        }
    }

    pub fn mul_add_precise(self, a: Self, b: Self) -> Self {
        Self {
            vectors: std::array::from_fn(|i| self.vectors[i].mul_add_precise(a.vectors[i], b.vectors[i])),
            ..self
        }
    }

    pub fn mul_sub(self, a: Self, b: Self) -> Self {
        Self {
            vectors: std::array::from_fn(|i| self.vectors[i].mul_sub(a.vectors[i], b.vectors[i])),
            ..self
        }
    }

    pub fn mul_sub_precise(self, a: Self, b: Self) -> Self {
        Self {
            vectors: std::array::from_fn(|i| self.vectors[i].mul_sub_precise(a.vectors[i], b.vectors[i])),
            ..self
        }
    }

    pub fn floor(self) -> Self {
        Self {
            vectors: self.vectors.map(|v| v.floor()),
            ..self
        }
    }

    pub fn ceil(self) -> Self {
        Self {
            vectors: self.vectors.map(|v| v.ceil()),
            ..self
        }
    }

    pub fn round_ties_even(self) -> Self {
        Self {
            vectors: self.vectors.map(|v| v.round_ties_even()),
            ..self
        }
    }

    pub fn round(self) -> Self {
        Self {
            vectors: self.vectors.map(|v| v.round()),
            ..self
        }
    }

    pub fn fract(self) -> Self {
        Self {
            vectors: self.vectors.map(|v| v.fract()),
            ..self
        }
    }

    pub fn trunc(self) -> Self {
        Self {
            vectors: self.vectors.map(|v| v.trunc()),
            ..self
        }
    }

    pub fn to_degrees(self) -> Self {
        Self {
            vectors: self.vectors.map(|v| v.to_degrees()),
            ..self
        }
    }

    pub fn to_radians(self) -> Self {
        Self {
            vectors: self.vectors.map(|v| v.to_radians()),
            ..self
        }
    }

    pub fn is_nan(self) -> MultiVec<N, S, V::Mask> {
        MultiVec {
            vectors: self.vectors.map(|v| v.is_nan()),
            simd_marker: PhantomData
        }
    }

    pub fn is_infinite(self) -> MultiVec<N, S, V::Mask> {
        MultiVec {
            vectors: self.vectors.map(|v| v.is_infinite()),
            simd_marker: PhantomData
        }
    }

    pub fn is_finite(self) -> MultiVec<N, S, V::Mask> {
        MultiVec {
            vectors: self.vectors.map(|v| v.is_finite()),
            simd_marker: PhantomData
        }
    }

    pub fn is_subnormal(self) -> MultiVec<N, S, V::Mask> {
        MultiVec {
            vectors: self.vectors.map(|v| v.is_subnormal()),
            simd_marker: PhantomData
        }
    }

    pub fn is_normal(self) -> MultiVec<N, S, V::Mask> {
        MultiVec {
            vectors: self.vectors.map(|v| v.is_normal()),
            simd_marker: PhantomData
        }
    }

    pub fn is_sign_positive(self) -> MultiVec<N, S, V::Mask> {
        MultiVec {
            vectors: self.vectors.map(|v| v.is_sign_positive()),
            simd_marker: PhantomData
        }
    }

    pub fn is_sign_negative(self) -> MultiVec<N, S, V::Mask> {
        MultiVec {
            vectors: self.vectors.map(|v| v.is_sign_negative()),
            simd_marker: PhantomData
        }
    }
}