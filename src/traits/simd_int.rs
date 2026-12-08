use std::marker::PhantomData;

use fearless_simd::{Simd, SimdCvtFloat, SimdInt};

use crate::MultiVec;

impl<const N: usize, S: Simd, V: SimdInt<S>> MultiVec<N, S, V> {
    pub fn cast_signed(self) -> MultiVec<N, S, V::Signed> {
        MultiVec {
            vectors: self.vectors.map(|v| v.cast_signed()),
            simd_marker: PhantomData
        }
    }

    pub fn cast_unsigned(self) -> MultiVec<N, S, V::Unsigned> {
        MultiVec {
            vectors: self.vectors.map(|v| v.cast_unsigned()),
            simd_marker: PhantomData
        }
    }

    pub fn to_float<T: SimdCvtFloat<V>>(self) -> MultiVec<N, S, T> {
        MultiVec {
            vectors: self.vectors.map(|v| v.to_float()),
            simd_marker: PhantomData
        }
    }

    pub fn unsigned_abs(self) -> MultiVec<N, S, V::Unsigned> {
        self.abs().cast_unsigned()
    }

    pub fn count_ones(self) -> Self {
        Self {
            vectors: self.vectors.map(|v| v.count_ones()),
            ..self
        }
    }

    pub fn count_zeros(self) -> Self {
        Self {
            vectors: self.vectors.map(|v| v.count_zeros()),
            ..self
        }
    }

    pub fn swap_bytes(self) -> Self {
        Self {
            vectors: self.vectors.map(|v| v.swap_bytes()),
            ..self
        }
    }

    pub fn reverse_bits(self) -> Self {
        Self {
            vectors: self.vectors.map(|v| v.reverse_bits()),
            ..self
        }
    }

    pub fn saturating_add(self, rhs: Self) -> Self {
        Self {
            vectors: std::array::from_fn(|i| self.vectors[i].saturating_add(rhs.vectors[i])),
            ..self
        }
    }

    pub fn saturating_sub(self, rhs: Self) -> Self {
        Self {
            vectors: std::array::from_fn(|i| self.vectors[i].saturating_sub(rhs.vectors[i])),
            ..self
        }
    }
}