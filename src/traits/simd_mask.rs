use std::marker::PhantomData;

use fearless_simd::{Simd, SimdMask};

use crate::MultiVec;

impl<const N: usize, S: Simd, M: SimdMask<S>> MultiVec<N, S, M> {
    pub fn from_bitmask(simd: S, bits: [u64; N]) -> Self {
        Self {
            vectors: bits.map(|bits| M::from_bitmask(simd, bits)),
            simd_marker: PhantomData
        }
    }

    pub fn to_bitmask(self) -> [u64; N] {
        self.vectors.map(|v| v.to_bitmask())
    }

    pub fn from_vector(v: [M::Ints; N]) -> Self {
        Self {
            vectors: v.map(|v| M::from_vector(v)),
            simd_marker: PhantomData
        }
    }

    pub fn to_vector(self) -> [M::Ints; N] {
        self.vectors.map(|m| m.to_vector())
    }

    pub fn test(&self, index: usize) -> [bool; N] {
        assert!(
            index < M::LEN,
            "mask lane index {index} is out of bounds for {} lanes",
            M::LEN
        );

        self.vectors.map(|m| (m.to_bitmask() >> index) & 1 != 0)
    }

    pub fn set(&mut self, index: usize, value: bool) {
        for vector in &mut self.vectors {
            vector.set(index, value);
        }
    }

    pub fn any_true(self) -> [bool; N] {
        self.vectors.map(|m| m.any_true())
    }

    pub fn all_true(self) -> [bool; N] {
        self.vectors.map(|m| m.all_true())
    }

    pub fn any_false(self) -> [bool; N] {
        self.vectors.map(|m| m.any_false())
    }

    pub fn all_false(self) -> [bool; N] {
        self.vectors.map(|m| m.all_false())
    }
}