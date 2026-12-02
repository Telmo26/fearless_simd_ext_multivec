use std::marker::PhantomData;

use fearless_simd::{Simd, SimdBase};

use crate::MultiVec;

impl<const N: usize, S, V> MultiVec<N, S, V> 
where 
    S: Simd,
    V: SimdBase<S>
{
    pub fn max(self, rhs: Self) -> Self {
        let vectors = std::array::from_fn(|i| self.vectors[i].max(rhs.vectors[i]));
        Self {
            vectors,
            simd_marker: PhantomData
        }
    }

    pub fn min(&self, rhs: Self) -> Self {
        let vectors = std::array::from_fn(|i| self.vectors[i].min(rhs.vectors[i]));
        Self {
            vectors,
            simd_marker: PhantomData
        }
    }

    pub fn splat(simd: S, value: V::Element) -> Self {
        Self {
            vectors: [V::splat(simd, value); N],
            simd_marker: PhantomData
        }
    }
}