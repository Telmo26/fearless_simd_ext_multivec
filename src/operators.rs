use std::{marker::PhantomData, ops::Add};

use fearless_simd::{Simd, SimdBase};

use crate::MultiVec;

impl<const N: usize, S, V> Add for MultiVec<N, S, V>
where
    S: Simd,
    V: SimdBase<S>
{
    type Output = MultiVec<N, S, V>;

    fn add(self, rhs: Self) -> Self::Output {
        let vectors = std::array::from_fn(|i| self.vectors[i] + rhs.vectors[i]);
        Self::Output {
            vectors,
            simd_marker: PhantomData
        }
    }
}