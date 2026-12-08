

use std::marker::PhantomData;

use fearless_simd::{Simd, SimdBase};

mod operators;
mod traits;
mod iterators;

#[derive(Debug, Clone, Copy)]
pub struct MultiVec<const N: usize, S: Simd, V> {
    vectors: [V; N],
    simd_marker: PhantomData<fn() -> S>
}

impl<const N: usize, S: Simd, V: Copy> MultiVec<N, S, V> {
    pub fn map<U: SimdBase<S>>(
        self,
        f: impl FnMut(V) -> U
    ) -> MultiVec<N, S, U> {
        MultiVec {
            vectors: self.vectors.map(f),
            simd_marker: PhantomData
        }
    }

    pub fn zip_map<W: SimdBase<S>, U: SimdBase<S>>(
        self,
        rhs: MultiVec<N, S, W>,
        mut f: impl FnMut(V, W) -> U 
    ) -> MultiVec<N, S, U> {
        MultiVec {
            vectors: std::array::from_fn(|i| {
                f(
                    self.vectors[i],
                    rhs.vectors[i],
                )
            }),
            simd_marker: PhantomData
        }
    }
}