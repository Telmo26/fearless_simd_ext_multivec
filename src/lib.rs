use std::marker::PhantomData;

use fearless_simd::{Simd, SimdBase};

mod operators;
mod simd_functions;
mod iterators;

#[derive(Debug, Clone, Copy)]
pub struct MultiVec<const N: usize, S: Simd, V: SimdBase<S>> {
    vectors: [V; N],
    simd_marker: PhantomData<S>
}

impl<const N: usize, S, V> MultiVec<N, S, V> 
where 
    S: Simd,
    V: SimdBase<S>
{
    pub fn from_slice(
        simd: S,
        slice: &[<V as SimdBase<S>>::Element],
    ) -> Self
    {
        let vectors = std::array::from_fn(|i| {
            let start = i * <V as SimdBase<S>>::LEN;
            let end = start + <V as SimdBase<S>>::LEN;

            V::from_slice(simd, &slice[start..end])
        });

        Self { vectors, simd_marker: PhantomData }
    }

    pub fn store_slice(
        &self,
        slice: &mut [<V as SimdBase<S>>::Element],
    ) {
        for (i, vector) in self.vectors.iter().enumerate() {
            let start = i * <V as SimdBase<S>>::LEN;
            let end = start + <V as SimdBase<S>>::LEN;

            vector.store_slice(&mut slice[start..end]);
        }
    }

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