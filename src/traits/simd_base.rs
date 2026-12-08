use std::marker::PhantomData;

use fearless_simd::{Simd, SimdBase};

use crate::MultiVec;

impl<const N: usize, S: Simd, V: SimdBase<S>> MultiVec<N, S, V> {
    pub fn as_slice(&self) -> &[V] {
        &self.vectors
    }

    pub fn as_mut_slice(&mut self) -> &mut [V] {
        &mut self.vectors
    }

    pub fn from_slice(
        simd: S,
        slice: &[V::Element],
    ) -> Self
    {
        let vectors = std::array::from_fn(|i| {
            let start = i * V::LEN;
            let end = start + V::LEN;

            V::from_slice(simd, &slice[start..end])
        });

        Self { vectors, simd_marker: PhantomData }
    }

    pub fn store_slice(
        &self,
        slice: &mut [V::Element],
    ) {
        for (i, vector) in self.vectors.iter().enumerate() {
            let start = i * V::LEN;
            let end = start + V::LEN;

            vector.store_slice(&mut slice[start..end]);
        }
    }

    pub fn load_array(
        simd: S,
        val: [V::Array; N]
    ) -> Self {
        Self {
            vectors: val.map(|v| V::load_array(simd, v)),
            simd_marker: PhantomData
        }
    }

    pub fn load_array_ref(
        simd: S, 
        val: &[V::Array; N]
    ) -> Self {
        Self::load_array(simd, *val)
    }

    pub fn to_array(self) -> [V::Array; N] {
        self.vectors.map(|v| v.to_array())
    }

    pub fn store_array(
        self,
        dest: &mut [V::Array; N]
    ) {
        *dest = self.to_array()
    }

    pub fn block_splat(block: V::Block) -> Self {
        Self {
            vectors: std::array::from_fn(|_| V::block_splat(block)),
            simd_marker: PhantomData
        }
    }

    pub fn from_fn(
        simd: S,
        mut f: impl FnMut(usize, usize) -> V::Element
    ) -> Self
    {
        Self {
            vectors: std::array::from_fn(|vector_index| V::from_fn(simd, |lane_index| f(vector_index, lane_index))),
            simd_marker: PhantomData
        }
    }

    pub fn rotate_elements_left<const OFFSET: usize>(self) -> Self {
        Self {
            vectors: self.vectors.map(|v| v.rotate_elements_left::<OFFSET>()),
            ..self
        }
    }

    pub fn rotate_elements_right<const OFFSET: usize>(self) -> Self {
        Self {
            vectors: self.vectors.map(|v| v.rotate_elements_right::<OFFSET>()),
            ..self
        }
    }

    pub fn shift_elements_left<const OFFSET: usize>(self, padding: V::Element) -> Self {
        Self {
            vectors: self.vectors.map(|v| v.shift_elements_left::<OFFSET>(padding)),
            ..self
        }
    }

    pub fn shift_elements_right<const OFFSET: usize>(self, padding: V::Element) -> Self {
        Self {
            vectors: self.vectors.map(|v| v.shift_elements_right::<OFFSET>(padding)),
            ..self
        }
    }

    pub fn abs(self) -> Self {
        Self {
            vectors: self.vectors.map(|v| v.abs()),
            ..self
        }
    }

    pub fn splat(simd: S, value: V::Element) -> Self {
        Self {
            vectors: [V::splat(simd, value); N],
            simd_marker: PhantomData
        }
    }

    #[doc = "Reverses every vector independently. Use `Self::full_reverse` to completely reverse the multi-vector"]
    pub fn vector_reverse(self) -> Self {
        Self {
            vectors: self.vectors.map(|v| v.reverse()),
            ..self
        }
    }

    #[doc = "Reverses the entire MultiVec. Use `Self::vector_reverse` to only reverse the inner vectors"]
    pub fn full_reverse(self) -> Self {
        let mut reversed_vectors = self.vectors.map(|v| v.reverse());
        reversed_vectors.reverse();

        Self {
            vectors: reversed_vectors,
            ..self
        }
    }

    pub fn compress(
        self,
        mask: V::Mask
    ) -> Self 
    {
        Self {
            vectors: self.vectors.map(|v| v.compress(mask)),
            ..self
        }
    }

    pub fn compress_merge(
        self,
        mask: V::Mask,
        merge: V,
    ) -> Self 
    {
        Self {
            vectors: self.vectors.map(|v| v.compress_merge(mask, merge)),
            ..self
        }
    }

    pub fn expand(
        self,
        mask: V::Mask
    ) -> Self 
    {
        Self {
            vectors: self.vectors.map(|v| v.expand(mask)),
            ..self
        }
    }

    pub fn expand_merge(
        self,
        mask: V::Mask,
        merge: V,
    ) -> Self 
    {
        Self {
            vectors: self.vectors.map(|v| v.expand_merge(mask, merge)),
            ..self
        }
    }

    pub fn reduce_max(self) -> [V::Element; N] {
        self.vectors.map(|v| v.reduce_max())
    }

    pub fn reduce_min(self) -> [V::Element; N] {
        self.vectors.map(|v| v.reduce_min())
    }

    pub fn reduce_max_precise(self) -> [V::Element; N] {
        self.vectors.map(|v| v.reduce_max_precise())
    }

    pub fn reduce_min_precise(self) -> [V::Element; N] {
        self.vectors.map(|v| v.reduce_min_precise())
    }

    pub fn reduce_sum(self) -> [V::Element; N] {
        self.vectors.map(|v| v.reduce_sum())
    }

    pub fn reduce_product(self) -> [V::Element; N] {
        self.vectors.map(|v| v.reduce_product())
    }

    pub fn max(self, rhs: Self) -> Self {
        Self {
            vectors: std::array::from_fn(|i| self.vectors[i].max(rhs.vectors[i])),
            ..self
        }
    }

    pub fn min(self, rhs: Self) -> Self {
        Self {
            vectors: std::array::from_fn(|i| self.vectors[i].min(rhs.vectors[i])),
            ..self
        }
    }

    pub fn max_precise(self, rhs: Self) -> Self {
        Self {
            vectors: std::array::from_fn(|i| self.vectors[i].max_precise(rhs.vectors[i])),
            ..self
        }
    }

    pub fn min_precise(self, rhs: Self) -> Self {
        Self {
            vectors: std::array::from_fn(|i| self.vectors[i].min_precise(rhs.vectors[i])),
            ..self
        }
    }

    pub fn clamp(
        self,
        min: Self,
        max: Self
    ) -> Self
    {
        Self {
            vectors: std::array::from_fn(|i| self.vectors[i].clamp(min.vectors[i], max.vectors[i])),
            ..self
        }
    }

    pub fn simd_eq(
        self,
        rhs: Self
    ) -> MultiVec<N, S, V::Mask> 
    {
        MultiVec {
            vectors: std::array::from_fn(|i| self.vectors[i].simd_eq(rhs.vectors[i])),
            simd_marker: PhantomData
        }
    }

    pub fn simd_ne(
        self,
        rhs: Self
    ) -> MultiVec<N, S, V::Mask> 
    {
        MultiVec {
            vectors: std::array::from_fn(|i| self.vectors[i].simd_ne(rhs.vectors[i])),
            simd_marker: PhantomData
        }
    }

    pub fn simd_lt(
        self,
        rhs: Self
    ) -> MultiVec<N, S, V::Mask> 
    {
        MultiVec {
            vectors: std::array::from_fn(|i| self.vectors[i].simd_lt(rhs.vectors[i])),
            simd_marker: PhantomData
        }
    }

    pub fn simd_le(
        self,
        rhs: Self
    ) -> MultiVec<N, S, V::Mask> 
    {
        MultiVec {
            vectors: std::array::from_fn(|i| self.vectors[i].simd_le(rhs.vectors[i])),
            simd_marker: PhantomData
        }
    }

    pub fn simd_gt(
        self,
        rhs: Self
    ) -> MultiVec<N, S, V::Mask> 
    {
        MultiVec {
            vectors: std::array::from_fn(|i| self.vectors[i].simd_gt(rhs.vectors[i])),
            simd_marker: PhantomData
        }
    }

    pub fn simd_ge(
        self,
        rhs: Self
    ) -> MultiVec<N, S, V::Mask> 
    {
        MultiVec {
            vectors: std::array::from_fn(|i| self.vectors[i].simd_ge(rhs.vectors[i])),
            simd_marker: PhantomData
        }
    }

    pub fn zip_low(
        self,
        rhs: Self
    ) -> Self 
    {
        Self {
            vectors: std::array::from_fn(|i| self.vectors[i].zip_low(rhs.vectors[i])),
            ..self
        }
    }

    pub fn zip_high(
        self,
        rhs: Self
    ) -> Self 
    {
        Self {
            vectors: std::array::from_fn(|i| self.vectors[i].zip_high(rhs.vectors[i])),
            ..self
        }
    }

    pub fn unzip_low(
        self,
        rhs: Self
    ) -> Self 
    {
        Self {
            vectors: std::array::from_fn(|i| self.vectors[i].unzip_low(rhs.vectors[i])),
            ..self
        }
    }

    pub fn unzip_high(
        self,
        rhs: Self
    ) -> Self 
    {
        Self {
            vectors: std::array::from_fn(|i| self.vectors[i].unzip_high(rhs.vectors[i])),
            ..self
        }
    }

    pub fn interleave(
        self,
        rhs: Self
    ) -> (Self, Self)
    {
        let pairs: [(V, V); N] = std::array::from_fn(|i| {
            self.vectors[i].interleave(rhs.vectors[i])
        });

        let first = std::array::from_fn(|i| pairs[i].0);
        let second = std::array::from_fn(|i| pairs[i].1);

        (
            Self {
                vectors: first,
                simd_marker: PhantomData,
            },
            Self {
                vectors: second,
                simd_marker: PhantomData,
            },
        )
    }

    pub fn deinterleave(
        self,
        rhs: Self
    ) -> (Self, Self)
    {
        let pairs: [(V, V); N] = std::array::from_fn(|i| {
            self.vectors[i].deinterleave(rhs.vectors[i])
        });

        let first = std::array::from_fn(|i| pairs[i].0);
        let second = std::array::from_fn(|i| pairs[i].1);

        (
            Self {
                vectors: first,
                simd_marker: PhantomData,
            },
            Self {
                vectors: second,
                simd_marker: PhantomData,
            },
        )
    }
}