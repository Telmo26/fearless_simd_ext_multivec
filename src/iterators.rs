use fearless_simd::{Simd, SimdBase};

use crate::MultiVec;

impl<const N: usize, S, V> IntoIterator for MultiVec<N, S, V> 
where 
    S: Simd,
    V: SimdBase<S>
{
    type Item = V;
    type IntoIter = std::array::IntoIter<V, N>;

    fn into_iter(self) -> Self::IntoIter {
        self.vectors.into_iter()
    }
}

impl<'a, const N: usize, S, V> IntoIterator for &'a MultiVec<N, S, V> 
where 
    S: Simd,
    V: SimdBase<S>
{
    type Item = &'a V;
    type IntoIter = std::slice::Iter<'a, V>;

    fn into_iter(self) -> Self::IntoIter {
        self.vectors.iter()
    }
}

impl<'a, const N: usize, S, V> IntoIterator for &'a mut MultiVec<N, S, V> 
where 
    S: Simd,
    V: SimdBase<S>
{
    type Item = &'a mut V;
    type IntoIter = std::slice::IterMut<'a, V>;

    fn into_iter(self) -> Self::IntoIter {
        self.vectors.iter_mut()
    }
}

impl<const N: usize, S, V> MultiVec<N, S, V> 
where 
    S: Simd,
    V: SimdBase<S>
{
    pub fn iter(&self) -> impl Iterator<Item = &V> {
        self.into_iter()
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut V> {
        self.into_iter()
    }
}