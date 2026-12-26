use std::{
    collections::{HashMap, VecDeque},
    mem::size_of,
};

pub trait BytesAllocated {
    /// Returns the approximate amount of memory allocated by `self` in bytes.
    fn bytes_allocated(&self) -> usize;
}

impl<K, V, S> BytesAllocated for HashMap<K, V, S> {
    fn bytes_allocated(&self) -> usize {
        self.capacity() * (size_of::<u64>() + size_of::<K>() + size_of::<V>())
    }
}

impl<T> BytesAllocated for Vec<T> {
    fn bytes_allocated(&self) -> usize {
        self.capacity() * size_of::<T>()
    }
}

impl<T> BytesAllocated for VecDeque<T> {
    fn bytes_allocated(&self) -> usize {
        self.capacity() * size_of::<T>()
    }
}

impl<T, const N: usize> BytesAllocated for smallvec::SmallVec<[T; N]>
where
    [T; N]: smallvec::Array,
{
    fn bytes_allocated(&self) -> usize {
        if self.spilled() {
            self.capacity() * size_of::<T>()
        } else {
            0
        }
    }
}
