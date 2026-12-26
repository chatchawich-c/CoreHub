#![cfg_attr(not(feature = "std"), no_std)]

#[cfg(feature = "std")]
extern crate std;

pub mod chatterjee;
pub mod conformal_eprocess;
pub mod entanglement_rank;
pub mod kalman_eprocess;
pub mod logq_frame;
pub mod maxent_abstention;
pub mod mdl_eprocess;
pub mod missing_mech;
pub mod pw_ad;
pub mod quantized_eprocess;
pub mod rank_eprocess;
pub mod theil_sen;
pub mod thermal_logq;
pub mod thermo_entangle;
pub mod tridiag_ops;

#[cfg(feature = "std")]
pub mod eval_stats;

/// Zero-heap `#![no_std]` in-place heapsort (`O(n log n)` worst-case).
pub(crate) fn heapsort_with<T, F>(arr: &mut [T], mut cmp: F)
where
    F: FnMut(&T, &T) -> core::cmp::Ordering,
{
    let n = arr.len();
    if n < 2 {
        return;
    }
    let mut start = n / 2;
    while start > 0 {
        start -= 1;
        sift_down(arr, start, n, &mut cmp);
    }
    let mut end = n;
    while end > 1 {
        end -= 1;
        arr.swap(0, end);
        sift_down(arr, 0, end, &mut cmp);
    }
}

fn sift_down<T, F>(arr: &mut [T], mut root: usize, end: usize, cmp: &mut F)
where
    F: FnMut(&T, &T) -> core::cmp::Ordering,
{
    loop {
        let left = 2 * root + 1;
        if left >= end {
            break;
        }
        let mut largest = root;
        if cmp(&arr[left], &arr[largest]) == core::cmp::Ordering::Greater {
            largest = left;
        }
        let right = left + 1;
        if right < end && cmp(&arr[right], &arr[largest]) == core::cmp::Ordering::Greater {
            largest = right;
        }
        if largest == root {
            break;
        }
        arr.swap(root, largest);
        root = largest;
    }
}
