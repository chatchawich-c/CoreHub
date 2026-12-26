// SPDX-License-Identifier: MIT OR Apache-2.0
//! Zero-heap `O(1)` bitwise H3 hierarchical spatial index cell representation.
//!
//! Layout follows the standard 64-bit H3 bitfield:
//! - Bits 63..=63: reserved (0)
//! - Bits 62..=59: mode (1 = hexagon/pentagon cell)
//! - Bits 58..=56: reserved mode-dependent (0)
//! - Bits 55..=52: resolution (0..=15)
//! - Bits 51..=45: base cell (0..=121)
//! - Bits 44..=0 : 15 resolution digits, 3 bits each (unused digits = `0b111`)

const MODE_OFFSET: u32 = 59;
const MODE_MASK: u64 = 0xFu64 << MODE_OFFSET;
const HEXAGON_MODE: u64 = 1;

const RES_OFFSET: u32 = 52;
const RES_MASK: u64 = 0xFu64 << RES_OFFSET;
const MAX_RES: u8 = 15;

const BASE_CELL_OFFSET: u32 = 45;
const BASE_CELL_MASK: u64 = 0x7Fu64 << BASE_CELL_OFFSET;
const MAX_BASE_CELL: u8 = 121;

const RESERVED_MASK: u64 = (1u64 << 63) | (0x7u64 << 56);
const DIGIT_BITS: u32 = 3;
const DIGIT_MASK: u64 = 0x7;
const UNUSED_DIGIT: u64 = 0x7;
const ALL_DIGITS_MASK: u64 = (1u64 << 45) - 1;

/// Transparent 64-bit wrapper around an H3 cell index (`O(1)` bitwise operations).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct H3Cell(pub u64);

impl H3Cell {
    /// Wrap a raw 64-bit integer as an `H3Cell`.
    #[inline]
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    /// Return the underlying 64-bit index value.
    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }

    /// Construct a valid synthetic cell index from resolution, base cell, and 15 digits.
    pub const fn from_parts(res: u8, base_cell: u8, digits: [u8; 15]) -> Option<Self> {
        if res > MAX_RES || base_cell > MAX_BASE_CELL {
            return None;
        }
        let mut raw = (HEXAGON_MODE << MODE_OFFSET)
            | ((res as u64) << RES_OFFSET)
            | ((base_cell as u64) << BASE_CELL_OFFSET)
            | ALL_DIGITS_MASK;

        let mut r = 1usize;
        while r <= res as usize {
            let d = digits[r - 1];
            if d > 6 {
                return None;
            }
            let shift = (MAX_RES as u32 - r as u32) * DIGIT_BITS;
            raw = (raw & !(DIGIT_MASK << shift)) | ((d as u64) << shift);
            r += 1;
        }
        Some(Self(raw))
    }

    /// Validate header bits: reserved = 0, mode = hexagon (1), base cell <= 121,
    /// active digits in `0..=6`, and unused trailing digits equal to `7`.
    #[inline]
    pub const fn is_valid_header(self) -> bool {
        if (self.0 & RESERVED_MASK) != 0 {
            return false;
        }
        if ((self.0 & MODE_MASK) >> MODE_OFFSET) != HEXAGON_MODE {
            return false;
        }
        if self.base_cell() > MAX_BASE_CELL {
            return false;
        }
        let res = self.resolution();
        let mut r = 1u8;
        while r <= MAX_RES {
            let shift = (MAX_RES - r) as u32 * DIGIT_BITS;
            let d = (self.0 >> shift) & DIGIT_MASK;
            if r <= res {
                if d > 6 {
                    return false;
                }
            } else if d != UNUSED_DIGIT {
                return false;
            }
            r += 1;
        }
        true
    }

    /// Extract resolution (`0..=15`).
    #[inline]
    pub const fn resolution(self) -> u8 {
        ((self.0 & RES_MASK) >> RES_OFFSET) as u8
    }

    /// Extract base cell index (`0..=121`).
    #[inline]
    pub const fn base_cell(self) -> u8 {
        ((self.0 & BASE_CELL_MASK) >> BASE_CELL_OFFSET) as u8
    }

    /// Compute the ancestor cell at `target_res` (`target_res <= self.resolution()`).
    #[inline]
    pub const fn parent(self, target_res: u8) -> Option<Self> {
        if !self.is_valid_header() {
            return None;
        }
        let res = self.resolution();
        if target_res > res {
            return None;
        }
        let unused_bits = (MAX_RES - target_res) as u32 * DIGIT_BITS;
        let unused_mask = if unused_bits == 0 {
            0u64
        } else {
            (1u64 << unused_bits) - 1
        };
        let cleared = (self.0 & !RES_MASK) | ((target_res as u64) << RES_OFFSET);
        Some(Self(cleared | unused_mask))
    }

    /// Return `true` iff `self` is equal to or a descendant of `ancestor`.
    #[inline]
    pub const fn is_child_of(self, ancestor: Self) -> bool {
        if !self.is_valid_header() || !ancestor.is_valid_header() {
            return false;
        }
        let a_res = ancestor.resolution();
        if self.resolution() < a_res {
            return false;
        }
        match self.parent(a_res) {
            Some(p) => p.0 == ancestor.0,
            None => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_h3_header_and_hierarchy() {
        let mut digits = [7u8; 15];
        digits[0] = 2;
        digits[1] = 5;
        digits[2] = 0;
        digits[3] = 4;
        let child = H3Cell::from_parts(4, 42, digits).unwrap();
        assert!(child.is_valid_header());
        assert_eq!(child.resolution(), 4);
        assert_eq!(child.base_cell(), 42);

        let p2 = child.parent(2).unwrap();
        assert!(p2.is_valid_header());
        assert_eq!(p2.resolution(), 2);
        assert!(child.is_child_of(p2));
        assert!(child.is_child_of(child));
        assert!(!p2.is_child_of(child));
        assert!(child.parent(5).is_none());

        let root = child.parent(0).unwrap();
        assert_eq!(root.resolution(), 0);
        assert_eq!(root.base_cell(), 42);
        assert!(child.is_child_of(root));
        assert!(!H3Cell::new(0).is_valid_header());
        assert!(H3Cell::from_parts(1, 122, [7u8; 15]).is_none());
    }
}
