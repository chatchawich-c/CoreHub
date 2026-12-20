#!/usr/bin/env python3
"""Tensor Equivariance Stress Suite for SCADA/Sheaf Coordinate & Unit Transforms (SEED = 42).

Verifies:
1. SO(2) yaw rotation equivariance and Frobenius norm invariance of Isotropic,
   Symmetric-Traceless, and Antisymmetric decompositions.
2. Unit scaling consistency (kW -> W, factor 1000.0).
3. Block-diagonal sheaf restriction-map isolation (no cross-block leakage).
"""

from __future__ import annotations

import sys

import numpy as np

SEED = 42


def decompose_tensor(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = mat.shape[0]
    trace_val = np.trace(mat)
    iso = (trace_val / float(d)) * np.eye(d, dtype=mat.dtype)
    sym_full = 0.5 * (mat + mat.T)
    sym_traceless = sym_full - iso
    skew = 0.5 * (mat - mat.T)
    return iso, sym_traceless, skew


def rotation_2d(theta_rad: float) -> np.ndarray:
    c, s = np.cos(theta_rad), np.sin(theta_rad)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def test_yaw_rotation_equivariance_and_invariants() -> None:
    rng = np.random.default_rng(SEED)
    mat = rng.normal(size=(2, 2))
    iso0, sym0, skew0 = decompose_tensor(mat)

    for deg in (0.0, 17.5, 90.0, 180.0, -73.2):
        r = rotation_2d(np.deg2rad(deg))
        mat_rot = r @ mat @ r.T
        iso1, sym1, skew1 = decompose_tensor(mat_rot)

        assert np.allclose(iso1, r @ iso0 @ r.T, atol=1e-12)
        assert np.allclose(sym1, r @ sym0 @ r.T, atol=1e-12)
        assert np.allclose(skew1, r @ skew0 @ r.T, atol=1e-12)
        assert np.isclose(np.trace(mat_rot), np.trace(mat), atol=1e-12)
        assert np.isclose(np.linalg.norm(sym1), np.linalg.norm(sym0), atol=1e-12)
        assert np.isclose(np.linalg.norm(skew1), np.linalg.norm(skew0), atol=1e-12)


def test_unit_scaling_consistency_kw_to_w() -> None:
    rng = np.random.default_rng(SEED)
    base = rng.normal(size=(2, 2))
    scale = 1e3  # kW -> W
    iso_a, sym_a, skew_a = decompose_tensor(scale * base)
    iso_b, sym_b, skew_b = decompose_tensor(base)

    assert np.allclose(iso_a, scale * iso_b, rtol=1e-12, atol=1e-12)
    assert np.allclose(sym_a, scale * sym_b, rtol=1e-12, atol=1e-12)
    assert np.allclose(skew_a, scale * skew_b, rtol=1e-12, atol=1e-12)


def test_sheaf_no_cross_block_leakage() -> None:
    rng = np.random.default_rng(SEED)
    # Block-diagonal 4x4 state tensor representing two disconnected turbine clusters
    b1 = rng.normal(size=(2, 2))
    b2 = rng.normal(size=(2, 2))
    t0 = np.block([[b1, np.zeros((2, 2))], [np.zeros((2, 2)), b2]])
    t1 = t0.copy()
    t1[2:, 2:] = rng.normal(size=(2, 2)) * 50.0  # perturb cluster 2 only

    r4 = np.block([[rotation_2d(0.41), np.zeros((2, 2))], [np.zeros((2, 2)), rotation_2d(-0.77)]])
    y0 = r4 @ t0 @ r4.T
    y1 = r4 @ t1 @ r4.T

    # Cluster 1 block must remain bit-exact within floating-point tolerance
    assert np.allclose(y0[:2, :2], y1[:2, :2], atol=1e-12)
    assert np.allclose(y0[:2, 2:], 0.0, atol=1e-12)
    assert np.allclose(y1[2:, :2], 0.0, atol=1e-12)


def main() -> int:
    test_yaw_rotation_equivariance_and_invariants()
    test_unit_scaling_consistency_kw_to_w()
    test_sheaf_no_cross_block_leakage()
    print("TENSOR_EQUIVARIANCE_ALL_PASSED (3/3, SEED=42)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
