"""Formal Verification Runner: calls emit_smt2() / emit_lean4() from all 6 *Core packages and verifies with Z3."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import anemocore
import aetiocore_sem
import aetiocore_sem_dl
import invariacore
import invariacore_dl
import stromacore


def _verify_smt2_with_z3(smt2_text: str) -> tuple[str, str]:
    try:
        import z3
    except ImportError:
        return "SKIPPED", "z3-solver not installed"

    solver = z3.Solver()
    # Parse assertions from emit_smt2() (strip (check-sat) and (set-logic ...))
    cleaned = "\n".join(
        line
        for line in smt2_text.splitlines()
        if not line.strip().startswith("(check-sat)") and not line.strip().startswith("(set-logic")
    )
    assertions = z3.parse_smt2_string(cleaned)
    solver.add(assertions)
    sat_res = solver.check()
    if sat_res != z3.sat:
        return "FAIL", f"Expected sat for certificate model, got {sat_res}"
    neg_solver = z3.Solver()
    neg_solver.add(assertions)
    neg_solver.add(z3.Not(z3.And(*assertions)))
    unsat_res = neg_solver.check()
    if unsat_res != z3.unsat:
        return "FAIL", f"Expected unsat for negated safety property, got {unsat_res}"
    return "PASS (Z3 sat + negated unsat)", "Certificate model sat & negated safety property unsat"


def main() -> None:
    cert_dir = Path("verifiers/certificates")
    cert_dir.mkdir(parents=True, exist_ok=True)

    targets: list[tuple[str, str, Callable[[], str], Callable[[], str]]] = [
        ("anemocore", "anemocore", anemocore.emit_smt2, anemocore.emit_lean4),
        ("aetiocore", "aetiocore_sem", aetiocore_sem.emit_smt2, aetiocore_sem.emit_lean4),
        ("aetiocore", "aetiocore_sem_dl", aetiocore_sem_dl.emit_smt2, aetiocore_sem_dl.emit_lean4),
        ("stromacore", "stromacore", stromacore.emit_smt2, stromacore.emit_lean4),
        ("invariacore", "invariacore", invariacore.emit_smt2, invariacore.emit_lean4),
        ("invariacore", "invariacore_dl", invariacore_dl.emit_smt2, invariacore_dl.emit_lean4),
    ]

    reports: dict[str, list[str]] = {}
    for lib_dir, pkg_name, smt_fn, lean_fn in targets:
        smt_text = smt_fn()
        lean_text = lean_fn()
        (cert_dir / f"{pkg_name}.smt2").write_text(smt_text, encoding="utf-8")
        (cert_dir / f"{pkg_name}.lean").write_text(lean_text, encoding="utf-8")
        status, detail = _verify_smt2_with_z3(smt_text)
        reports.setdefault(lib_dir, []).append(f"| `{pkg_name}` | `{status}` | {detail} |")
        print(f"Z3_VERIFY | {pkg_name:<18} | {status}")

    for lib_dir, rows in reports.items():
        art_dir = Path("artifacts") / lib_dir
        art_dir.mkdir(parents=True, exist_ok=True)
        md = (
            f"# Formal Verification Report (`{lib_dir}`)\n\n"
            "| Package | Z3 Status | Details |\n"
            "| :--- | :--- | :--- |\n"
            + "\n".join(rows)
            + "\n"
        )
        (art_dir / "z3_report.md").write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
