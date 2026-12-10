"""Pure-Rust #![no_std] nonparametric statistics & rank-based inference (corehub.nonparam)."""

from corehub._nonparam import (
    RankEProcess,
    asymmetric_orientation,
    azadkia_chatterjee_tn,
    chatterjee_xi,
    fast_theil_sen,
    friedman_test,
    kendall_tau_b,
    macro_f1_balanced_acc,
    mann_whitney_u_auc,
    mcnemar_test,
    nemenyi_cd,
    runs_test,
    spatial_median,
    spearman_rho,
    wilcoxon_signed_rank,
)

__all__ = [
    "RankEProcess",
    "chatterjee_xi",
    "asymmetric_orientation",
    "azadkia_chatterjee_tn",
    "fast_theil_sen",
    "spatial_median",
    "runs_test",
    "friedman_test",
    "nemenyi_cd",
    "wilcoxon_signed_rank",
    "mann_whitney_u_auc",
    "mcnemar_test",
    "spearman_rho",
    "kendall_tau_b",
    "macro_f1_balanced_acc",
]
