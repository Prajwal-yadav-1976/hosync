"""Hypergraph generators: two-block higher-order SBM with exact degrees."""

from hosync.structures.sbm import (
    ALPHA_GRID,
    GenerationError,
    HigherOrderSBM,
    cross_order_degree_correlation,
    downward_closed_fraction,
    higher_order_sbm,
    random_within_block_probability,
    split_in_block,
    swap_partition,
    two_block_partition,
    verify,
)

__all__ = [
    "ALPHA_GRID",
    "GenerationError",
    "HigherOrderSBM",
    "cross_order_degree_correlation",
    "downward_closed_fraction",
    "higher_order_sbm",
    "random_within_block_probability",
    "split_in_block",
    "swap_partition",
    "two_block_partition",
    "verify",
]
