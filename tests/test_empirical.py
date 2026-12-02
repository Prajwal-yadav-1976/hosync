from pathlib import Path

import numpy as np
import pytest

from hosync.empirical import (
    build_two_layer,
    load_benson_labeled,
    load_xgi_json,
    two_layer_observables,
)

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def mini():
    return load_benson_labeled(FIX / "mini-school", "mini-school")


def test_benson_loader_dedups_and_drops_singletons(mini):
    counts, labels = mini
    assert counts[(0, 1)] == 2
    assert counts[(0, 1, 2)] == 2
    assert all(len(e) >= 2 for e in counts)
    assert (2,) not in counts
    assert labels.tolist() == [0] * 6 + [1] * 6 + [0]


def test_xgi_hif_loader_counts_multiplicity():
    counts = load_xgi_json(FIX / "mini-hif.json")
    assert counts[(1, 2)] == 2
    assert counts[(2, 3, 4)] == 1


def test_two_layer_restricts_to_common_connected_nodes(mini):
    counts, labels = mini
    tl = build_two_layer(counts, labels)
    assert tl.n_nodes == 12
    assert 12 not in tl.node_ids.tolist()
    assert np.all(tl.edges < tl.n_nodes)
    assert np.all(tl.triangles < tl.n_nodes)
    assert len(tl.triangles) == 14
    assert tl.labels.tolist() == [0] * 6 + [1] * 6


def test_two_layer_observables(mini):
    counts, labels = mini
    obs = two_layer_observables(build_two_layer(counts, labels))
    assert obs["lam2_A"] > 0 and obs["lam2_B"] > 0
    for key, val in obs.items():
        if key.startswith("R_"):
            assert val >= -1e-9, key
    for key in ("class_span_v2_A", "class_span_v2_B", "class_span_v2_L05"):
        assert 0.0 <= obs[key] <= 1.0 + 1e-12
    assert obs["n_classes"] == 2


def test_weighted_layers_use_multiplicity(mini):
    counts, labels = mini
    tl = build_two_layer(counts, labels, weighted=True)
    assert tl.edge_weights.max() == 2
    assert tl.triangle_weights.max() == 2


@pytest.mark.parametrize("min_k2", [1, 2, 3])
def test_min_k2_core(mini, min_k2):
    counts, labels = mini
    tl = build_two_layer(counts, labels, min_k2=min_k2)
    k2 = np.bincount(tl.triangles.ravel(), minlength=tl.n_nodes)
    assert k2.min() >= min_k2
    assert np.bincount(tl.edges.ravel(), minlength=tl.n_nodes).min() >= 1


def test_min_k2_too_high_raises(mini):
    counts, labels = mini
    with pytest.raises(ValueError):
        build_two_layer(counts, labels, min_k2=4)
