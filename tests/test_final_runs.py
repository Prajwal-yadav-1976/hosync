import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import final_runs as fr  # noqa: E402
from hosync.observables import block_indicator, lowest_eigs, normalized_layers  # noqa: E402
from hosync.runner import append_rows, load_keys  # noqa: E402
from hosync.structures import higher_order_sbm, two_block_partition  # noqa: E402


def test_threshold_lanczos_matches_direct_laplacian():
    row = fr.run_threshold(240, 6, 2, 0, False)
    ss = np.random.SeedSequence([fr.BASE_SEED, fr.TAGS["threshold"], 240, 6, 2, 0])
    h = higher_order_sbm(two_block_partition(240), fr.K1, fr.K1_IN, 6, row["alpha_block"], seed=ss)
    _, b = normalized_layers(h, "mean")
    w, v = lowest_eigs(b, 3, vectors=True)
    assert row["lam2_B"] == pytest.approx(w[1], abs=1e-9)
    assert row["lam3_B"] == pytest.approx(w[2], abs=1e-9)
    assert row["ov_B_u2"] == pytest.approx(abs(v[:, 1] @ block_indicator(h.blocks2)), abs=1e-6)
    assert row["lam1_A2"] == pytest.approx(12.0)


def test_quick_tasks_cover_every_part_and_resume(tmp_path):
    for part in fr.RUNNERS:
        fields, types = fr.KEYS[part]
        tasks = fr.tasks_for(part, fr.QUICK, True)
        rows = [fr.RUNNERS[part](*t, True) for t in tasks]
        path = tmp_path / f"{part}.csv"
        append_rows(path, rows)
        assert load_keys(path, fields, types) == set(tasks)


def test_append_rows_refuses_unknown_columns(tmp_path):
    path = tmp_path / "x.csv"
    append_rows(path, [{"a": 1}])
    with pytest.raises(SystemExit, match="older version"):
        append_rows(path, [{"a": 2, "b": 3}])


def test_main_parts_keep_their_grids_and_seeds():
    assert fr.MAIN_PARTS == ("threshold", "axis1", "axis2")
    assert len(fr.tasks_for("threshold", fr.FULL, False)) == 6 * 11 * (16 + 8 + 8 + 4 + 4)
    assert len(fr.tasks_for("axis1", fr.FULL, False)) == 6 * 21 * 8
    assert len(fr.tasks_for("axis2", fr.FULL, False)) == 4 * 3 * 11 * 8
    row = fr.run_threshold(240, 6, 2, 0, False)
    assert row["offset"] == fr.OFFSETS[2]
    assert row["alpha_block"] == pytest.approx(fr.alpha_c_exact(6) + fr.OFFSETS[2])


def test_fine_grids_and_task_counts():
    assert fr.FINE_OFFSETS[0] == -0.04
    assert fr.FINE_OFFSETS[-1] == 0.06
    assert len(fr.FINE_OFFSETS) == 21
    assert np.allclose(np.diff(fr.FINE_OFFSETS), 0.005)
    assert fr.FINE_RATIOS[0] == 0.4
    assert fr.FINE_RATIOS[20] == 0.9
    assert fr.FINE_RATIOS[-1] == 1.3
    assert len(fr.FINE_RATIOS) == 29
    assert len(fr.tasks_for("threshold_fine", fr.FULL, False)) == 6 * 21 * (16 + 8 + 8 + 8 + 8)
    assert len(fr.tasks_for("axis1_fine", fr.FULL, False)) == 6 * 29 * 8
    assert max(r * fr.alpha_c_exact(k) for r in fr.FINE_RATIOS for k in fr.K2_VALUES) < 1.0


def test_fine_rows_use_their_own_seeds_and_carry_the_endpoint_columns():
    fine = fr.run_threshold_fine(240, 6, 8, 0, False)
    main = fr.run_threshold(240, 6, 5, 0, False)
    assert fine["offset"] == 0.0
    assert main["offset"] == 0.0
    assert fine["alpha_block"] == pytest.approx(main["alpha_block"])
    assert set(fine) == set(main)
    assert fine["lam2_A2"] != main["lam2_A2"]
    row = fr.run_axis1_fine(204, 6, 1, 0, True)
    assert row["alpha_over_alpha_c"] == fr.FINE_RATIOS[10]
    assert row["alpha_block"] == pytest.approx(fr.FINE_RATIOS[10] * fr.alpha_c_exact(6))
    assert {"zeta_endpoint_mean", "zeta_endpoint_diag"} <= set(row)
    plain = fr.run_axis1(204, 6, 1, 0, True)
    assert not any(k.startswith("zeta_endpoint") for k in plain)
