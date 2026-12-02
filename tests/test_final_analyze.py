import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import final_analyze as fa  # noqa: E402
import final_runs as fr  # noqa: E402
from hosync.runner import append_rows  # noqa: E402


def test_intercept_fit_recovers_a_line_and_its_standard_error():
    n = np.array([1008.0, 2016.0, 4032.0, 8064.0, 16128.0])
    a, se, b = fa.intercept_fit(n, 0.3 + 0.7 * n ** (-1.0 / 3.0), 1.0 / 3.0)
    assert a == pytest.approx(0.3, abs=1e-12)
    assert b == pytest.approx(0.7, abs=1e-10)
    assert se == pytest.approx(0.0, abs=1e-10)
    rng = np.random.default_rng(5)
    y = 0.3 + 0.7 * n ** (-1.0 / 3.0) + 0.01 * rng.standard_normal(5)
    a, se, b = fa.intercept_fit(n, y, 1.0 / 3.0)
    coef, cov = np.polyfit(n ** (-1.0 / 3.0), y, 1, cov=True)
    assert (b, a) == pytest.approx(tuple(coef))
    assert se == pytest.approx(float(np.sqrt(cov[1, 1])))
    assert np.isnan(fa.intercept_fit(n[:2], y[:2], 0.5)[1])


def test_zero_intercept_and_its_point_count():
    x = np.linspace(0.3, 0.5, 11)
    y = np.clip(4.0 * (x - 0.36), 0.0, None)
    assert fa.zero_intercept(x, y) == pytest.approx(0.36)
    assert fa.zero_intercept_points(y) == int(((y >= 0.05) & (y <= 0.5)).sum())
    assert np.isnan(fa.zero_intercept(x, np.zeros_like(x)))
    assert fa.zero_intercept_points(np.zeros_like(x)) == 0


def test_first_below_and_cv():
    x = np.array([0.0, 0.1, 0.2, 0.3])
    y = np.array([1.0, 0.8, 0.4, 0.3])
    assert fa.first_below(x, y, 0.5) == pytest.approx(0.175)
    assert np.isnan(fa.first_below(x, y, 0.1))
    assert np.isnan(fa.first_below(x, y, 2.0))
    assert fa.cv_percent(np.array([1.0, 1.0, 1.0])) == pytest.approx(0.0)
    assert fa.cv_percent(np.array([1.0, 3.0])) == pytest.approx(100.0 * np.sqrt(2.0) / 2.0)
    assert np.isnan(fa.cv_percent(np.array([1.0])))


def test_axis1_decay_recovers_a_planted_linear_law():
    import pandas as pd

    rows = []
    for k2 in (4, 9, 25):
        for alpha in np.round(np.arange(0.0, 1.0, 0.05), 2):
            rec = {"k2": k2, "alpha_block": alpha}
            r = max(1.0 - alpha / fa.alpha_rq(k2), 0.05)
            for v in fa.VARIANTS:
                rec[f"R_max_{v}"] = 2.0 * r
            rows.append(rec)
    decay, collapse = fa.axis1_decay(pd.DataFrame(rows))
    assert len(decay) == 3 * len(fa.VARIANTS)
    assert decay["linear_rms"].max() < 1e-12
    assert (decay["alpha_at_R_max"] == 0.0).all()
    assert np.allclose(decay["R_alpha0"], 2.0)
    assert np.allclose(decay["half_raw"], 0.5 * decay["alpha_rq"], atol=1e-9)
    best = collapse[collapse["scale"] == "alpha_rq"]
    assert best["linear_rms_c1"].max() < 1e-12
    assert np.allclose(best["linear_best_c"], 1.0)
    assert best["half_raw_cv_percent"].max() < 1e-6
    other = collapse[collapse["scale"] == "alpha_c_poisson"]
    assert other["linear_rms_c1"].min() > 0.05


def test_axis1_all_four_finds_the_contiguous_range():
    import pandas as pd

    rows = []
    for k2, cut in ((4, 0.2), (9, -1.0)):
        for alpha in (0.0, 0.1, 0.2, 0.3):
            for rep in range(4):
                rec = {"k2": k2, "alpha_block": alpha, "rep": rep, "ov_B_u2": 0.0}
                good = alpha <= cut or (alpha == 0.3 and k2 == 4 and rep == 0)
                for i, v in enumerate(fa.VARIANTS):
                    rec[f"R_max_{v}"] = 1.0
                    rec[f"zeta_max_{v}"] = (0.1 + 0.01 * i) if good else (-0.05 + 0.01 * i)
                rows.append(rec)
    means, _ = fa.axis1_tables(pd.DataFrame(rows))
    four = fa.axis1_all_four(means).set_index("k2")
    assert four.loc[4, "alpha_points_all_four"] == 3
    assert four.loc[4, "alpha_last_all_four"] == pytest.approx(0.2)
    assert four.loc[4, "zeta_min4_alpha0"] == pytest.approx(0.1)
    assert four.loc[4, "fraction_one_step_later"] == pytest.approx(0.25)
    assert four.loc[9, "alpha_points_all_four"] == 0
    assert np.isnan(four.loc[9, "alpha_last_all_four"])
    assert four.loc[9, "zeta_min4_largest"] == pytest.approx(-0.05)
    assert four.loc[9, "fraction_all_four_anywhere_max"] == 0.0


def test_crossing_is_nan_when_the_grid_does_not_bracket_it():
    x = np.array([0.0, 0.1, 0.2, 0.3])
    assert fa.crossing(x, np.array([0.1, 0.3, 0.7, 0.9]), 0.5) == pytest.approx(0.15)
    assert np.isnan(fa.crossing(x, np.array([0.6, 0.7, 0.8, 0.9]), 0.5))
    assert np.isnan(fa.crossing(x, np.array([0.1, 0.2, 0.3, 0.4]), 0.5))
    assert fa.crossing(x, np.array([0.6, 0.4, 0.6, 0.7]), 0.5) == pytest.approx(0.15)


def test_axis2_tables_onset_regression_and_column_names():
    import pandas as pd

    rng = np.random.default_rng(3)
    rows = []
    for p in (0.0, 0.05, 0.1, 0.15):
        for rep in range(4):
            sin2 = 4.0 * p * (1.0 - p) + 0.001 * rep
            r = 2.0 * sin2 + 0.06
            rec = {
                "alpha_block": 0.9,
                "k2": 12,
                "p": p,
                "rep": rep,
                "sin2_A_B": sin2,
                "R_max_cell_ritz": (r + 0.018) / 0.9 + 0.001 * rng.random(),
                "R_max_two_mode": r,
            }
            good = p >= 0.1 or (p == 0.05 and rep == 0)
            for i, v in enumerate(fa.VARIANTS):
                rec[f"R_max_{v}"] = r
                rec[f"zeta_max_{v}"] = (0.2 + 0.1 * i) if good else -0.1
            rows.append(rec)
    means, fits, pooled = fa.axis2_tables(pd.DataFrame(rows))
    assert "R_max_at_p05" not in fits.columns
    f = fits.iloc[0]
    assert f["min_p_all_realizations_zeta_pos"] == pytest.approx(0.1)
    assert f["p_grid_step"] == pytest.approx(0.05)
    assert f["fraction_one_step_below_min_p"] == pytest.approx(0.25)
    assert f["zeta_pos_at_p0"] == 0.0
    assert f["R_max_at_p_half"] == pytest.approx(means["R_max_sumB_mean"].iloc[-1])
    assert f["zeta_max_sumB_diag_at_p_half"] == pytest.approx(0.3)
    assert f["bound_ge_R_count"] == 16
    assert f["bound_minus_R_min"] > 0
    assert f["reg_slope"] == pytest.approx(0.9, abs=0.01)
    assert f["reg_intercept"] == pytest.approx(-0.018, abs=0.01)
    assert f["reg_R2"] > 0.999
    assert f["R2_cell_bound_vs_R"] < f["reg_R2"]
    assert pooled.iloc[0]["instances"] == 16
    assert pooled.iloc[0]["reg_slope"] == pytest.approx(f["reg_slope"])


def test_fine_tables_from_quick_runs(tmp_path):
    import pandas as pd

    rng = np.random.default_rng(0)
    assert fa.fine_tables(tmp_path, pd.DataFrame(), rng) == {}
    for part in ("axis1", "threshold_fine", "axis1_fine"):
        rows = [fr.RUNNERS[part](*t, True) for t in fr.tasks_for(part, fr.QUICK, True)]
        append_rows(tmp_path / f"{part}.csv", rows)
    a = pd.read_csv(tmp_path / "axis1.csv")
    out = fa.fine_tables(tmp_path, a, rng)
    assert set(out) == {
        "threshold_fine_per_N",
        "threshold_fine_fits",
        "axis1_fine_means",
        "axis1_fine_decay",
        "axis1_fine_collapse",
        "axis1_fine_endpoint",
    }
    means = out["axis1_fine_means"]
    n_alpha = len(fr.ALPHA_GRID[::5]) + len(fr.fine_ratios(True))
    assert len(means) == n_alpha
    assert (means["reps"] == 1).all()
    assert means["alpha_block"].is_monotonic_increasing
    assert means["alpha_block"].iloc[0] == 0.0
    decay = out["axis1_fine_decay"]
    assert len(decay) == len(fa.VARIANTS)
    assert (decay["R_alpha0"] > 0).all()
    end = out["axis1_fine_endpoint"]
    assert len(end) == len(fr.fine_ratios(True))
    assert set(end["all_four_endpoint"]) <= {0.0, 1.0}
    assert len(out["threshold_fine_per_N"]) == 1
    assert out["threshold_fine_per_N"]["alpha_c_split"].iloc[0] == pytest.approx(0.41342, abs=1e-5)


def test_axis1_checks_on_planted_values():
    import pandas as pd

    rows = []
    for k2 in (4, 25):
        edge = 2.0 - (1.0 + 2.0 * np.sqrt(2.0 * (k2 - 1.0))) / k2
        for alpha in (0.0, 0.05, 0.9):
            for rep in range(2):
                rows.append(
                    {
                        "k2": k2,
                        "alpha_block": alpha,
                        "rep": rep,
                        "ov_A_u1": 0.99 + 0.001 * rep,
                        "lam2_A": 0.09,
                        "rq_B_u2": 2.0 * (1.0 - alpha) + (0.01 if rep else -0.01),
                        "lam2_B": edge + 0.002 if alpha < 0.5 else 0.1,
                    }
                )
    c = fa.axis1_checks(pd.DataFrame(rows)).set_index("k2")
    assert c.loc[4, "instances"] == 6
    assert c.loc[4, "instances_below"] == 4
    assert c.loc[25, "ov_A_u1_min"] == pytest.approx(0.99)
    assert c.loc[25, "ov_A_u1_max"] == pytest.approx(0.991)
    assert c.loc[4, "rq_dev_mean"] == pytest.approx(0.0, abs=1e-12)
    assert c.loc[4, "rq_dev_sd"] == pytest.approx(0.01 * np.sqrt(6.0 / 5.0))
    assert c.loc[25, "lam2B_minus_edge_mean"] == pytest.approx(0.002)
    assert c.loc[25, "lam2B_minus_edge_max"] == pytest.approx(0.002)
