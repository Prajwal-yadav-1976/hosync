import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import paper_figures as pf  # noqa: E402
from hosync.empirical import SYM_LAM1_RATIO_MAX  # noqa: E402
from hosync.observables import S_GRID  # noqa: E402

DOCS = Path(__file__).resolve().parents[1] / "docs"


def test_f4_and_f5_are_caption_free_and_reproducible(tmp_path):
    blobs = []
    for name in ("a", "b"):
        pf.draw_all(DOCS, tmp_path / name)
        blobs.append(
            [
                (tmp_path / name / f"{stem}.pdf").read_bytes()
                for stem in ("F4_heterogeneity", "F6_empirical")
            ]
        )
        for stem in ("F4_heterogeneity", "F6_empirical"):
            assert (tmp_path / name / f"{stem}.png").stat().st_size > 0
    assert blobs[0] == blobs[1]
    for blob in blobs[0]:
        assert b"CreationDate" not in blob
        assert b"budget sumB" not in blob


def test_draw_all_skips_figures_whose_inputs_are_missing(tmp_path):
    pf.draw_all(tmp_path / "no_docs", tmp_path / "figs")
    assert list((tmp_path / "figs").iterdir()) == []


def test_heterogeneity_tables_cover_every_family_and_both_normalizations():
    tab = pf.heterogeneity_tables(DOCS)
    con, part_b, sym = tab["contrast"], tab["partB"], tab["sym"]
    assert set(con["variant"]) == {"sumB_mean", "sumB_sym"}
    assert set(con["cond"]) == set(pf.FAMILIES)
    assert set(con["N"]) == {996, 2004}
    assert set(part_b["N"]) == {tab["N"]}
    for fam in pf.FAMILIES:
        assert len(part_b[part_b["cond"] == fam]) == 6
    narrow = con[(con["variant"] == "sumB_sym") & con["cond"].isin(["hom", "uni2", "poi", "nb0.5"])]
    assert narrow["frac_peripheral_all"].max() == 0.0
    hom = sym[sym["cond_label"] == "hom comono"]
    assert hom["one_minus_c2"].abs().max() < 1e-9
    matched = sym[sym["cond_label"].str.endswith("comono")]
    assert matched["lam1_over_lam2_max_sumB_sym"].max() < SYM_LAM1_RATIO_MAX
    indep = sym[sym["cond_label"] == "nb1.0 indep"]
    assert indep["one_minus_c2"].min() > 10 * matched["one_minus_c2"].max()


def test_empirical_tables_agree_across_the_scan_null_and_inspect_outputs():
    tab = pf.empirical_tables(DOCS)
    curves, samples, sign, bound = (tab[k] for k in ("curves", "samples", "sign", "bound"))
    gallery = curves["science-gallery"]
    assert len(gallery["R"]) == len(S_GRID) == len(gallery["zeta"])
    cells = [sign[k] for k in ("A+B+", "A+B-", "A-B+", "A-B-")]
    assert sum(cells) == gallery["N"]
    assert cells.count(0) == 1
    exact = bound["exact"]["sumB_mean"]
    assert float(np.max(gallery["R"])) == pytest.approx(exact["R_max"], abs=5e-4)
    assert float(np.max(gallery["zeta"])) == pytest.approx(exact["zeta_max"], abs=5e-4)
    assert samples.groupby("mode").size().to_dict() == {
        "binned": 200,
        "both": 100,
        "free": 200,
        "triadic": 100,
    }
    for key, _ in pf.TRIALS:
        trial = bound["bounds"][key]["sumB_mean"]
        assert trial["R_max"] >= exact["R_max"]
        assert trial["zeta_max"] >= exact["zeta_max"]
