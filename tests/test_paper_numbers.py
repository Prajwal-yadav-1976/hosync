import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import paper_numbers as pn  # noqa: E402


def test_agrees_uses_the_quoted_precision():
    assert pn.agrees("0.93", 0.9254)
    assert not pn.agrees("0.93", 0.9361)
    assert pn.agrees("-0.021", -0.0208)
    assert pn.agrees("1056", 1056.0)
    assert pn.agrees("<0.003", -0.0025)
    assert not pn.agrees("<0.003", 0.0032)
    assert pn.decimals("0.9998") == 4
    assert pn.decimals("43") == 0


def test_every_quoted_number_is_in_the_manuscript_and_matches_the_data():
    tex = pn.body()
    rows = pn.checks()
    assert len(rows) >= 90
    for fragment, pairs, source in rows:
        assert pn.squash(fragment) in tex, fragment
        for quoted, value in pairs:
            assert quoted.lstrip("-<") in fragment, (quoted, fragment)
            assert pn.agrees(quoted, float(value)), (fragment, quoted, float(value), source)


def test_every_decimal_number_in_the_manuscript_is_traced_or_a_parameter():
    tex = pn.body()
    params = pn.parameters()
    for fragment, _, _ in params:
        assert pn.squash(fragment) in tex, fragment
    assert pn.coverage(tex, pn.checks(), params) == []
