import matplotlib.pyplot as plt

from hosync.plotting import new_figure, panel_label, save_manuscript_and_preview


def test_manuscript_pdf_is_saved_before_the_caption_is_added(tmp_path, monkeypatch):
    fig, axes = new_figure(2, width=2.0, height=1.5)
    axes[0].plot([0, 1], [0, 1])
    panel_label(axes[0], "(a)")
    assert axes[0].get_title(loc="left") == "(a)"
    seen = []
    original = fig.savefig

    def record(path, *args, **kwargs):
        seen.append((str(path).rsplit(".", 1)[-1], len(fig.texts)))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(fig, "savefig", record)
    save_manuscript_and_preview(fig, tmp_path / "F0_test", "caption with N = 12")
    assert seen == [("pdf", 0), ("png", 1)]
    assert (tmp_path / "F0_test.pdf").stat().st_size > 0
    assert (tmp_path / "F0_test.png").stat().st_size > 0
    assert b"caption with N" not in (tmp_path / "F0_test.pdf").read_bytes()
    assert not plt.fignum_exists(fig.number)


def test_manuscript_pdf_is_reproducible(tmp_path):
    blobs = []
    for name in ("a", "b"):
        fig, axes = new_figure(1, width=2.0, height=1.5)
        axes[0].plot([0, 1], [1, 0])
        save_manuscript_and_preview(fig, tmp_path / name, "caption")
        blobs.append((tmp_path / f"{name}.pdf").read_bytes())
    assert blobs[0] == blobs[1]
    assert b"CreationDate" not in blobs[0]
