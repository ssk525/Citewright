"""Turning documents into chunks: headings, chunk sizes, and repairs to PDF text."""

from citewright.parsing import _is_heading, parse, split_text

# A small paper: an abstract, one long section, and references that must be dropped.
PAPER = (
    """# Abstract
We present a network for restoring images. It improves on earlier work in quality.

# 3.1. Channel Attention
Global average pooling squeezes each channel to one value. """
    + "A gate rescales it. " * 60
    + """

# References
[1] Somebody. A paper about something else entirely, published in some year.
"""
)


def test_sections_chunks_and_references(tmp_path):
    path = tmp_path / "paper.md"
    path.write_text(PAPER, encoding="utf-8")
    chunks = parse(path, parent_chars=600, child_chars=200)
    assert {c.section for c in chunks} == {"Abstract", "3.1. Channel Attention"}  # no References
    assert all(len(c.text) <= 200 and len(c.parent) <= 600 for c in chunks)  # sizes respected
    assert all(c.text in c.parent for c in chunks)  # each child lies inside its parent
    assert len({c.parent_index for c in chunks}) > 2  # the long section became several parents


def test_split_keeps_every_word_even_without_sentences():
    text = "word " * 500
    pieces = split_text(text.strip(), 100)
    assert all(len(p) <= 100 for p in pieces)
    assert " ".join(pieces).split() == text.split()


def test_headings():
    assert _is_heading("3.2. Network Architecture")
    assert _is_heading("2.2. Perceptual loss function")
    assert _is_heading("IV. Experiments")
    # Lines that match the heading pattern but are a table row, a figure label or a list item.
    assert not _is_heading("2 Bicubic 28.42 0.8104 26.00 0.7027")
    assert not _is_heading("32.6 PSNR (dB)")
    assert not _is_heading("7. In the area of denoising, see the earlier work")
    assert not _is_heading("4 we then apply the filter")


def test_ligatures_and_split_headings_are_repaired(tmp_path):
    path = tmp_path / "paper.txt"
    path.write_text(
        # "\ufb01" is the single "fi" ligature character that PDFs often contain.
        "2.1\nNetwork Design\nEach \ufb01lter is applied to the image in its turn.",
        "utf-8",
    )
    (chunk,) = parse(path, 600, 200)
    assert chunk.section == "2.1 Network Design"
    assert "filter" in chunk.text


def test_only_broken_words_lose_their_hyphen(tmp_path):
    path = tmp_path / "paper.txt"
    path.write_text(
        "We use second-order terms. The second-\norder terms help the net-\nwork.", "utf-8"
    )
    (chunk,) = parse(path, 600, 200)
    assert chunk.text == "We use second-order terms. The second-order terms help the network."
