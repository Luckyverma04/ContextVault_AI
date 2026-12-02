import pytest

from app.ingestion.chunker import chunk_units
from app.ingestion.models import Locator, TextUnit


def page(n, text):
    return TextUnit(text, Locator(page_start=n, page_end=n))


def test_empty_and_blank_input():
    assert chunk_units([]) == []
    assert chunk_units([TextUnit("   "), TextUnit("")]) == []


def test_small_document_is_one_chunk_spanning_all_pages():
    chunks = chunk_units([page(1, "alpha"), page(2, "beta")], 1000, 100)
    assert len(chunks) == 1
    text, loc = chunks[0]
    assert text == "alpha\n\nbeta" and (loc.page_start, loc.page_end) == (1, 2)


def test_splits_at_target_and_keeps_page_locators():
    units = [page(i, f"page{i} " + "word " * 40) for i in range(1, 7)]  # ~220 chars each
    chunks = chunk_units(units, target_chars=500, overlap_chars=0)
    assert len(chunks) >= 3
    assert all(len(t) <= 500 for t, _ in chunks)
    assert chunks[0][1].page_start == 1
    assert chunks[-1][1].page_end == 6


def test_overlap_repeats_trailing_text():
    units = [page(i, f"unit{i} " + "filler " * 30) for i in range(1, 5)]
    chunks = chunk_units(units, target_chars=500, overlap_chars=60)
    assert len(chunks) >= 2
    tail_of_first = chunks[0][0][-30:].split()[-1]
    assert tail_of_first in chunks[1][0]


def test_every_word_survives():
    words = [f"w{i}" for i in range(2000)]
    units = [TextUnit(" ".join(words[i : i + 50])) for i in range(0, 2000, 50)]
    out = " ".join(t for t, _ in chunk_units(units, 400, 40)).split()
    assert set(words) <= set(out)


def test_oversized_paragraph_is_split_at_sentence_boundaries():
    sentence = "This is a fairly ordinary sentence about nothing. "
    chunks = chunk_units([TextUnit(sentence * 60)], target_chars=300, overlap_chars=0)
    assert len(chunks) > 5 and all(len(t) <= 300 for t, _ in chunks)
    assert all(t.endswith(".") for t, _ in chunks)


def test_oversized_text_without_spaces_is_still_split():
    chunks = chunk_units([TextUnit("x" * 2500)], target_chars=1000, overlap_chars=0)
    assert [len(t) for t, _ in chunks] == [1000, 1000, 500]


def test_no_chunk_consists_only_of_overlap():
    words = [f"w{i}" for i in range(400)]
    chunks = chunk_units([TextUnit(" ".join(words))], target_chars=300, overlap_chars=100)
    seen: set[str] = set()
    for text, _ in chunks:
        fresh = set(text.split()) - seen
        assert fresh, "chunk added no new content (it is only overlap)"
        seen |= set(text.split())
    assert seen == set(words)


def test_large_overlap_terminates():
    units = [TextUnit("lorem ipsum dolor sit amet " * 20) for _ in range(20)]
    chunks = chunk_units(units, target_chars=200, overlap_chars=199)
    assert 0 < len(chunks) < 5000


def test_non_latin_text():
    text = "नमस्ते दुनिया। यह एक परीक्षण वाक्य है। " * 40
    chunks = chunk_units([TextUnit(text)], 200, 20)
    assert len(chunks) > 1 and all("नमस्ते" in t or "परीक्षण" in t for t, _ in chunks)


@pytest.mark.parametrize("target,overlap", [(0, 0), (-5, 0), (100, -1), (100, 100), (100, 200)])
def test_invalid_parameters(target, overlap):
    with pytest.raises(ValueError):
        chunk_units([TextUnit("hello")], target, overlap)
