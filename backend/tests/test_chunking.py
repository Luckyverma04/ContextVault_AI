import pytest

from app.services.chunking import merge_segments


def seg(start, end, text="word"):
    return {"start": start, "end": end, "text": text}


def test_empty_input():
    assert merge_segments([]) == []


def test_blank_segments_are_ignored():
    assert merge_segments([seg(0, 5, "  "), seg(5, 10, "")]) == []


def test_short_video_becomes_single_chunk_with_exact_timestamps():
    chunks = merge_segments([seg(0.0, 5.36, "hello"), seg(5.36, 9.0, "world")], 45, 10)
    assert chunks == [{"start": 0.0, "end": 9.0, "text": "hello world"}]


def test_windows_cover_target_length_and_keep_real_timestamps():
    segments = [seg(i * 5, i * 5 + 5, f"s{i}") for i in range(30)]  # 150 seconds
    chunks = merge_segments(segments, target_seconds=45, overlap_seconds=0)
    assert chunks[0]["start"] == 0 and chunks[0]["end"] == 45
    assert chunks[-1]["end"] == 150
    for c in chunks[:-1]:
        assert c["end"] - c["start"] >= 45


def test_overlap_repeats_trailing_context():
    segments = [seg(i * 5, i * 5 + 5, f"s{i}") for i in range(30)]
    chunks = merge_segments(segments, target_seconds=45, overlap_seconds=10)
    assert chunks[1]["start"] < chunks[0]["end"]              # windows overlap
    assert chunks[1]["start"] >= chunks[0]["end"] - 10        # but only by ~overlap_seconds


def test_every_segment_is_covered():
    segments = [seg(i * 3, i * 3 + 3, f"s{i}") for i in range(50)]
    text = " ".join(c["text"] for c in merge_segments(segments, 20, 6))
    for i in range(50):
        assert f"s{i}" in text.split()


def test_always_makes_progress_with_huge_overlap():
    segments = [seg(i, i + 1, f"s{i}") for i in range(40)]
    chunks = merge_segments(segments, target_seconds=10, overlap_seconds=9.9)
    assert chunks[-1]["end"] == 40  # terminated and reached the end


def test_unsorted_input_is_sorted():
    chunks = merge_segments([seg(5, 10, "second"), seg(0, 5, "first")])
    assert chunks[0]["text"] == "first second"


@pytest.mark.parametrize("target,overlap", [(0, 0), (-1, 0), (10, -1), (10, 10), (10, 11)])
def test_invalid_parameters(target, overlap):
    with pytest.raises(ValueError):
        merge_segments([seg(0, 1)], target, overlap)
