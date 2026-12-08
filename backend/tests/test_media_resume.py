from app.ingestion.extractors.media_extractor import media_windows, merge_media_checkpoint


def _segments():
    return [
        {"start": 0, "end": 10, "text": "intro"},
        {"start": 61, "end": 70, "text": "middle"},
        {"start": 121, "end": 130, "text": "end"},
    ]


def test_media_windows_are_chronological_and_stable():
    windows = media_windows(list(reversed(_segments())), window_seconds=60)
    assert [[item["text"] for item in window] for window in windows] == [["intro"], ["middle"], ["end"]]


def test_media_checkpoint_resumes_after_completed_window_without_duplicates():
    saved = []
    checkpoint = {
        "last_completed_window_index": 0,
        "last_completed_timestamp_sec": 10,
        "extracted_segments": [{"start": 0, "end": 10, "text": "intro"}],
    }
    result = merge_media_checkpoint(_segments(), checkpoint, saved.append)
    assert [item["text"] for item in result] == ["intro", "middle", "end"]
    assert [entry["last_completed_window_index"] for entry in saved] == [1, 2]
    assert len(result) == 3
