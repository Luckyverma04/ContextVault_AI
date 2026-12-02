# legacy/

The original prototype scripts, kept unchanged so nothing is lost and the history is preserved.
They still run from the **repository root** (they read `videos/`, `audios/`, `jsons/`):

    python legacy/process_video.py
    python legacy/create_chunks.py
    python legacy/read_chunks.py
    python legacy/process_incoming.py

New work lives in `backend/`. The legacy scripts are superseded by `python -m app.cli` and will be
removed once the platform reaches feature parity.
