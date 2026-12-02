"""Universal file ingestion (Phase 2A: TXT, PDF text, DOCX text; Phase 2B: CSV, XLSX, audio, video).

The legacy video pipeline (`extract` -> `transcribe` -> `embed` -> `ask`) is untouched; this
package adds an independent `ingest` path that writes into the same index.
"""
