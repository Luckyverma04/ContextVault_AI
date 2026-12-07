import { useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import type { AiConfig, AiMode, VaultDocument } from '../api/client';
import { EngineSelector } from './EngineSelector';

const BUILD_STEPS = [
  'Sampling key passages across selected files',
  'Synthesizing cross-document takeaways & definitions',
  'Generating MCQs, 3D flashcards & viva prep',
] as const;

export function SubjectDeckModal({
  documents,
  aiMode,
  aiConfig,
  onChangeMode,
  onCreate,
  close,
}: {
  documents: VaultDocument[];
  aiMode: AiMode;
  aiConfig: AiConfig | null;
  onChangeMode: (mode: AiMode) => void;
  onCreate: (title: string, fileIds: string[], mode: AiMode) => Promise<void>;
  close: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const readyDocs = documents.filter(d => d.status === 'indexed');
  const [title, setTitle] = useState('');
  const [selectedIds, setSelectedIds] = useState<string[]>(() => readyDocs.slice(0, 2).map(d => d.id));
  const [busy, setBusy] = useState(false);
  const [stepIdx, setStepIdx] = useState(0);
  const [error, setError] = useState('');

  useEffect(() => {
    if (!dialog.current?.open) dialog.current?.showModal();
  }, []);

  useEffect(() => {
    if (!busy) return;
    const timer = window.setInterval(() => {
      setStepIdx(prev => (prev + 1) % BUILD_STEPS.length);
    }, 1800);
    return () => window.clearInterval(timer);
  }, [busy]);

  function toggleDoc(id: string) {
    setSelectedIds(prev => {
      if (prev.includes(id)) return prev.filter(item => item !== id);
      if (prev.length >= 5) return prev;
      return [...prev, id];
    });
  }

  async function submit(e: FormEvent) {
    e.preventDefault();
    const cleanedTitle = title.trim();
    if (!cleanedTitle) {
      setError('Enter a subject or exam title for this deck.');
      return;
    }
    if (selectedIds.length < 2 || selectedIds.length > 5) {
      setError('Select between 2 and 5 indexed documents to combine.');
      return;
    }
    setBusy(true);
    setError('');
    try {
      await onCreate(cleanedTitle, selectedIds, aiMode);
      close();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Could not build Subject Study Deck.');
    } finally {
      setBusy(false);
    }
  }

  return (
    <dialog
      ref={dialog}
      onClose={busy ? undefined : close}
      aria-labelledby="deck-modal-title"
      className="card modal w-[min(94vw,38rem)] max-h-[90vh] overflow-auto"
    >
      <div className="flex items-start justify-between gap-4 border-b border-white/10 pb-3">
        <div>
          <p className="text-xs font-semibold uppercase tracking-wider text-teal-200">Cross-Document Synthesis</p>
          <h2 id="deck-modal-title" className="text-xl font-semibold text-white">Combine Docs into Subject Deck</h2>
        </div>
        <button type="button" className="nav-button py-1.5 text-xs" disabled={busy} onClick={() => dialog.current?.close()}>
          Close
        </button>
      </div>

      <form className="mt-4 space-y-4" onSubmit={submit}>
        <label className="block text-sm text-slate-200">
          Subject / Exam Title
          <input
            className="field mt-1.5 w-full"
            placeholder="e.g., OS Midterm Prep, Distributed Systems Final"
            value={title}
            disabled={busy}
            maxLength={160}
            onChange={e => setTitle(e.target.value)}
            required
          />
        </label>

        <div className="space-y-2">
          <div className="flex items-center justify-between text-sm">
            <span className="font-medium text-slate-200">Select 2–5 Indexed Documents</span>
            <span className={`rounded-full border px-2.5 py-0.5 text-xs font-semibold ${
              selectedIds.length >= 2 && selectedIds.length <= 5
                ? 'border-emerald-300/35 bg-emerald-400/15 text-emerald-200'
                : 'border-amber-300/35 bg-amber-400/15 text-amber-200'
            }`}>
              {selectedIds.length} / 5 selected
            </span>
          </div>

          {readyDocs.length < 2 ? (
            <p className="empty text-xs">You need at least 2 indexed documents in your Vault to create a Subject Study Deck.</p>
          ) : (
            <div className="max-h-52 space-y-1.5 overflow-auto pr-1">
              {readyDocs.map(doc => {
                const checked = selectedIds.includes(doc.id);
                const disabledCheck = !checked && selectedIds.length >= 5;
                return (
                  <label
                    key={doc.id}
                    className={`flex cursor-pointer items-center justify-between gap-3 rounded-xl border p-2.5 text-sm transition ${
                      checked
                        ? 'border-teal-300/45 bg-teal-400/15 text-teal-50'
                        : 'border-white/10 bg-white/[0.04] text-slate-200 hover:border-white/25'
                    } ${disabledCheck ? 'opacity-50 cursor-not-allowed' : ''}`}
                  >
                    <span className="flex min-w-0 items-center gap-2.5">
                      <input
                        type="checkbox"
                        className="h-4 w-4 accent-teal-400"
                        checked={checked}
                        disabled={busy || disabledCheck}
                        onChange={() => toggleDoc(doc.id)}
                      />
                      <span className="truncate font-medium">{doc.name}</span>
                    </span>
                    <span className="shrink-0 text-xs text-slate-400">{doc.chunks} chunks</span>
                  </label>
                );
              })}
            </div>
          )}
        </div>

        <EngineSelector mode={aiMode} onChange={onChangeMode} aiConfig={aiConfig} disabled={busy} compact />

        {busy && (
          <div className="surface-row flex items-center gap-3 border-teal-300/30 bg-teal-500/10" role="status">
            <span className="h-4 w-4 shrink-0 animate-spin rounded-full border-2 border-teal-200 border-t-transparent" />
            <div className="min-w-0 text-xs text-teal-100">
              <p className="font-semibold">Synthesizing Subject Study Deck…</p>
              <p className="text-teal-200/80">{BUILD_STEPS[stepIdx]}</p>
            </div>
          </div>
        )}

        {error && (
          <p role="alert" className="rounded-xl border border-rose-300/25 bg-rose-500/10 p-3 text-xs text-rose-200">
            {error}
          </p>
        )}

        <div className="flex items-center justify-end gap-2 border-t border-white/10 pt-3">
          <button type="button" className="nav-button" disabled={busy} onClick={() => dialog.current?.close()}>
            Cancel
          </button>
          <button
            type="submit"
            className="primary"
            disabled={busy || readyDocs.length < 2 || selectedIds.length < 2 || !title.trim()}
          >
            {busy ? 'Synthesizing Deck…' : 'Generate Subject Deck'}
          </button>
        </div>
      </form>
    </dialog>
  );
}
