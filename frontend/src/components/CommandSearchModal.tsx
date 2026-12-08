import { useEffect, useMemo, useRef, useState } from 'react';
import type { StudyDeck, VaultDocument } from '../api/client';
import type { Section } from './WorkspaceShell';

type PaletteEntry = {
  id: string;
  label: string;
  meta: string;
  kind: 'Deck' | 'Document' | 'Page';
  section?: Section;
  docId?: string;
};

const WORKSPACE_PAGES: Array<{ label: string; section: Section; meta: string }> = [
  { label: 'Dashboard', section: 'dashboard', meta: 'Overview & recent decks' },
  { label: 'Study Studio', section: 'study', meta: 'Summary, MCQs, Flashcards & Viva' },
  { label: 'Documents & Uploads', section: 'vault', meta: 'Upload files & monitor pipeline' },
  { label: 'AI Tutor Chat', section: 'chat', meta: 'Grounded Q&A with citations' },
  { label: 'Telemetry & Analytics', section: 'analytics', meta: 'Stage latency, quota & CSV export' },
  { label: 'Conversation History', section: 'history', meta: 'Saved study chats' },
  { label: 'Settings & Engines', section: 'settings', meta: 'Cloud/local mode & preferences' },
];

export function CommandSearchModal({
  documents,
  studyDecks,
  onSelectDoc,
  onNavigate,
  close,
}: {
  documents: VaultDocument[];
  studyDecks: StudyDeck[];
  onSelectDoc: (id: string) => void;
  onNavigate: (section: Section) => void;
  close: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const [query, setQuery] = useState('');
  const [activeIdx, setActiveIdx] = useState(0);

  useEffect(() => {
    if (!dialog.current?.open) dialog.current?.showModal();
    inputRef.current?.focus();
  }, []);

  const entries = useMemo<PaletteEntry[]>(() => {
    const q = query.trim().toLowerCase();
    const deckEntries: PaletteEntry[] = studyDecks
      .filter(d => !q || d.title.toLowerCase().includes(q))
      .slice(0, 6)
      .map(d => ({
        id: `deck-${d.id}`,
        label: d.title,
        meta: `Subject Deck · ${d.source_documents.length} docs · ${d.study_stats.mcqs} MCQs`,
        kind: 'Deck',
        docId: d.id,
      }));

    const docEntries: PaletteEntry[] = documents
      .filter(d => !q || d.name.toLowerCase().includes(q))
      .slice(0, 8)
      .map(d => ({
        id: `doc-${d.id}`,
        label: d.name,
        meta: d.study_stats
          ? `${d.study_stats.mcqs} MCQs · ${d.study_stats.flashcards} Cards${d.access_group === 'shared' ? ` · Shared (${d.my_role})` : ''}`
          : `${d.chunks} indexed chunks`,
        kind: 'Document',
        docId: d.id,
      }));

    const pageEntries: PaletteEntry[] = WORKSPACE_PAGES
      .filter(p => !q || p.label.toLowerCase().includes(q) || p.meta.toLowerCase().includes(q))
      .map(p => ({
        id: `page-${p.section}`,
        label: p.label,
        meta: p.meta,
        kind: 'Page',
        section: p.section,
      }));

    return [...deckEntries, ...docEntries, ...pageEntries].slice(0, 12);
  }, [query, documents, studyDecks]);

  useEffect(() => {
    setActiveIdx(prev => Math.min(prev, Math.max(0, entries.length - 1)));
  }, [entries.length]);

  function activate(entry?: PaletteEntry) {
    if (!entry) return;
    close();
    if (entry.docId) {
      onSelectDoc(entry.docId);
    } else if (entry.section) {
      onNavigate(entry.section);
    }
  }

  return (
    <dialog
      ref={dialog}
      onClose={close}
      aria-label="Quick command search"
      className="card modal w-[min(94vw,38rem)] p-0 overflow-hidden"
    >
      <div className="border-b border-white/10 p-3.5">
        <div className="flex items-center gap-2.5">
          <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" className="shrink-0 text-teal-200" aria-hidden="true">
            <circle cx="11" cy="11" r="7" />
            <path d="m20 20-4-4" />
          </svg>
          <input
            ref={inputRef}
            className="w-full bg-transparent text-sm text-white placeholder:text-slate-400 focus:outline-none"
            placeholder="Search documents, Subject Study Decks, or workspace pages..."
            aria-label="Search documents, study decks, or pages"
            value={query}
            onChange={e => { setQuery(e.target.value); setActiveIdx(0); }}
            onKeyDown={e => {
              if (e.key === 'ArrowDown') {
                e.preventDefault();
                setActiveIdx(i => Math.min(entries.length - 1, i + 1));
              } else if (e.key === 'ArrowUp') {
                e.preventDefault();
                setActiveIdx(i => Math.max(0, i - 1));
              } else if (e.key === 'Enter') {
                e.preventDefault();
                activate(entries[activeIdx]);
              }
            }}
          />
          <button type="button" onClick={close} className="nav-button py-1 px-2 text-xs">Esc</button>
        </div>
      </div>

      <ul role="listbox" className="max-h-80 divide-y divide-white/5 overflow-y-auto p-2">
        {entries.length === 0 ? (
          <li className="px-3 py-6 text-center text-sm text-slate-400">No matching documents, decks, or pages.</li>
        ) : (
          entries.map((entry, idx) => (
            <li key={entry.id} role="option" aria-selected={idx === activeIdx}>
              <button
                type="button"
                onClick={() => activate(entry)}
                onMouseEnter={() => setActiveIdx(idx)}
                className={`flex w-full items-center justify-between gap-3 rounded-xl px-3 py-2.5 text-left transition ${
                  idx === activeIdx ? 'bg-teal-400/20 text-white' : 'text-slate-200 hover:bg-white/[0.06]'
                }`}
              >
                <div className="min-w-0">
                  <p className="truncate text-sm font-semibold">{entry.label}</p>
                  <p className="truncate text-xs text-slate-400">{entry.meta}</p>
                </div>
                <span className="shrink-0 rounded-full border border-white/15 bg-white/[0.06] px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-teal-200">
                  {entry.kind}
                </span>
              </button>
            </li>
          ))
        )}
      </ul>

      <div className="flex items-center justify-between border-t border-white/10 px-4 py-2 text-[11px] text-slate-400">
        <span>↑ ↓ to navigate · Enter to open</span>
        <span>Ctrl + K</span>
      </div>
    </dialog>
  );
}
