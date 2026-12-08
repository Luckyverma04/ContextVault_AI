import { lazy, memo, Suspense, useEffect, useMemo, useState } from 'react';
import type { FormEvent } from 'react';
import type {
  AiConfig, AiMode, AskInsideResponse, AudioInterviewPrefetchResponse, AudioInterviewStartResponse, AudioInterviewTurnResponse, DocumentTechProfile, JdQuestionsResponse, Message, Source, StudyDeck, StudyFlashcard, StudyKit, StudyLanguage, StudyMcq, StudyProgress, StudyViva, VaultDocument, VivaEvaluation, WeakSpotDrillResponse,
} from '../api/client';
import { CitationMessage } from './CitationPreview';
import { EngineSelector } from './EngineSelector';
import { BookFlip } from './BookFlip';
import { AskInsideDrawer } from './AskInsideDrawer';

const AudioInterviewPanel = lazy(() => import('./AudioInterviewPanel').then(m => ({ default: m.AudioInterviewPanel })));
const JdQuestionPanel = lazy(() => import('./JdQuestionPanel').then(m => ({ default: m.JdQuestionPanel })));

type StudyTab = 'summary' | 'quiz' | 'flashcards' | 'viva' | 'audio' | 'jd' | 'tutor';

const TABS: { id: StudyTab; label: string }[] = [
  { id: 'summary', label: 'Summary & Notes' },
  { id: 'quiz', label: 'Quiz Mode' },
  { id: 'flashcards', label: '3D Flashcards' },
  { id: 'viva', label: 'Viva & Interview' },
  { id: 'audio', label: '🎙 AI Audio Interview' },
  { id: 'jd', label: '🎯 JD Questions' },
  { id: 'tutor', label: 'AI Tutor Chat' },
];

export function StudyWorkspace({
  documents,
  studyDecks,
  activeDocId,
  onSelectDoc,
  onOpenCreateDeck,
  onDeleteDeck,
  onOpenShare,
  onExportKit,
  studyKit,
  kitStatus,
  kitError,
  kitLoading,
  regenerating,
  progress,
  aiMode,
  aiConfig,
  language = 'auto',
  onChangeLanguage,
  onChangeMode,
  onRegenerate,
  onForceRestart,
  onSaveProgress,
  onEvaluateViva,
  onLoadTechProfile,
  onStartAudioInterview,
  onPrefetchAudioInterview,
  onAudioInterviewTurn,
  onTranscribeAudio,
  onGenerateJdQuestions,
  onAskInside,
  weakSpotDrill,
  drillLoading,
  drillError,
  onStartWeakSpotDrill,
  onExitWeakSpotDrill,
  onOpenCitation,
  messages,
  asking,
  draft,
  pendingQuestion,
  onAskTutor,
}: {
  documents: VaultDocument[];
  studyDecks: StudyDeck[];
  activeDocId: string;
  onSelectDoc: (id: string) => void;
  onOpenCreateDeck: () => void;
  onDeleteDeck: (deckId: string) => void;
  onOpenShare?: () => void;
  onExportKit: (format: 'md' | 'csv') => Promise<void>;
  studyKit: StudyKit | null;
  kitStatus: string;
  kitError?: string | null;
  kitLoading: boolean;
  regenerating: boolean;
  progress: StudyProgress;
  aiMode: AiMode;
  aiConfig: AiConfig | null;
  language?: StudyLanguage;
  onChangeLanguage?: (lang: StudyLanguage) => void;
  onChangeMode: (mode: AiMode) => void;
  onRegenerate: () => void;
  onForceRestart?: () => void;
  onSaveProgress: (update: Partial<StudyProgress> & { quiz_score?: number; quiz_total?: number }) => void;
  onEvaluateViva: (item: StudyViva, userAnswer: string) => Promise<VivaEvaluation>;
  onLoadTechProfile: (docId: string) => Promise<DocumentTechProfile>;
  onStartAudioInterview: (docId: string, payload: { tech_tags: string[]; role_focus?: string; jd_text?: string; difficulty: 'Easy' | 'Medium' | 'Hard' }) => Promise<AudioInterviewStartResponse>;
  onPrefetchAudioInterview?: (docId: string, payload: { current_question: string; last_user_answer?: string; last_verdict?: string; tech_tags: string[]; jd_text?: string; history: Array<{ question: string; answer: string }>; difficulty: 'Easy' | 'Medium' | 'Hard' }) => Promise<AudioInterviewPrefetchResponse>;
  onAudioInterviewTurn: (docId: string, payload: { question: string; expected_points: string[]; user_answer: string; tech_tags: string[]; jd_text?: string; history: Array<{ question: string; answer: string }>; difficulty: 'Easy' | 'Medium' | 'Hard'; eval_only?: boolean }) => Promise<AudioInterviewTurnResponse>;
  onTranscribeAudio?: (blob: Blob) => Promise<{ text: string; engine: string }>;
  onGenerateJdQuestions: (docId: string, payload: { jd_text: string; difficulty: 'Easy' | 'Medium' | 'Hard' }) => Promise<JdQuestionsResponse>;
  onAskInside: (payload: { docId: string; context_type: string; question_text: string; user_follow_up: string; model_answer?: string; user_answer?: string }) => Promise<AskInsideResponse>;
  weakSpotDrill: WeakSpotDrillResponse | null;
  drillLoading: boolean;
  drillError: string | null;
  onStartWeakSpotDrill: () => void;
  onExitWeakSpotDrill: () => void;
  onOpenCitation: (source: Source) => void;
  messages: Message[];
  asking: boolean;
  draft: string;
  pendingQuestion: string;
  onAskTutor: (question: string, scopedToDoc: boolean) => void;
}) {
  const [tab, setTab] = useState<StudyTab>('summary');
  const [exportOpen, setExportOpen] = useState(false);
  const [exportBusy, setExportBusy] = useState(false);
  const [exportNotice, setExportNotice] = useState('');

  const activeDeck = studyDecks.find(d => d.id === activeDocId) ?? null;
  const activeDoc = documents.find(d => d.id === activeDocId) ?? null;
  const activeTitle = activeDeck?.title ?? activeDoc?.name ?? '';
  const activeRole = activeDeck?.my_role ?? activeDoc?.my_role ?? 'owner';
  const isViewerOnly = activeRole === 'viewer';
  const isSubjectDeck = Boolean(activeDeck);

  const weakSpotCount =
    (progress.missed_mcqs?.length ?? 0) +
    ((progress.needs_review_cards ?? progress.review_card_ids)?.length ?? 0) +
    Object.values(progress.viva_scores ?? {}).filter(v => v.score < 7).length;

  function launchWeakSpotDrill() {
    setTab('quiz');
    onStartWeakSpotDrill();
  }

  async function handleExport(kind: 'md' | 'csv' | 'pdf') {
    if (!studyKit || exportBusy) return;
    setExportOpen(false);
    if (kind === 'pdf') {
      setExportNotice('Print dialog opened');
      window.setTimeout(() => setExportNotice(''), 3000);
      window.print();
      return;
    }
    setExportBusy(true);
    try {
      await onExportKit(kind);
      setExportNotice(`Downloaded .${kind}`);
      window.setTimeout(() => setExportNotice(''), 3000);
    } finally {
      setExportBusy(false);
    }
  }

  if (!documents.length && !studyDecks.length) {
    return (
      <section className="card space-y-4 text-center py-12">
        <h1 className="text-2xl font-semibold">Study Workspace</h1>
        <p className="empty mx-auto max-w-lg">
          Upload a PDF, lecture video, audio recording, or notes in the Vault to auto-generate your Summary, MCQs, 3D Flashcards, and Viva Prep Kit.
        </p>
        <div>
          <a href="#vault" className="primary">Upload study material</a>
        </div>
      </section>
    );
  }

  return (
    <div className="space-y-5">
      <header className="card no-print space-y-4 border-white/15 bg-gradient-to-br from-slate-900/75 via-teal-950/35 to-slate-900/75">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="min-w-0 flex-1 space-y-1.5">
            <div className="flex flex-wrap items-center gap-2">
              <p className="text-xs font-semibold uppercase tracking-wider text-teal-200">
                {isSubjectDeck ? 'Multi-Document Subject Study Deck' : 'Smart Study & Interview Prep Engine'}
              </p>
              {exportNotice && (
                <span className="rounded-full border border-emerald-300/40 bg-emerald-400/15 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-200">
                  ✓ {exportNotice}
                </span>
              )}
            </div>
            <div className="flex flex-wrap items-center gap-2.5">
              <select
                aria-label="Select study document or deck"
                className="field max-w-full font-semibold sm:min-w-[18rem]"
                value={activeDocId}
                onChange={e => onSelectDoc(e.target.value)}
              >
                {studyDecks.length > 0 && (
                  <optgroup label="Subject Study Decks">
                    {studyDecks.map(deck => (
                      <option key={deck.id} value={deck.id}>📚 {deck.title} ({deck.source_documents.length} docs)</option>
                    ))}
                  </optgroup>
                )}
                {documents.length > 0 && (
                  <optgroup label="Single Documents">
                    {documents.map(doc => (
                      <option key={doc.id} value={doc.id}>{doc.name}</option>
                    ))}
                  </optgroup>
                )}
              </select>
              {documents.filter(d => d.status === 'indexed').length >= 2 && (
                <button type="button" className="nav-button py-2 text-xs border-cyan-300/30 bg-cyan-400/10 text-cyan-100 hover:bg-cyan-400/20" onClick={onOpenCreateDeck}>
                  + Combine Docs into Subject Deck
                </button>
              )}
              {isViewerOnly && (
                <span className="status-badge" data-status="PROCESSING" title="Shared with you as read-only viewer">
                  👁 Viewer (Read-Only)
                </span>
              )}
              {studyKit && (
                <span className="status-badge" data-status="READY">
                  {studyKit.provider === 'local' ? '🔒 Local Vault' : '⚡ Turbo Cloud'} · {studyKit.mcqs.length} MCQs · {studyKit.flashcards.length} Cards · {studyKit.viva_questions.length} Viva
                </span>
              )}
              {progress.best_quiz_pct !== undefined && (
                <span className="rounded-full border border-violet-300/30 bg-violet-400/15 px-3 py-1 text-xs font-semibold text-violet-200">
                  Best Quiz: {progress.best_quiz_pct}%
                </span>
              )}
              {weakSpotCount > 0 && studyKit && (
                <button
                  type="button"
                  disabled={drillLoading}
                  onClick={launchWeakSpotDrill}
                  className="rounded-full border border-amber-300/35 bg-amber-400/15 px-3 py-1 text-xs font-semibold text-amber-100 transition hover:border-amber-300/60 hover:bg-amber-400/25 disabled:opacity-50"
                >
                  🎯 {weakSpotCount} Weak Spot{weakSpotCount === 1 ? '' : 's'} · Practice Drill
                </button>
              )}
            </div>

            {activeDeck && activeDeck.source_documents.length > 0 && (
              <div className="flex flex-wrap items-center gap-1.5 pt-1">
                <span className="text-[11px] font-medium text-slate-400">Sources:</span>
                {activeDeck.source_documents.map(src => (
                  <span key={src.id} className="rounded-md border border-white/10 bg-white/[0.05] px-2 py-0.5 text-[11px] text-slate-200">
                    {src.name}
                  </span>
                ))}
              </div>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2 shrink-0">
            {onChangeLanguage && (
              <select
                aria-label="Output language"
                className="field py-2 text-xs"
                value={language}
                onChange={e => onChangeLanguage(e.target.value as StudyLanguage)}
                title="Response & question generation language"
              >
                <option value="auto">🌐 Auto (Match Doc)</option>
                <option value="english">English</option>
                <option value="hinglish">Hinglish</option>
                <option value="hindi">हिन्दी (Hindi)</option>
              </select>
            )}
            <div className="relative">
              <button
                type="button"
                disabled={!studyKit || kitLoading || regenerating || exportBusy}
                aria-expanded={exportOpen}
                aria-haspopup="menu"
                onClick={() => setExportOpen(open => !open)}
                className="nav-button py-2.5 text-xs font-semibold"
              >
                {exportBusy ? 'Exporting…' : '⬇ Export Study Kit'}
              </button>
              {exportOpen && (
                <div role="menu" className="glass-pop absolute right-0 z-30 mt-2 w-60 space-y-1 p-2">
                  <button type="button" role="menuitem" className="side-link w-full text-left text-xs" onClick={() => void handleExport('md')}>
                    Download Markdown (.md)
                  </button>
                  <button type="button" role="menuitem" className="side-link w-full text-left text-xs" onClick={() => void handleExport('csv')}>
                    Download Anki Flashcards (.csv)
                  </button>
                  <button type="button" role="menuitem" className="side-link w-full text-left text-xs" onClick={() => void handleExport('pdf')}>
                    Print / Save as PDF
                  </button>
                </div>
              )}
            </div>

            {onOpenShare && (activeDoc || activeDeck) && (activeRole === 'owner' || activeRole === 'admin') && (
              <button
                type="button"
                className="nav-button py-2.5 text-xs font-semibold"
                onClick={onOpenShare}
              >
                Share
              </button>
            )}

            <button
              type="button"
              className="primary shrink-0"
              disabled={isViewerOnly || regenerating || kitLoading || (!activeDoc && !activeDeck)}
              onClick={onRegenerate}
            >
              {regenerating && <span className="h-4 w-4 animate-spin rounded-full border-2 border-slate-950 border-t-transparent" />}
              {regenerating ? 'Generating Kit…' : studyKit ? 'Regenerate Kit' : 'Generate Study Kit'}
            </button>

            {onForceRestart && studyKit && !isViewerOnly && (
              <button
                type="button"
                className="nav-button py-2.5 text-xs"
                disabled={regenerating || kitLoading}
                title="Clear partial checkpoints and rebuild fresh"
                onClick={onForceRestart}
              >
                Fresh Restart
              </button>
            )}

            {activeDeck && (activeRole === 'owner' || activeRole === 'admin') && (
              <button
                type="button"
                className="danger-button py-2.5 text-xs"
                disabled={regenerating}
                onClick={() => onDeleteDeck(activeDeck.id)}
              >
                Delete Deck
              </button>
            )}
          </div>
        </div>

        <nav className="flex flex-wrap gap-1.5 border-t border-white/10 pt-3" aria-label="Study workspace sections">
          {TABS.map(item => (
            <button
              key={item.id}
              type="button"
              aria-pressed={tab === item.id}
              onClick={() => setTab(item.id)}
              className={`rounded-xl px-3.5 py-2 text-sm font-medium transition-all ${
                tab === item.id
                  ? 'border border-teal-300/45 bg-teal-400/20 text-teal-50 shadow-lg shadow-teal-950/30'
                  : 'border border-transparent bg-white/[0.04] text-slate-300 hover:border-white/20 hover:bg-white/[0.08] hover:text-white'
              }`}
            >
              {item.label}
            </button>
          ))}
        </nav>
      </header>

      {(kitLoading || regenerating) && (
        <div className="space-y-4">
          <div className="card flex items-center gap-3 border-teal-300/25 bg-teal-500/10">
            <span className="h-4 w-4 animate-spin rounded-full border-2 border-teal-200 border-t-transparent" />
            <span className="text-sm text-teal-100">
              {regenerating
                ? `Building fresh summary, MCQs, flashcards & viva prep with ${aiMode === 'local' ? 'Local Vault Engine' : 'Turbo Cloud Engine'}…`
                : 'Loading study kit…'}
            </span>
          </div>
          <div className="grid gap-4 md:grid-cols-2">
            <div className="skeleton h-40" />
            <div className="skeleton h-40" />
          </div>
        </div>
      )}

      {!kitLoading && !regenerating && !studyKit && tab !== 'tutor' && tab !== 'audio' && tab !== 'jd' && (
        <section className="card space-y-4 text-center py-10">
          <h2 className="text-xl font-semibold">
            {kitStatus === 'generating' ? 'Study kit is generating in background…' : 'Study kit not generated yet'}
          </h2>
          {kitError && <p className="mx-auto max-w-xl rounded-xl border border-rose-300/25 bg-rose-500/10 p-3 text-sm text-rose-200">{kitError}</p>}
          <p className="text-sm text-slate-300">
            Click below to generate structured notes, 10–15 MCQs, 3D flashcards, and viva interview questions from {activeDoc?.name}.
          </p>
          <div className="mx-auto max-w-lg text-left">
            <EngineSelector mode={aiMode} onChange={onChangeMode} aiConfig={aiConfig} compact />
          </div>
          <div>
            <button type="button" className="primary" onClick={onRegenerate}>Generate Study Kit Now</button>
          </div>
        </section>
      )}

      {!kitLoading && !regenerating && studyKit && tab === 'summary' && (
        <div className="no-print"><SummaryPanel kit={studyKit} showSourceName={isSubjectDeck} onOpenCitation={onOpenCitation} /></div>
      )}

      {!kitLoading && !regenerating && studyKit && tab === 'quiz' && (
        <div className="no-print">
          <QuizPlayer
            docId={activeDocId}
            mcqs={studyKit.mcqs}
            showSourceName={isSubjectDeck}
            weakSpotDrill={weakSpotDrill}
            drillLoading={drillLoading}
            drillError={drillError}
            weakSpotCount={weakSpotCount}
            onStartWeakSpotDrill={onStartWeakSpotDrill}
            onExitWeakSpotDrill={onExitWeakSpotDrill}
            onAskInside={onAskInside}
            onOpenCitation={onOpenCitation}
            onRecordMissed={(missedIds, answeredIds) => onSaveProgress({ missed_mcqs: [...new Set([...(progress.missed_mcqs ?? []).filter(id => !answeredIds.includes(id)), ...missedIds])] })}
            onFinish={(score, total, missedIds, isDrill) => {
              if (isDrill) {
                // Generated drill questions are not the full quiz: never raise its best score.
                return;
              } else {
                onSaveProgress({ quiz_score: score, quiz_total: total, missed_mcqs: missedIds });
              }
            }}
          />
        </div>
      )}

      {!kitLoading && !regenerating && studyKit && tab === 'flashcards' && (
        <div className="no-print">
          <FlashcardDeck
            cards={studyKit.flashcards}
            showSourceName={isSubjectDeck}
            progress={progress}
            onSaveProgress={onSaveProgress}
            onOpenCitation={onOpenCitation}
          />
        </div>
      )}

      {!kitLoading && !regenerating && studyKit && tab === 'viva' && (
        <div className="no-print">
          <VivaPrepPanel
            docId={activeDocId}
            questions={studyKit.viva_questions}
            showSourceName={isSubjectDeck}
            progress={progress}
            onEvaluate={onEvaluateViva}
            onAskInside={onAskInside}
            onOpenCitation={onOpenCitation}
          />
        </div>
      )}

      {tab === 'audio' && activeDocId && (
        <div className="no-print">
          <Suspense fallback={<div className="skeleton h-48" />}>
            <AudioInterviewPanel
              docId={activeDocId}
              language={language}
              onLoadTechProfile={onLoadTechProfile}
              onStartInterview={payload => onStartAudioInterview(activeDocId, payload)}
              onPrefetchNext={onPrefetchAudioInterview ? payload => onPrefetchAudioInterview(activeDocId, payload) : undefined}
              onSubmitTurn={payload => onAudioInterviewTurn(activeDocId, payload)}
              onTranscribeAudio={onTranscribeAudio}
              onAskInside={onAskInside}
              onOpenCitation={onOpenCitation}
            />
          </Suspense>
        </div>
      )}

      {tab === 'jd' && activeDocId && (
        <div className="no-print">
          <Suspense fallback={<div className="skeleton h-48" />}>
            <JdQuestionPanel
              docId={activeDocId}
              docName={activeTitle}
              onGenerateJd={payload => onGenerateJdQuestions(activeDocId, payload)}
              onAskInside={onAskInside}
              onOpenCitation={onOpenCitation}
            />
          </Suspense>
        </div>
      )}

      {tab === 'tutor' && (
        <div className="no-print">
          <TutorChatPanel
            documentName={activeTitle}
            suggested={studyKit?.suggested_questions ?? []}
            messages={messages}
            asking={asking}
            draft={draft}
            pendingQuestion={pendingQuestion}
            aiMode={aiMode}
            aiConfig={aiConfig}
            onChangeMode={onChangeMode}
            onAsk={onAskTutor}
            onOpenCitation={onOpenCitation}
          />
        </div>
      )}

      {studyKit && tab !== 'tutor' && (
        <div className="no-print">
          <EngineSelector mode={aiMode} onChange={onChangeMode} aiConfig={aiConfig} compact />
        </div>
      )}

      {studyKit && <PrintableStudySheet title={activeTitle} kit={studyKit} sources={activeDeck?.source_documents} />}
    </div>
  );
}

function CitationPill({
  citation,
  showSourceName = false,
  onOpen,
}: {
  citation?: Source | null;
  showSourceName?: boolean;
  onOpen: (s: Source) => void;
}) {
  if (!citation) return null;
  const label = showSourceName && citation.title
    ? `from ${citation.title}${citation.locator_label ? ` · ${citation.locator_label}` : ''}`
    : (citation.locator_label || citation.title);
  return (
    <button
      type="button"
      onClick={() => onOpen(citation)}
      className="inline-flex items-center gap-1 rounded-lg border border-teal-300/30 bg-teal-400/10 px-2 py-0.5 text-xs font-medium text-teal-200 transition hover:border-teal-300/60 hover:bg-teal-400/20"
    >
      <span>[{citation.ref}]</span>
      <span className="max-w-52 truncate">{label}</span>
    </button>
  );
}

const SummaryPanel = memo(function SummaryPanel({ kit, showSourceName = false, onOpenCitation }: { kit: StudyKit; showSourceName?: boolean; onOpenCitation: (s: Source) => void }) {
  return (
    <div className="space-y-4">
      <section className="card-hover space-y-2">
        <h2 className="text-lg font-semibold text-teal-100">Executive Overview</h2>
        <p className="leading-relaxed text-slate-200">{kit.summary.overview || 'No overview available.'}</p>
      </section>

      <div className="grid gap-4 lg:grid-cols-2">
        <section className="card space-y-3">
          <h2 className="text-lg font-semibold text-cyan-100">Key Takeaways</h2>
          <ul className="space-y-2.5">
            {kit.summary.key_takeaways.map((point, idx) => (
              <li key={idx} className="surface-row flex items-start gap-2.5 text-sm text-slate-200">
                <span className="mt-0.5 grid h-5 w-5 shrink-0 place-items-center rounded-full bg-teal-400/20 text-xs font-bold text-teal-200">{idx + 1}</span>
                <span>{point}</span>
              </li>
            ))}
          </ul>
        </section>

        <section className="card space-y-3">
          <h2 className="text-lg font-semibold text-violet-200">Architecture, Formulas &amp; Highlights</h2>
          {kit.summary.highlights.length ? (
            <ul className="space-y-2.5">
              {kit.summary.highlights.map((item, idx) => (
                <li key={idx} className="surface-row text-sm text-slate-200">• {item}</li>
              ))}
            </ul>
          ) : <p className="empty">No technical formulas or highlights extracted.</p>}
        </section>
      </div>

      {kit.summary.definitions.length > 0 && (
        <section className="card space-y-3">
          <h2 className="text-lg font-semibold">Core Definitions</h2>
          <div className="grid gap-3 sm:grid-cols-2">
            {kit.summary.definitions.map((def, idx) => (
              <article key={idx} className="surface-row space-y-1.5">
                <div className="flex items-start justify-between gap-2">
                  <h3 className="font-semibold text-teal-200">{def.term}</h3>
                  <CitationPill citation={def.citation} showSourceName={showSourceName} onOpen={onOpenCitation} />
                </div>
                <p className="text-sm text-slate-300">{def.definition}</p>
              </article>
            ))}
          </div>
        </section>
      )}
    </div>
  );
});

function QuizPlayer({
  docId,
  mcqs,
  showSourceName = false,
  weakSpotDrill,
  drillLoading,
  drillError,
  weakSpotCount,
  onStartWeakSpotDrill,
  onExitWeakSpotDrill,
  onAskInside,
  onOpenCitation,
  onRecordMissed,
  onFinish,
}: {
  docId: string;
  mcqs: StudyMcq[];
  showSourceName?: boolean;
  weakSpotDrill: WeakSpotDrillResponse | null;
  drillLoading: boolean;
  drillError: string | null;
  weakSpotCount: number;
  onStartWeakSpotDrill: () => void;
  onExitWeakSpotDrill: () => void;
  onAskInside: (payload: { docId: string; context_type: string; question_text: string; user_follow_up: string; model_answer?: string }) => Promise<AskInsideResponse>;
  onOpenCitation: (s: Source) => void;
  onRecordMissed: (missedIds: string[], answeredIds: string[]) => void;
  onFinish: (score: number, total: number, missedIds: string[], isDrill: boolean) => void;
}) {
  const isDrillActive = Boolean(weakSpotDrill?.has_weak_spots && weakSpotDrill.mcqs.length > 0);
  const baseQuestions = isDrillActive ? weakSpotDrill!.mcqs : mcqs;

  const [testMode, setTestMode] = useState(false);
  const [queue, setQueue] = useState<StudyMcq[]>(baseQuestions);
  const [index, setIndex] = useState(0);
  const [answers, setAnswers] = useState<Record<string, number>>({});
  const [submitted, setSubmitted] = useState(false);
  const [showDrillCards, setShowDrillCards] = useState(true);

  useEffect(() => {
    setQueue(baseQuestions);
    setIndex(0);
    setAnswers({});
    setSubmitted(false);
  }, [baseQuestions]);

  if (!mcqs.length && !isDrillActive) return <p className="empty">No MCQs available for this document.</p>;

  const answeredCount = queue.filter(q => answers[q.id] !== undefined).length;
  const correctCount = queue.filter(q => answers[q.id] === q.correct_index).length;
  const missed = queue.filter(q => answers[q.id] !== undefined && answers[q.id] !== q.correct_index);

  function selectOption(q: StudyMcq, optIdx: number) {
    if (!testMode && answers[q.id] !== undefined) return;
    if (testMode && submitted) return;
    const next = { ...answers, [q.id]: optIdx };
    setAnswers(next);
    const nextMissed = queue.filter(item => next[item.id] !== undefined && next[item.id] !== item.correct_index);
    if (!testMode) {
      if (!isDrillActive) {
        onRecordMissed(nextMissed.map(item => item.id), Object.keys(next));
      }
      if (Object.keys(next).length === queue.length) {
        const score = queue.filter(item => next[item.id] === item.correct_index).length;
        onFinish(score, queue.length, nextMissed.map(item => item.id), isDrillActive);
      }
    }
  }

  function submitTest() {
    setSubmitted(true);
    onFinish(correctCount, queue.length, missed.map(item => item.id), isDrillActive);
  }

  function retryWeak() {
    if (!missed.length) return;
    setQueue(missed);
    setIndex(0);
    setAnswers({});
    setSubmitted(false);
  }

  function resetAll() {
    setQueue(baseQuestions);
    setIndex(0);
    setAnswers({});
    setSubmitted(false);
  }

  const current = queue[Math.min(index, queue.length - 1)];

  const renderCard = (q: StudyMcq, qNumber: number) => {
    const picked = answers[q.id];
    const showFeedback = testMode ? submitted : picked !== undefined;
    return (
      <article key={q.id} className="card space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs font-semibold uppercase tracking-wider text-teal-200">Question {qNumber} of {queue.length}</span>
          <div className="flex items-center gap-2">
            <span className="status-badge">{q.difficulty}</span>
            {showFeedback && <CitationPill citation={q.citation} showSourceName={showSourceName} onOpen={onOpenCitation} />}
          </div>
        </div>
        <h3 className="text-lg font-medium leading-snug text-white">{q.question}</h3>
        <div className="space-y-2">
          {q.options.map((opt, optIdx) => {
            const isSelected = picked === optIdx;
            const isCorrect = q.correct_index === optIdx;
            let tone = 'border-white/10 bg-white/[0.04] hover:border-white/25 hover:bg-white/[0.08]';
            if (showFeedback) {
              if (isCorrect) tone = 'border-emerald-300/60 bg-emerald-500/20 text-emerald-100';
              else if (isSelected) tone = 'border-rose-300/60 bg-rose-500/20 text-rose-100';
              else tone = 'border-white/10 bg-white/[0.02] opacity-65';
            } else if (isSelected) {
              tone = 'border-teal-300/60 bg-teal-500/20 text-teal-100';
            }
            return (
              <button
                key={optIdx}
                type="button"
                onClick={() => selectOption(q, optIdx)}
                className={`flex w-full items-start gap-3 rounded-xl border p-3.5 text-left text-sm transition-all ${tone}`}
              >
                <span className="grid h-6 w-6 shrink-0 place-items-center rounded-lg border border-white/15 bg-black/20 text-xs font-bold">
                  {String.fromCharCode(65 + optIdx)}
                </span>
                <span className="flex-1">{opt}</span>
              </button>
            );
          })}
        </div>
        {showFeedback && (
          <div className={`rounded-xl border p-3.5 text-sm ${picked === q.correct_index ? 'border-emerald-300/30 bg-emerald-500/10 text-emerald-100' : 'border-amber-300/30 bg-amber-500/10 text-amber-100'}`}>
            <p className="font-semibold">{picked === q.correct_index ? 'Correct!' : `Answer: Option ${String.fromCharCode(65 + q.correct_index)}`}</p>
            <p className="mt-1 text-slate-200">{q.explanation}</p>
          </div>
        )}
        <AskInsideDrawer
          docId={docId}
          contextType="quiz MCQ"
          questionText={q.question}
          modelAnswer={`Option ${String.fromCharCode(65 + q.correct_index)}: ${q.options[q.correct_index] ?? ''}. ${q.explanation}`}
          onAskInside={onAskInside}
          onOpenCitation={onOpenCitation}
        />
      </article>
    );
  };

  return (
    <div className="space-y-4">
      {isDrillActive && weakSpotDrill && (
        <section aria-label="Adaptive Weak-Spot Drill" className="card space-y-3 border-amber-300/35 bg-gradient-to-r from-amber-500/15 via-teal-500/10 to-slate-900/70">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2">
              <span className="rounded-full border border-amber-300/40 bg-amber-400/20 px-3 py-1 text-xs font-bold text-amber-100">
                🎯 Adaptive Weak-Spot Drill
              </span>
              <span className="text-xs text-slate-300">
                {weakSpotDrill.mcqs.length} targeted MCQs · {weakSpotDrill.flashcards.length} revision cards
              </span>
            </div>
            <button type="button" className="nav-button py-1 text-xs" onClick={onExitWeakSpotDrill}>
              ← Back to Full Quiz
            </button>
          </div>
          {weakSpotDrill.weak_topics.length > 0 && (
            <div className="flex flex-wrap gap-1.5">
              {weakSpotDrill.weak_topics.map((topic, idx) => (
                <span key={idx} className="rounded-lg border border-white/15 bg-white/[0.06] px-2.5 py-1 text-xs text-slate-200">
                  {topic}
                </span>
              ))}
            </div>
          )}
          {weakSpotDrill.flashcards.length > 0 && (
            <div className="border-t border-white/10 pt-2.5">
              <button
                type="button"
                className="text-xs font-semibold text-teal-200 hover:text-teal-100"
                onClick={() => setShowDrillCards(v => !v)}
              >
                {showDrillCards ? '▾ Hide Quick Revision Cards' : '▸ Show Quick Revision Cards'} ({weakSpotDrill.flashcards.length})
              </button>
              {showDrillCards && (
                <div className="mt-2.5 grid gap-2.5 md:grid-cols-2">
                  {weakSpotDrill.flashcards.map(card => (
                    <div key={card.id} className="surface-row space-y-1.5 text-xs">
                      <div className="flex items-start justify-between gap-2">
                        <p className="font-semibold text-amber-100">{card.front}</p>
                        <CitationPill citation={card.citation} onOpen={onOpenCitation} />
                      </div>
                      <p className="text-slate-300">{card.back}</p>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </section>
      )}

      {drillLoading && (
        <div className="card flex items-center gap-3 border-amber-300/30 bg-amber-500/10" role="status">
          <span className="h-4 w-4 animate-spin rounded-full border-2 border-amber-200 border-t-transparent" />
          <span className="text-sm text-amber-100">Building personalized Smart Weak-Spot Drill from your missed questions, flagged cards, and Viva scores…</span>
        </div>
      )}

      {drillError && (
        <p role="alert" className="rounded-xl border border-rose-300/25 bg-rose-500/10 p-3 text-sm text-rose-200">{drillError}</p>
      )}

      {weakSpotDrill && !weakSpotDrill.has_weak_spots && (
        <div className="card flex flex-wrap items-center justify-between gap-2 border-teal-300/25 bg-teal-500/10 text-sm text-teal-100">
          <span>{weakSpotDrill.message || 'No weak spots recorded yet.'}</span>
          <button type="button" className="nav-button py-1 text-xs" onClick={onExitWeakSpotDrill}>Dismiss</button>
        </div>
      )}

      <div className="card flex flex-wrap items-center justify-between gap-3 py-3.5">
        <div className="flex flex-wrap items-center gap-3 text-sm">
          <span className="font-semibold text-teal-200">
            Score: {(!testMode || submitted) ? `${correctCount} / ${queue.length}` : `${answeredCount} / ${queue.length} answered`}
          </span>
          <div className="flex rounded-xl border border-white/10 bg-slate-950/60 p-1">
            <button type="button" onClick={() => setTestMode(false)} className={`rounded-lg px-2.5 py-1 text-xs ${!testMode ? 'bg-teal-400/25 text-teal-100' : 'text-slate-300'}`}>Instant Feedback</button>
            <button type="button" onClick={() => setTestMode(true)} className={`rounded-lg px-2.5 py-1 text-xs ${testMode ? 'bg-teal-400/25 text-teal-100' : 'text-slate-300'}`}>Test Mode</button>
          </div>
        </div>
        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            disabled={drillLoading}
            onClick={onStartWeakSpotDrill}
            className="nav-button border-amber-300/35 bg-amber-400/15 text-xs font-semibold text-amber-100 hover:border-amber-300/60 hover:bg-amber-400/25"
          >
            🎯 Practice My Weak Spots{weakSpotCount > 0 ? ` (${weakSpotCount})` : ''}
          </button>
          {missed.length > 0 && (!testMode || submitted) && (
            <button type="button" className="nav-button text-xs border-amber-300/30 text-amber-200" onClick={retryWeak}>
              Retry Missed ({missed.length})
            </button>
          )}
          <button type="button" className="nav-button text-xs" onClick={resetAll}>Reset Quiz</button>
        </div>
      </div>

      {!testMode && current && (
        <>
          {renderCard(current, index + 1)}
          <div className="flex items-center justify-between gap-2">
            <button type="button" className="nav-button" disabled={index === 0} onClick={() => setIndex(i => i - 1)}>← Previous</button>
            <div className="flex flex-wrap justify-center gap-1.5">
              {queue.map((q, i) => {
                const picked = answers[q.id];
                const dot = picked === undefined ? 'bg-white/15' : picked === q.correct_index ? 'bg-emerald-400' : 'bg-rose-400';
                return (
                  <button key={q.id} type="button" aria-label={`Go to question ${i + 1}`} onClick={() => setIndex(i)}
                    className={`h-2.5 w-2.5 rounded-full transition ${dot} ${i === index ? 'ring-2 ring-teal-200 ring-offset-2 ring-offset-slate-950' : ''}`} />
                );
              })}
            </div>
            <button type="button" className="nav-button" disabled={index >= queue.length - 1} onClick={() => setIndex(i => i + 1)}>Next →</button>
          </div>
        </>
      )}

      {testMode && (
        <div className="space-y-4">
          {queue.map((q, i) => renderCard(q, i + 1))}
          {!submitted && (
            <div className="flex justify-end">
              <button type="button" className="primary" disabled={answeredCount === 0} onClick={submitTest}>
                Submit Test ({answeredCount}/{queue.length} answered)
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function FlashcardDeck({
  cards,
  showSourceName = false,
  progress,
  onSaveProgress,
  onOpenCitation,
}: {
  cards: StudyFlashcard[];
  showSourceName?: boolean;
  progress: StudyProgress;
  onSaveProgress: (update: Partial<StudyProgress>) => void;
  onOpenCitation: (s: Source) => void;
}) {
  const [filterMode, setFilterMode] = useState<'all' | 'review' | 'mastered'>('all');
  const [index, setIndex] = useState(0);
  const [flipped, setFlipped] = useState(false);

  const mastered = useMemo(() => new Set(progress.mastered_card_ids ?? []), [progress.mastered_card_ids]);
  const review = useMemo(() => new Set(progress.needs_review_cards ?? progress.review_card_ids ?? []), [progress.needs_review_cards, progress.review_card_ids]);

  const deck = useMemo(() => {
    if (filterMode === 'mastered') return cards.filter(c => mastered.has(c.id));
    if (filterMode === 'review') return cards.filter(c => review.has(c.id) || !mastered.has(c.id));
    return cards;
  }, [cards, filterMode, mastered, review]);

  useEffect(() => { setIndex(0); setFlipped(false); }, [filterMode, cards]);

  if (!cards.length) return <p className="empty">No flashcards available for this document.</p>;
  const current = deck[Math.min(index, Math.max(0, deck.length - 1))];

  function markCard(cardId: string, status: 'mastered' | 'review') {
    const nextMastered = new Set(mastered);
    const nextReview = new Set(review);
    if (status === 'mastered') {
      nextMastered.add(cardId);
      nextReview.delete(cardId);
    } else {
      nextReview.add(cardId);
      nextMastered.delete(cardId);
    }
    onSaveProgress({
      mastered_card_ids: Array.from(nextMastered),
      review_card_ids: Array.from(nextReview),
      needs_review_cards: Array.from(nextReview),
    });
    if (index < deck.length - 1) {
      setFlipped(false);
      setIndex(i => i + 1);
    }
  }

  return (
    <div className="space-y-4">
      <div className="card flex flex-wrap items-center justify-between gap-3 py-3.5">
        <div className="flex flex-wrap gap-1.5">
          {([
            ['all', `All (${cards.length})`],
            ['review', `Needs Review (${cards.filter(c => review.has(c.id) || !mastered.has(c.id)).length})`],
            ['mastered', `Mastered (${mastered.size})`],
          ] as const).map(([key, label]) => (
            <button key={key} type="button" onClick={() => setFilterMode(key)}
              className={`rounded-xl px-3 py-1.5 text-xs font-medium transition ${filterMode === key ? 'bg-teal-400/25 text-teal-100 border border-teal-300/40' : 'bg-white/5 text-slate-300 hover:bg-white/10'}`}>
              {label}
            </button>
          ))}
        </div>
        <span className="text-sm font-semibold text-teal-200">{deck.length ? `${index + 1} / ${deck.length}` : '0 / 0'}</span>
      </div>

      {!current ? (
        <p className="empty text-center">No cards match this filter yet.</p>
      ) : (
        <>
          <div className="flashcard-scene">
            <div
              role="button"
              tabIndex={0}
              aria-label={flipped ? 'Show flashcard front' : 'Flip flashcard to see answer'}
              onClick={() => setFlipped(v => !v)}
              onKeyDown={e => { if (e.key === ' ' || e.key === 'Enter') { e.preventDefault(); setFlipped(v => !v); } }}
              className={`flashcard-inner cursor-pointer select-none ${flipped ? 'is-flipped' : ''}`}
            >
              <div className="flashcard-face flashcard-front">
                <div className="flex items-center justify-between gap-2">
                  <span className="status-badge">{current.tag}</span>
                  <span className="text-xs text-slate-300">Click card to flip ↻</span>
                </div>
                <p className="my-4 text-center text-xl font-semibold leading-snug text-white sm:text-2xl">{current.front}</p>
                <div className="flex items-center justify-between text-xs text-slate-400">
                  <span>{mastered.has(current.id) ? '✓ Mastered' : review.has(current.id) ? '↻ Needs review' : 'Unreviewed'}</span>
                  <span>Front</span>
                </div>
              </div>

              <div className="flashcard-face flashcard-back">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold uppercase tracking-wider text-teal-200">Answer</span>
                  <div onClick={e => e.stopPropagation()}>
                    <CitationPill citation={current.citation} showSourceName={showSourceName} onOpen={onOpenCitation} />
                  </div>
                </div>
                <p className="my-4 text-center text-base leading-relaxed text-slate-100 sm:text-lg">{current.back}</p>
                <div className="flex items-center justify-between text-xs text-teal-200/80">
                  <span>Click to flip back</span>
                  <span>Back</span>
                </div>
              </div>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex gap-2">
              <button type="button" className="nav-button" disabled={index === 0} onClick={() => { setFlipped(false); setIndex(i => i - 1); }}>← Prev</button>
              <button type="button" className="nav-button" disabled={index >= deck.length - 1} onClick={() => { setFlipped(false); setIndex(i => i + 1); }}>Next →</button>
            </div>
            <div className="flex gap-2">
              <button type="button" className="nav-button border-amber-300/30 bg-amber-400/10 text-amber-200 hover:bg-amber-400/20"
                onClick={() => markCard(current.id, 'review')}>
                Needs Review
              </button>
              <button type="button" className="nav-button border-emerald-300/35 bg-emerald-400/15 text-emerald-100 hover:bg-emerald-400/25"
                onClick={() => markCard(current.id, 'mastered')}>
                ✓ Mark Mastered
              </button>
            </div>
          </div>
        </>
      )}
    </div>
  );
}

const VivaPrepPanel = memo(function VivaPrepPanel({
  docId,
  questions,
  showSourceName = false,
  progress,
  onEvaluate,
  onAskInside,
  onOpenCitation,
}: {
  docId: string;
  questions: StudyKit['viva_questions'];
  showSourceName?: boolean;
  progress: StudyProgress;
  onEvaluate: (item: StudyViva, userAnswer: string) => Promise<VivaEvaluation>;
  onAskInside: (payload: { docId: string; context_type: string; question_text: string; user_follow_up: string; model_answer?: string; user_answer?: string }) => Promise<AskInsideResponse>;
  onOpenCitation: (s: Source) => void;
}) {
  const [difficulty, setDifficulty] = useState('ALL');
  const [revealed, setRevealed] = useState<Record<string, boolean>>({});
  const [selfTest, setSelfTest] = useState(true);
  const [draftAnswers, setDraftAnswers] = useState<Record<string, string>>({});
  const [evaluations, setEvaluations] = useState<Record<string, VivaEvaluation>>({});
  const [gradingId, setGradingId] = useState('');
  const [evalErrors, setEvalErrors] = useState<Record<string, string>>({});

  const visible = questions.filter(q => difficulty === 'ALL' || q.difficulty === difficulty);
  const savedScores = progress.viva_scores ?? {};

  async function handleGrade(item: StudyViva) {
    const answer = (draftAnswers[item.id] ?? '').trim();
    if (!answer || gradingId) return;
    setGradingId(item.id);
    setEvalErrors(prev => ({ ...prev, [item.id]: '' }));
    try {
      const result = await onEvaluate(item, answer);
      setEvaluations(prev => ({ ...prev, [item.id]: result }));
    } catch (cause) {
      const msg = cause instanceof Error ? cause.message : 'Could not evaluate your answer.';
      setEvalErrors(prev => ({ ...prev, [item.id]: msg }));
    } finally {
      setGradingId('');
    }
  }

  const verdictStyle = (verdict: string) => {
    if (verdict === 'Strong') return 'border-emerald-300/40 bg-emerald-400/15 text-emerald-100';
    if (verdict === 'Partial') return 'border-amber-300/40 bg-amber-400/15 text-amber-100';
    return 'border-rose-300/40 bg-rose-400/15 text-rose-100';
  };

  return (
    <div className="space-y-4">
      <div className="card flex flex-wrap items-center justify-between gap-3 py-3.5">
        <div className="flex flex-wrap gap-1.5">
          {['ALL', 'Easy', 'Medium', 'Hard'].map(level => (
            <button key={level} type="button" onClick={() => setDifficulty(level)}
              className={`rounded-xl px-3 py-1.5 text-xs font-medium transition ${difficulty === level ? 'bg-teal-400/25 text-teal-100 border border-teal-300/40' : 'bg-white/5 text-slate-300 hover:bg-white/10'}`}>
              {level === 'ALL' ? `All (${questions.length})` : level}
            </button>
          ))}
        </div>
        <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-200">
          <input type="checkbox" className="h-4 w-4 accent-teal-400" checked={selfTest} onChange={e => setSelfTest(e.target.checked)} />
          Practice Self-Test Mode
        </label>
      </div>

      {visible.length === 0 ? <p className="empty">No viva questions at this difficulty.</p> : (
        <div className="space-y-3">
          {visible.map((item, idx) => {
            const isOpen = Boolean(revealed[item.id]);
            const evaluation = evaluations[item.id];
            const saved = savedScores[item.id];
            const draftAnswer = draftAnswers[item.id] ?? '';
            const isGrading = gradingId === item.id;

            return (
              <article key={item.id} className="card-hover space-y-3">
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-xs font-bold text-teal-200">Q{idx + 1}</span>
                    <span className="status-badge">{item.difficulty}</span>
                    <span className="rounded-full border border-white/10 bg-white/5 px-2.5 py-0.5 text-xs text-slate-300">{item.category}</span>
                    {saved && (
                      <span className={`rounded-full border px-2.5 py-0.5 text-xs font-semibold ${verdictStyle(saved.verdict)}`}>
                        Self-Test: {saved.score}/10 · {saved.verdict}
                      </span>
                    )}
                  </div>
                  <CitationPill citation={item.citation} showSourceName={showSourceName} onOpen={onOpenCitation} />
                </div>

                <p className="text-base font-medium text-white">{item.question}</p>

                {selfTest && (
                  <div className="space-y-2.5">
                    <textarea
                      rows={3}
                      value={draftAnswer}
                      disabled={isGrading}
                      onChange={e => setDraftAnswers(prev => ({ ...prev, [item.id]: e.target.value }))}
                      placeholder="Draft your spoken viva answer here, then click Grade My Answer with AI..."
                      className="field w-full text-sm"
                    />
                    <div className="flex flex-wrap items-center gap-2">
                      <button
                        type="button"
                        className="primary py-1.5 text-xs"
                        disabled={isGrading || !draftAnswer.trim()}
                        onClick={() => void handleGrade(item)}
                      >
                        {isGrading && <span className="h-3.5 w-3.5 animate-spin rounded-full border-2 border-slate-950 border-t-transparent" />}
                        {isGrading ? 'Grading Answer…' : 'Grade My Answer with AI'}
                      </button>
                      <button
                        type="button"
                        className="nav-button py-1.5 text-xs"
                        onClick={() => setRevealed(prev => ({ ...prev, [item.id]: !prev[item.id] }))}
                      >
                        {isOpen ? 'Hide Model Answer' : 'Reveal Model Answer'}
                      </button>
                    </div>
                  </div>
                )}

                {!selfTest && (
                  <div>
                    <button
                      type="button"
                      className="nav-button py-1.5 text-xs"
                      onClick={() => setRevealed(prev => ({ ...prev, [item.id]: !prev[item.id] }))}
                    >
                      {isOpen ? 'Hide Model Answer' : 'Reveal Model Answer'}
                    </button>
                  </div>
                )}

                {evalErrors[item.id] && (
                  <p role="alert" className="rounded-xl border border-rose-300/25 bg-rose-500/10 p-3 text-xs text-rose-200">
                    {evalErrors[item.id]}
                  </p>
                )}

                {evaluation && (
                  <section aria-label="AI Viva Scorecard" className="space-y-3 rounded-2xl border border-white/15 bg-slate-900/70 p-4 shadow-xl shadow-black/25 backdrop-blur-lg">
                    <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/10 pb-2.5">
                      <span className="text-xs font-semibold uppercase tracking-wider text-teal-200">AI Viva Evaluation Scorecard</span>
                      <div className="flex items-center gap-2">
                        <span className={`rounded-full border px-3 py-0.5 text-xs font-bold ${verdictStyle(evaluation.verdict)}`}>
                          {evaluation.score} / 10 · {evaluation.verdict}
                        </span>
                      </div>
                    </div>

                    <div className="grid gap-3 md:grid-cols-2">
                      <div className="rounded-xl border border-emerald-300/25 bg-emerald-500/10 p-3 space-y-1.5">
                        <p className="text-xs font-semibold uppercase tracking-wider text-emerald-200">Strengths</p>
                        {evaluation.strengths.length ? (
                          <ul className="space-y-1 text-xs text-emerald-50">
                            {evaluation.strengths.map((point, sIdx) => <li key={sIdx}>✓ {point}</li>)}
                          </ul>
                        ) : <p className="text-xs text-slate-300">Keep building on core definitions.</p>}
                      </div>

                      <div className="rounded-xl border border-amber-300/25 bg-amber-500/10 p-3 space-y-1.5">
                        <p className="text-xs font-semibold uppercase tracking-wider text-amber-200">Missed Concepts</p>
                        {evaluation.missed_points.length ? (
                          <ul className="space-y-1 text-xs text-amber-50">
                            {evaluation.missed_points.map((point, mIdx) => <li key={mIdx}>• {point}</li>)}
                          </ul>
                        ) : <p className="text-xs text-emerald-200">No major gaps detected.</p>}
                      </div>
                    </div>

                    <div className="rounded-xl border border-teal-300/25 bg-teal-500/10 p-3">
                      <p className="text-xs font-semibold uppercase tracking-wider text-teal-200">Improved Interview Answer</p>
                      <div className="text-sm">
                        <CitationMessage content={evaluation.improved_answer} sources={evaluation.citations} open={onOpenCitation} />
                      </div>
                    </div>
                  </section>
                )}

                {isOpen && (
                  <div className="rounded-xl border border-teal-300/25 bg-teal-500/10 p-3.5 text-sm leading-relaxed text-slate-100">
                    {item.model_answer}
                  </div>
                )}
                <AskInsideDrawer
                  docId={docId}
                  contextType="viva question"
                  questionText={item.question}
                  modelAnswer={item.model_answer}
                  userAnswer={draftAnswer}
                  onAskInside={onAskInside}
                  onOpenCitation={onOpenCitation}
                />
              </article>
            );
          })}
        </div>
      )}
    </div>
  );
});

const TutorChatPanel = memo(function TutorChatPanel({
  documentName,
  suggested,
  messages,
  asking,
  draft,
  pendingQuestion,
  aiMode,
  aiConfig,
  onChangeMode,
  onAsk,
  onOpenCitation,
}: {
  documentName: string;
  suggested: string[];
  messages: Message[];
  asking: boolean;
  draft: string;
  pendingQuestion: string;
  aiMode: AiMode;
  aiConfig: AiConfig | null;
  onChangeMode: (mode: AiMode) => void;
  onAsk: (question: string, scopedToDoc: boolean) => void;
  onOpenCitation: (s: Source) => void;
}) {
  const [input, setInput] = useState('');
  const [scopedToDoc, setScopedToDoc] = useState(true);

  function submit(e: FormEvent) {
    e.preventDefault();
    const text = input.trim();
    if (!text || asking) return;
    setInput('');
    onAsk(text, scopedToDoc);
  }

  return (
    <div className="space-y-4">
      <section className="card space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/10 pb-3">
          <div>
            <h2 className="text-lg font-semibold">AI Study Tutor</h2>
            <p className="text-xs text-slate-300">Strict grounded answers with clickable page/timestamp citations.</p>
          </div>
          <label className="flex cursor-pointer items-center gap-2 rounded-xl border border-white/10 bg-white/5 px-3 py-1.5 text-xs text-slate-200">
            <input type="checkbox" className="accent-teal-400" checked={scopedToDoc} onChange={e => setScopedToDoc(e.target.checked)} />
            Focus on <span className="max-w-36 truncate font-semibold text-teal-200">{documentName}</span>
          </label>
        </div>

        {suggested.length > 0 && (
          <div className="flex flex-wrap gap-2">
            {suggested.map((prompt, idx) => (
              <button
                key={idx}
                type="button"
                disabled={asking}
                onClick={() => onAsk(prompt, scopedToDoc)}
                className="rounded-full border border-teal-300/25 bg-teal-400/10 px-3 py-1.5 text-left text-xs text-teal-100 transition hover:border-teal-300/50 hover:bg-teal-400/20 disabled:opacity-50"
              >
                ✦ {prompt}
              </button>
            ))}
          </div>
        )}

        <div className="space-y-3">
          {messages.length === 0 && !asking && (
            <p className="empty text-center">Click a suggested study prompt above or ask your own question below.</p>
          )}
          {messages.map(item => (
            <article key={item.id} className={item.role === 'user' ? 'chat-bubble-user' : 'chat-bubble-ai'}>
              <p className={`text-xs font-semibold uppercase tracking-wider ${item.role === 'user' ? 'text-teal-200' : 'text-violet-200'}`}>
                {item.role === 'user' ? 'You' : 'AI Study Tutor'}
              </p>
              <CitationMessage content={item.content} sources={item.citations} open={onOpenCitation} />
            </article>
          ))}
          {asking && (
            <article className="chat-bubble-user">
              <p className="text-xs font-semibold uppercase tracking-wider text-teal-200">You</p>
              <p className="mt-1 whitespace-pre-wrap break-words text-slate-100">{pendingQuestion}</p>
            </article>
          )}
          {asking && !draft && (
            <div className="space-y-3">
              <div className="chat-bubble-ai flex items-center gap-3">
                <span className="text-xs font-medium text-teal-200">Grounding answer in your study material</span>
                <span className="flex items-center gap-1" aria-hidden="true">
                  <span className="typing-dot" /><span className="typing-dot" /><span className="typing-dot" />
                </span>
              </div>
              <BookFlip sources={[documentName]} />
            </div>
          )}
          {asking && draft && (
            <article className="chat-bubble-ai">
              <p className="text-xs font-semibold uppercase tracking-wider text-violet-200">AI Study Tutor</p>
              <p className="mt-1 whitespace-pre-wrap break-words leading-relaxed text-slate-100">
                {draft}
                <span className="ml-1 inline-block h-4 w-1.5 animate-pulse rounded-sm bg-teal-300 align-middle" />
              </p>
            </article>
          )}
        </div>

        <form className="flex flex-wrap gap-2 pt-2" onSubmit={submit}>
          <input
            className="field min-w-0 flex-1"
            aria-label="Ask AI Tutor"
            placeholder={`Ask a question about ${scopedToDoc ? documentName : 'your vault'}...`}
            value={input}
            onChange={e => setInput(e.target.value)}
            disabled={asking}
            required
          />
          <button className="primary" disabled={asking || !input.trim()}>
            {asking ? 'Thinking…' : 'Ask Tutor'}
          </button>
        </form>
      </section>

      <EngineSelector mode={aiMode} onChange={onChangeMode} aiConfig={aiConfig} disabled={asking} compact />
    </div>
  );
});

function PrintableStudySheet({
  title,
  kit,
  sources,
}: {
  title: string;
  kit: StudyKit;
  sources?: { id: string; name: string }[];
}) {
  return (
    <section className="print-only" aria-label="Printable study guide">
      <div className="print-section">
        <h1 style={{ fontSize: '20pt', fontWeight: 700, marginBottom: '4pt' }}>{title}</h1>
        <p style={{ fontSize: '10pt', color: '#475569' }}>
          ContextVault AI · Smart Study &amp; Interview Prep Guide
          {sources && sources.length > 0 ? ` · Sources: ${sources.map(s => s.name).join(', ')}` : ''}
        </p>
      </div>

      {kit.summary.overview && (
        <div className="print-section print-card">
          <h2 style={{ fontSize: '13pt', fontWeight: 700, marginBottom: '4pt' }}>Executive Summary</h2>
          <p>{kit.summary.overview}</p>
        </div>
      )}

      {kit.summary.key_takeaways.length > 0 && (
        <div className="print-section print-card">
          <h2 style={{ fontSize: '13pt', fontWeight: 700, marginBottom: '4pt' }}>Key Takeaways</h2>
          <ul style={{ paddingLeft: '16pt', listStyleType: 'disc' }}>
            {kit.summary.key_takeaways.map((point, idx) => <li key={idx}>{point}</li>)}
          </ul>
        </div>
      )}

      {kit.summary.definitions.length > 0 && (
        <div className="print-section">
          <h2 style={{ fontSize: '13pt', fontWeight: 700, marginBottom: '6pt' }}>Core Definitions</h2>
          {kit.summary.definitions.map((def, idx) => (
            <div key={idx} className="print-card">
              <strong>{def.term}:</strong> {def.definition}
              {def.citation && <span style={{ fontSize: '9pt', color: '#475569' }}> ({def.citation.title} · {def.citation.locator_label})</span>}
            </div>
          ))}
        </div>
      )}

      {kit.mcqs.length > 0 && (
        <div className="print-section">
          <h2 style={{ fontSize: '13pt', fontWeight: 700, marginBottom: '6pt' }}>Multiple-Choice Practice Quiz</h2>
          {kit.mcqs.map((mcq, idx) => (
            <div key={mcq.id} className="print-card">
              <p style={{ fontWeight: 600 }}>Q{idx + 1}. ({mcq.difficulty}) {mcq.question}</p>
              <ul style={{ paddingLeft: '16pt', marginTop: '4pt' }}>
                {mcq.options.map((opt, optIdx) => (
                  <li key={optIdx}>{String.fromCharCode(65 + optIdx)}. {opt}</li>
                ))}
              </ul>
              <p style={{ fontSize: '9.5pt', marginTop: '4pt', color: '#334155' }}>
                <strong>Answer:</strong> {String.fromCharCode(65 + mcq.correct_index)} — {mcq.explanation}
              </p>
            </div>
          ))}
        </div>
      )}

      {kit.flashcards.length > 0 && (
        <div className="print-section">
          <h2 style={{ fontSize: '13pt', fontWeight: 700, marginBottom: '6pt' }}>Flashcards</h2>
          {kit.flashcards.map((card, idx) => (
            <div key={card.id} className="print-card">
              <p><strong>Card {idx + 1} ({card.tag}):</strong> {card.front}</p>
              <p style={{ marginTop: '2pt' }}><strong>Answer:</strong> {card.back}</p>
            </div>
          ))}
        </div>
      )}

      {kit.viva_questions.length > 0 && (
        <div className="print-section">
          <h2 style={{ fontSize: '13pt', fontWeight: 700, marginBottom: '6pt' }}>Viva &amp; Interview Prep</h2>
          {kit.viva_questions.map((item, idx) => (
            <div key={item.id} className="print-card">
              <p style={{ fontWeight: 600 }}>Q{idx + 1} [{item.difficulty} · {item.category}]: {item.question}</p>
              <p style={{ marginTop: '4pt' }}><strong>Model Answer:</strong> {item.model_answer}</p>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}
