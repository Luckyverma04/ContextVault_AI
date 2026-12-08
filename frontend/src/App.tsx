import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { ApiError, createApi, mockMode } from './api/client';
import type {
  AiConfig, AiMode, AnalyticsSummary, Conversation, Message, Profile, ServerNotificationItem, Source, StudyDeck, StudyKit, StudyKitResponse, StudyLanguage, StudyProgress, StudyViva, UploadJob, UsageQuotaSummary, VaultDocument, VivaEvaluation, WeakSpotDrillResponse,
} from './api/client';
import { mockApi } from './api/mock';
import { assertResumeFile, fingerprintFile, partSize } from './api/upload';

import { CitationMessage, CitationPreview } from './components/CitationPreview';
import { WorkspaceShell } from './components/WorkspaceShell';
import { DashboardAnalytics, formatBytes } from './components/DashboardCharts';
import { BookFlip } from './components/BookFlip';
import { EngineSelector } from './components/EngineSelector';
import { StudyWorkspace } from './components/StudyWorkspace';
import { FailoverPromptBanner } from './components/FailoverPromptBanner';
import type { PendingFailoverPrompt } from './components/FailoverPromptBanner';
import { sanitizeFilename, triggerDownload } from './utils/exportUtils';
import { clearUserBrowserState, completionChime, userStorageKey } from './utils/chime';

const SubjectDeckModal = lazy(() => import('./components/SubjectDeckModal').then(m => ({ default: m.SubjectDeckModal })));
const AdminKeyModal = lazy(() => import('./components/AdminKeyModal').then(m => ({ default: m.AdminKeyModal })));
const CommandSearchModal = lazy(() => import('./components/CommandSearchModal').then(m => ({ default: m.CommandSearchModal })));
const AnalyticsPanel = lazy(() => import('./components/AnalyticsPanel').then(m => ({ default: m.AnalyticsPanel })));
const ShareModal = lazy(() => import('./components/ShareModal').then(m => ({ default: m.ShareModal })));

const EXTRACTABLE_ACCEPT = '.pdf,.docx,.doc,.txt,.md,.csv,.xlsx,.xls,.json,.rtf';
const VIDEO_AND_DOC_ACCEPT = `${EXTRACTABLE_ACCEPT},.mp4,.mov,.mkv,.webm,.avi,.m4v,.mpeg,.mpg,.mp3,.wav,.m4a,.ogg,.flac,.aac`;
const VIDEO_EXTS = new Set(['mp4', 'mov', 'mkv', 'webm', 'avi', 'm4v', 'mpeg', 'mpg', 'mp3', 'wav', 'm4a', 'ogg', 'flac', 'aac']);

const tokenKey = 'contextvault.session';
const sections = ['dashboard', 'study', 'vault', 'chat', 'analytics', 'history', 'settings'] as const;
type Section = typeof sections[number];
function parseSection(hash: string): Section | undefined {
  const name = hash.replace(/^#\/?/, '').split(/[?/]/)[0].toLowerCase();
  return sections.find(section => section === name);
}
function currentSection(): Section {
  return parseSection(window.location.hash) ?? 'dashboard';
}
function goTo(section: Section) {
  if (window.location.hash !== `#${section}`) window.location.hash = section;
}
const message = (error: unknown) => error instanceof Error ? error.message : 'Something went wrong.';
const extOf = (name: string) => name.includes('.') ? name.split('.').pop()!.toLowerCase() : 'file';
const extTone: Record<string, string> = {
  pdf: 'from-rose-400/50 to-rose-500/10 text-rose-100', mp4: 'from-sky-400/50 to-sky-500/10 text-sky-100',
  mov: 'from-sky-400/50 to-sky-500/10 text-sky-100', webm: 'from-sky-400/50 to-sky-500/10 text-sky-100',
  mp3: 'from-amber-300/50 to-amber-400/10 text-amber-100', wav: 'from-amber-300/50 to-amber-400/10 text-amber-100',
  docx: 'from-blue-400/50 to-blue-500/10 text-blue-100', csv: 'from-emerald-400/50 to-emerald-500/10 text-emerald-100',
  xlsx: 'from-emerald-400/50 to-emerald-500/10 text-emerald-100', txt: 'from-slate-300/40 to-slate-400/10 text-slate-100',
};
const toneFor = (name: string) => extTone[extOf(name)] ?? 'from-teal-300/50 to-teal-500/10 text-teal-100';
const size = (bytes: number) => `${(bytes / 1024 / 1024).toFixed(2)} MB`;

const PIPELINE_STEPS = [
  { key: 'uploading', label: 'Uploading' },
  { key: 'extracting', label: 'Reading' },
  { key: 'study_kit', label: 'Creating MCQs & Flashcards' },
  { key: 'ready', label: 'Ready' },
] as const;

function pipelineStepIndex(job: UploadJob): number {
  if (job.status === 'UPLOADING') return 0;
  if (job.status === 'READY') return 3;
  const stage = job.stage ?? '';
  if (stage === 'study_kit') return 2;
  if (['hashing', 'downloading', 'extracting', 'chunking', 'embedding', 'saving'].includes(stage)) return 1;
  return 1;
}

export default function App() {
  const [token, setToken] = useState(() => sessionStorage.getItem(tokenKey) ?? '');
  const [profile, setProfile] = useState<Profile | null>(null);
  const [authMode, setAuthMode] = useState<'login' | 'register'>('login');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [sessionAttempt, setSessionAttempt] = useState(0);

  function signOut(notice = '') {
    clearUserBrowserState(profile?.email);
    sessionStorage.removeItem(tokenKey);
    setToken('');
    setProfile(null);
    setError(notice);
    goTo('dashboard');
  }

  useEffect(() => {
    if (mockMode || !token) return;
    let active = true;
    createApi(token).me().then(user => { if (active) setProfile(user); }).catch(cause => {
      if (!active) return;
      if (cause instanceof ApiError && cause.status === 401) signOut('Your session expired. Sign in again.');
      else setError('Could not verify your session. Check that the backend is running and retry.');
    });
    return () => { active = false; };
  }, [token, sessionAttempt]);

  async function submitAuth(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    const email = String(form.get('email'));
    const password = String(form.get('password'));
    setBusy(true);
    setError('');
    try {
      const apiClient = createApi();
      const { access_token } = authMode === 'register'
        ? await apiClient.register(email, password)
        : await apiClient.login(email, password);
      sessionStorage.setItem(tokenKey, access_token);
      goTo('dashboard');
      setToken(access_token);
    } catch (cause) {
      setError(message(cause));
    } finally {
      setBusy(false);
    }
  }

  if (mockMode || profile) return <Dashboard key={profile?.id ?? 'demo'} token={token} profile={profile} signOut={signOut} />;
  if (token) return <main className="mx-auto max-w-md px-5 py-24">
    <div className="card space-y-4">
      {!error && <div className="space-y-3">
        <div className="flex items-center gap-3">
          <span className="h-4 w-4 animate-spin rounded-full border-2 border-teal-300 border-t-transparent" />
          <p role="status" className="text-slate-200">Restoring your workspace session…</p>
        </div>
        <div className="skeleton h-10" />
      </div>}
      {error && <>
        <p role="alert" className="text-rose-200">{error}</p>
        <div className="flex gap-2">
          <button className="primary" onClick={() => { setError(''); setSessionAttempt(value => value + 1); }}>Retry</button>
          <button className="nav-button" onClick={() => signOut()}>Sign out</button>
        </div>
      </>}
    </div>
  </main>;

  return <main className="relative mx-auto flex min-h-screen max-w-md flex-col justify-center px-5 py-12">
    <div className="pointer-events-none absolute left-1/2 top-1/3 h-64 w-64 -translate-x-1/2 rounded-full bg-teal-400/15 blur-3xl" />
    <div className="relative mb-6 flex items-center gap-3">
      <div className="brand-mark h-11 w-11 text-lg" aria-hidden="true">C</div>
      <div>
        <h1 className="bg-gradient-to-r from-white via-teal-100 to-cyan-200 bg-clip-text text-3xl font-bold tracking-tight text-transparent">ContextVault AI</h1>
        <p className="text-sm text-slate-300">Smart Study &amp; Interview Prep Engine</p>
      </div>
    </div>
    <form className="card relative space-y-4 border-white/15 bg-slate-900/60" onSubmit={submitAuth}>
      <div className="flex gap-2 border-b border-white/10 pb-3">
        <button type="button" onClick={() => { setAuthMode('login'); setError(''); }} aria-pressed={authMode === 'login'} className="nav-button flex-1 py-1.5 text-xs font-semibold">
          Sign in
        </button>
        <button type="button" onClick={() => { setAuthMode('register'); setError(''); }} aria-pressed={authMode === 'register'} className="nav-button flex-1 py-1.5 text-xs font-semibold">
          Create account
        </button>
      </div>
      <label className="block text-sm text-slate-200">Email
        <input className="field mt-1.5 w-full" name="email" type="email" placeholder="you@company.com" autoComplete="username" required />
      </label>
      <label className="block text-sm text-slate-200">Password
        <input className="field mt-1.5 w-full" name="password" type="password" minLength={authMode === 'register' ? 8 : undefined} placeholder={authMode === 'register' ? 'At least 8 characters' : '••••••••'} autoComplete={authMode === 'register' ? 'new-password' : 'current-password'} required />
      </label>
      {error && <p role="alert" className="rounded-xl border border-rose-300/25 bg-rose-500/10 px-3 py-2 text-sm text-rose-200">{error}</p>}
      <button className="primary w-full" disabled={busy}>
        {busy && <span className="h-4 w-4 animate-spin rounded-full border-2 border-slate-950 border-t-transparent" />}
        {busy ? (authMode === 'register' ? 'Creating account…' : 'Signing in…') : (authMode === 'register' ? 'Create personal study vault' : 'Sign in to study workspace')}
      </button>
    </form>
  </main>;
}

function Dashboard({ token, profile, signOut }: { token: string; profile: Profile | null; signOut: (notice?: string) => void }) {
  const api = useMemo(() => mockMode ? mockApi : createApi(token), [token]);
  const [jobs, setJobs] = useState<UploadJob[]>([]);
  const [documents, setDocuments] = useState<VaultDocument[]>([]);
  const [studyDecks, setStudyDecks] = useState<StudyDeck[]>([]);
  const [deckModalOpen, setDeckModalOpen] = useState(false);
  const [adminKeyOpen, setAdminKeyOpen] = useState(false);
  const [searchOpen, setSearchOpen] = useState(false);
  const [shareTarget, setShareTarget] = useState<{ id: string; name: string } | null>(null);
  const [serverNotifications, setServerNotifications] = useState<ServerNotificationItem[]>([]);
  const [usageQuota, setUsageQuota] = useState<UsageQuotaSummary | null>(null);
  const [analyticsSummary, setAnalyticsSummary] = useState<AnalyticsSummary | null>(null);
  const [analyticsDays, setAnalyticsDays] = useState(14);
  const [analyticsLoading, setAnalyticsLoading] = useState(false);
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [aiConfig, setAiConfig] = useState<AiConfig | null>(null);
  const [aiMode, setAiMode] = useState<AiMode>('cloud');
  const langStorageKey = useMemo(() => userStorageKey('contextvault.language', profile?.email), [profile?.email]);
  const [studyLanguage, setStudyLanguage] = useState<StudyLanguage>(() => {
    try {
      const saved = localStorage.getItem(userStorageKey('contextvault.language', profile?.email));
      if (saved === 'english' || saved === 'hinglish' || saved === 'hindi' || saved === 'auto') return saved;
    } catch { /* ignore */ }
    return 'auto';
  });
  const [allowVideoUpload, setAllowVideoUpload] = useState(false);
  const [pendingFailover, setPendingFailover] = useState<PendingFailoverPrompt | null>(null);
  const [failoverBusy, setFailoverBusy] = useState(false);
  const studyKitCacheRef = useRef<Map<string, StudyKitResponse>>(new Map());
  const isAdmin = Boolean(profile?.role === 'ADMIN' || profile?.is_admin || mockMode);
  const seenReadyJobsRef = useRef<Set<string> | null>(null);
  const [activeStudyDocId, setActiveStudyDocId] = useState('');
  const [studyKit, setStudyKit] = useState<StudyKit | null>(null);
  const [kitStatus, setKitStatus] = useState('missing');
  const [kitError, setKitError] = useState<string | null>(null);
  const [kitLoading, setKitLoading] = useState(false);
  const [regeneratingKit, setRegeneratingKit] = useState(false);
  const [studyProgress, setStudyProgress] = useState<StudyProgress>({});
  const [weakSpotDrill, setWeakSpotDrill] = useState<WeakSpotDrillResponse | null>(null);
  const [drillLoading, setDrillLoading] = useState(false);
  const [drillError, setDrillError] = useState<string | null>(null);

  const [conversationId, setConversationId] = useState('');
  const [messages, setMessages] = useState<Message[]>([]);
  const [loadingHistory, setLoadingHistory] = useState(false);
  const [sourcesNote, setSourcesNote] = useState('');
  const [tab, setTab] = useState(currentSection);
  const [query, setQuery] = useState('');
  const [filter, setFilter] = useState('ALL');
  const [typeFilter, setTypeFilter] = useState('ALL');
  const [citation, setCitation] = useState<Source | null>(null);
  const [selected, setSelected] = useState<VaultDocument | null>(null);
  const [deletingDocId, setDeletingDocId] = useState('');
  const [renamingId, setRenamingId] = useState('');
  const [renameValue, setRenameValue] = useState('');
  const [question, setQuestion] = useState('');
  const [error, setError] = useState('');
  const [loadError, setLoadError] = useState('');
  const [transferring, setTransferring] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const [checkingFile, setCheckingFile] = useState('');
  const [transfer, setTransfer] = useState<{ id: string; bytes: number } | null>(null);
  const [vaultLoading, setVaultLoading] = useState(true);
  const [historyLoading, setHistoryLoading] = useState(true);
  const [asking, setAsking] = useState(false);
  const [draft, setDraft] = useState('');
  const [pendingQuestion, setPendingQuestion] = useState('');
  const active = useRef(true);
  const uploadController = useRef<AbortController>();
  const chatController = useRef<AbortController>();
  const vaultGeneration = useRef(0);
  const picker = useRef<HTMLInputElement>(null);
  const target = useRef<UploadJob>();
  const chatEndRef = useRef<HTMLDivElement>(null);
  const activeStudyDocRef = useRef(activeStudyDocId);
  const drillGeneration = useRef(0);
  activeStudyDocRef.current = activeStudyDocId;

  function report(cause: unknown, setter: (value: string) => void = setError) {
    if (cause instanceof ApiError && cause.status === 401) signOut('Your session expired. Sign in again.');
    else setter(message(cause));
  }

  function maybeOfferFailover(
    cause: unknown,
    retryFn: (targetSlotId?: string) => Promise<void>,
  ): boolean {
    if (cause instanceof ApiError && cause.code === 'LIMIT_REACHED_PERMISSION_REQUIRED') {
      setPendingFailover({
        message: cause.message,
        cooldownSeconds: cause.cooldown_seconds,
        failedSlotLabel: cause.failed_slot_label,
        availableBackupSlot: cause.available_backup_slot,
        backupLabel: cause.backup_label,
        retry: async targetSlotId => {
          setFailoverBusy(true);
          try {
            setPendingFailover(null);
            await retryFn(targetSlotId);
          } finally {
            setFailoverBusy(false);
          }
        },
      });
      return true;
    }
    return false;
  }

  function updateStudyLanguage(lang: StudyLanguage) {
    setStudyLanguage(lang);
    try { localStorage.setItem(langStorageKey, lang); } catch { /* ignore */ }
  }

  useEffect(() => {
    active.current = true;
    let stopped = false;
    let polling = false;
    async function refresh() {
      if (polling || uploadController.current) return;
      const generation = vaultGeneration.current;
      polling = true;
      try {
        const [nextJobs, nextDocuments, nextDecks, nextNotifs] = await Promise.all([
          api.jobs(),
          api.documents(),
          api.listStudyDecks().catch(() => [] as StudyDeck[]),
          api.notifications().catch(() => null),
        ]);
        if (!stopped && generation === vaultGeneration.current) {
          const readyIds = nextJobs.filter(j => j.status === 'READY').map(j => `ready:${j.id}`);
          if (seenReadyJobsRef.current === null) {
            seenReadyJobsRef.current = new Set(readyIds);
          } else {
            const newlyReady = readyIds.filter(k => !seenReadyJobsRef.current!.has(k));
            readyIds.forEach(k => seenReadyJobsRef.current!.add(k));
            if (newlyReady.length > 0) completionChime.once(newlyReady);
          }
          setJobs(nextJobs);
          setDocuments(nextDocuments);
          setStudyDecks(nextDecks);
          if (nextNotifs) {
            setServerNotifications(nextNotifs.items ?? []);
            setUsageQuota(nextNotifs.usage ?? null);
          }
          setLoadError('');
        }
      } catch (cause) {
        if (!stopped) report(cause, setLoadError);
      } finally {
        if (!stopped) setVaultLoading(false);
        polling = false;
      }
    }
    void refresh();
    api.conversations().then(items => { if (!stopped) setConversations(items); })
      .catch(cause => { if (!stopped) report(cause); })
      .finally(() => { if (!stopped) setHistoryLoading(false); });
    api.aiConfig().then(cfg => {
      if (!stopped) {
        setAiConfig(cfg);
        if (!cfg.cloud_configured) setAiMode('local');
        if (cfg.allow_video_default) setAllowVideoUpload(true);
      }
    }).catch(() => undefined);
    const timer = window.setInterval(refresh, 2000);
    return () => {
      active.current = false;
      stopped = true;
      uploadController.current?.abort();
      chatController.current?.abort();
      window.clearInterval(timer);
    };
  }, [api]);

  useEffect(() => {
    const unlock = () => completionChime.unlock();
    const onKey = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault();
        setSearchOpen(prev => !prev);
      }
    };
    window.addEventListener('pointerdown', unlock, { passive: true });
    window.addEventListener('keydown', onKey);
    return () => {
      window.removeEventListener('pointerdown', unlock);
      window.removeEventListener('keydown', onKey);
    };
  }, []);

  useEffect(() => {
    if (tab !== 'analytics') return;
    let stopped = false;
    setAnalyticsLoading(true);
    api.analyticsSummary(analyticsDays)
      .then(res => { if (!stopped) setAnalyticsSummary(res); })
      .catch(cause => { if (!stopped) report(cause); })
      .finally(() => { if (!stopped) setAnalyticsLoading(false); });
    return () => { stopped = true; };
  }, [api, tab, analyticsDays]);

  useEffect(() => {
    const allIds = [...documents.map(d => d.id), ...studyDecks.map(d => d.id)];
    if (allIds.length && (!activeStudyDocId || !allIds.includes(activeStudyDocId))) {
      setActiveStudyDocId(allIds[0]);
    } else if (!allIds.length) {
      setActiveStudyDocId('');
      setStudyKit(null);
    }
  }, [documents, studyDecks, activeStudyDocId]);

  useEffect(() => {
    if (!activeStudyDocId) return;
    let stopped = false;
    const cached = studyKitCacheRef.current.get(activeStudyDocId);
    if (cached) {
      setStudyKit(cached.study_kit);
      setKitStatus(cached.status);
      setKitError(cached.error ?? null);
      setStudyProgress(cached.progress ?? {});
      setKitLoading(false);
    } else {
      setKitLoading(true);
    }
    setWeakSpotDrill(null);
    setDrillLoading(false);
    setDrillError(null);
    api.studyKit(activeStudyDocId)
      .then(res => {
        if (stopped) return;
        studyKitCacheRef.current.set(activeStudyDocId, res);
        setStudyKit(res.study_kit);
        setKitStatus(res.status);
        setKitError(res.error ?? null);
        setStudyProgress(res.progress ?? {});
      })
      .catch(cause => { if (!stopped && !cached) report(cause); })
      .finally(() => { if (!stopped) setKitLoading(false); });
    return () => { stopped = true; };
  }, [api, activeStudyDocId]);

  useEffect(() => {
    const sync = () => {
      const next = currentSection();
      if (window.location.hash !== `#${next}`) window.history.replaceState(null, '', `#${next}`);
      setTab(next);
      window.scrollTo({ top: 0 });
    };
    sync();
    window.addEventListener('hashchange', sync);
    return () => window.removeEventListener('hashchange', sync);
  }, []);

  useEffect(() => {
    let stopped = false;
    setMessages([]);
    setLoadingHistory(Boolean(conversationId));
    if (conversationId) api.messages(conversationId)
      .then(items => { if (!stopped) setMessages(items); })
      .catch(cause => { if (!stopped) report(cause); })
      .finally(() => { if (!stopped) setLoadingHistory(false); });
    return () => { stopped = true; };
  }, [api, conversationId]);

  useEffect(() => {
    if (tab === 'chat') {
      chatEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
    }
  }, [tab, messages.length, draft, asking]);

  function showJob(job: UploadJob) {
    setJobs(items => [job, ...items.filter(item => item.id !== job.id)]);
  }

  function openStudyDoc(docId: string) {
    setActiveStudyDocId(docId);
    setSelected(null);
    goTo('study');
  }

  async function regenerateActiveKit(forceRestart = false, failover?: { approved?: boolean; targetSlotId?: string }) {
    if (!activeStudyDocId || regeneratingKit) return;
    const docId = activeStudyDocId;
    setRegeneratingKit(true);
    drillGeneration.current += 1;
    setWeakSpotDrill(null);
    setDrillLoading(false);
    setKitError(null);
    try {
      const res = await api.regenerateStudyKit(docId, aiMode, forceRestart, {
        language: studyLanguage,
        ...(failover?.approved ? { approved_fallback: true } : {}),
        ...(failover?.targetSlotId ? { target_slot_id: failover.targetSlotId } : {}),
      });
      if (docId !== activeStudyDocRef.current) return;
      studyKitCacheRef.current.set(docId, res);
      setStudyKit(res.study_kit);
      setKitStatus(res.status);
      setStudyProgress(res.progress ?? {});
    } catch (cause) {
      if (maybeOfferFailover(cause, targetSlotId => regenerateActiveKit(forceRestart, { approved: true, targetSlotId }))) return;
      if (docId === activeStudyDocRef.current) report(cause, msg => setKitError(msg));
    } finally {
      setRegeneratingKit(false);
    }
  }

  async function persistStudyProgress(update: Partial<StudyProgress> & { quiz_score?: number; quiz_total?: number }) {
    if (!activeStudyDocId) return;
    const docId = activeStudyDocId;
    try {
      const res = await api.saveStudyProgress(docId, update);
      if (docId !== activeStudyDocRef.current) return;
      setStudyProgress(res.progress);
      setDocuments(docs => docs.map(d => d.id === docId ? { ...d, study_progress: res.progress } : d));
      setStudyDecks(decks => decks.map(d => d.id === docId ? { ...d, progress: res.progress } : d));
    } catch {
      // Non-blocking progress sync
    }
  }

  async function createDeck(title: string, fileIds: string[], mode: AiMode) {
    const deck = await api.createStudyDeck({ title, file_ids: fileIds, mode, language: studyLanguage });
    setStudyDecks(decks => [deck, ...decks.filter(d => d.id !== deck.id)]);
    setActiveStudyDocId(deck.id);
    setDeckModalOpen(false);
    goTo('study');
  }

  async function removeDeck(deckId: string) {
    try {
      await api.deleteStudyDeck(deckId);
      setStudyDecks(decks => {
        const nextDecks = decks.filter(d => d.id !== deckId);
        if (activeStudyDocRef.current === deckId) {
          setActiveStudyDocId(documents[0]?.id ?? nextDecks[0]?.id ?? '');
        }
        return nextDecks;
      });
    } catch (cause) {
      report(cause);
    }
  }

  async function exportActiveKit(format: 'md' | 'csv') {
    if (!activeStudyDocId) return;
    const activeDeck = studyDecks.find(d => d.id === activeStudyDocId);
    const activeDoc = documents.find(d => d.id === activeStudyDocId);
    const title = activeDeck?.title ?? activeDoc?.name ?? 'study-kit';
    const blob = await api.exportStudyKit(activeStudyDocId, format);
    const mimeType = format === 'md' ? 'text/markdown;charset=utf-8' : 'text/csv;charset=utf-8';
    triggerDownload(blob, sanitizeFilename(title, format), mimeType);
  }

  async function evaluateVivaItem(item: StudyViva, userAnswer: string, failover?: { approved?: boolean; targetSlotId?: string }): Promise<VivaEvaluation> {
    if (!activeStudyDocId) throw new Error('Select a study document first.');
    const docId = activeStudyDocId;
    let evaluation: VivaEvaluation;
    try {
      evaluation = await api.evaluateViva(docId, {
        question: item.question,
        model_answer: item.model_answer,
        user_answer: userAnswer,
        citations: item.citation ? [item.citation] : [],
        mode: aiMode,
        question_id: item.id,
        language: studyLanguage,
        ...(failover?.approved ? { approved_fallback: true } : {}),
        ...(failover?.targetSlotId ? { target_slot_id: failover.targetSlotId } : {}),
      });
    } catch (cause) {
      maybeOfferFailover(cause, async targetSlotId => {
        await evaluateVivaItem(item, userAnswer, { approved: true, targetSlotId });
      });
      throw cause;
    }
    const nextProgress = evaluation.progress ?? {
      ...studyProgress,
      viva_scores: {
        ...(studyProgress.viva_scores ?? {}),
        [item.id]: { score: evaluation.score, verdict: evaluation.verdict },
      },
    };
    if (docId === activeStudyDocRef.current) {
      setStudyProgress(nextProgress);
      setDocuments(docs => docs.map(d => d.id === docId ? { ...d, study_progress: nextProgress } : d));
      setStudyDecks(decks => decks.map(d => d.id === docId ? { ...d, progress: nextProgress } : d));
    }
    return evaluation;
  }

  async function startWeakSpotDrill(failover?: { approved?: boolean; targetSlotId?: string }) {
    const targetDocId = activeStudyDocId;
    if (!targetDocId || drillLoading) return;
    setDrillLoading(true);
    const generation = ++drillGeneration.current;
    setDrillError(null);
    try {
      const drill = await api.generateWeakSpotDrill(targetDocId, aiMode, {
        language: studyLanguage,
        ...(failover?.approved ? { approved_fallback: true } : {}),
        ...(failover?.targetSlotId ? { target_slot_id: failover.targetSlotId } : {}),
      });
      if (active.current && activeStudyDocRef.current === targetDocId && generation === drillGeneration.current) {
        setWeakSpotDrill(drill);
      }
    } catch (cause) {
      if (maybeOfferFailover(cause, targetSlotId => startWeakSpotDrill({ approved: true, targetSlotId }))) return;
      if (active.current && activeStudyDocRef.current === targetDocId && generation === drillGeneration.current) {
        report(cause, msg => setDrillError(msg));
      }
    } finally {
      if (active.current && activeStudyDocRef.current === targetDocId && generation === drillGeneration.current) {
        setDrillLoading(false);
      }
    }
  }

  const handleLoadTechProfile = useCallback((docId: string) => api.techProfile(docId), [api]);

  const handleAskInside = useCallback(async (payload: {
    docId: string;
    context_type: string;
    question_text: string;
    user_follow_up: string;
    model_answer?: string;
    user_answer?: string;
  }) => {
    try {
      return await api.askInsideQuestion(payload.docId, {
        context_type: payload.context_type,
        question_text: payload.question_text,
        user_follow_up: payload.user_follow_up,
        model_answer: payload.model_answer,
        user_answer: payload.user_answer,
        language: studyLanguage,
        mode: aiMode,
      });
    } catch (cause) {
      maybeOfferFailover(cause, async targetSlotId => {
        await api.askInsideQuestion(payload.docId, {
          context_type: payload.context_type,
          question_text: payload.question_text,
          user_follow_up: payload.user_follow_up,
          model_answer: payload.model_answer,
          user_answer: payload.user_answer,
          language: studyLanguage,
          mode: aiMode,
          approved_fallback: true,
          target_slot_id: targetSlotId,
        });
      });
      throw cause;
    }
  }, [api, studyLanguage, aiMode]);

  async function upload(files: File[], resume?: UploadJob) {
    if (!files.length || uploadController.current) return;
    const controller = new AbortController();
    uploadController.current = controller;
    vaultGeneration.current += 1;
    setTransferring(true);
    setError('');
    try {
      for (const file of files) {
        if (!active.current || controller.signal.aborted) break;
        try {
          if (!allowVideoUpload && VIDEO_EXTS.has(extOf(file.name))) {
            throw new Error("Video & media uploads are disabled by default to save storage and processing time. Enable 'Allow Video Upload' to upload video files.");
          }
          if (resume?.status === 'FAILED' && (resume.name !== file.name || resume.size_bytes !== file.size)) {
            throw new Error('Reselect the original file with the same name and size.');
          }
          setCheckingFile(file.name);
          const fingerprint = await fingerprintFile(file, controller.signal);
          setCheckingFile('');
          let job;
          if (resume?.status === 'UPLOADING') {
            job = await api.status(resume.id);
            assertResumeFile(job, file.size, fingerprint);
          } else {
            job = await api.start(file, fingerprint, { allow_video_upload: allowVideoUpload, language: studyLanguage });
          }
          showJob(job);
          while (!controller.signal.aborted && job.status === 'UPLOADING' && job.bytes_received < file.size) {
            const part = file.slice(job.bytes_received, job.bytes_received + partSize);
            const { id, bytes_received } = job;
            job = await api.chunk(job, part, controller.signal, bytes => setTransfer({ id, bytes: bytes_received + bytes }));
            showJob(job);
            setTransfer(null);
          }
          if (!controller.signal.aborted && job.status === 'UPLOADING') {
            const completed = await api.complete(job.id, aiMode);
            showJob({ ...job, status: completed.status, stage: 'queued', progress_pct: 5, detail: 'Queued for study kit generation...' });
          }
        } catch (cause) {
          if (controller.signal.aborted) break;
          report(cause, detail => setError(`${file.name}: ${detail}`));
          if (cause instanceof ApiError && cause.status === 401) break;
        }
      }
    } finally {
      uploadController.current = undefined;
      vaultGeneration.current += 1;
      setCheckingFile('');
      setTransfer(null);
      setTransferring(false);
    }
  }

  function choose(job?: UploadJob) {
    target.current = job;
    if (picker.current) {
      picker.current.value = '';
      picker.current.multiple = !job;
      picker.current.click();
    }
  }

  async function removeDocument(doc: VaultDocument) {
    setDeletingDocId(doc.id);
    setError('');
    try {
      await api.deleteDocument(doc.id);
      setDocuments(items => items.filter(item => item.id !== doc.id));
      if (selected?.id === doc.id) setSelected(null);
    } catch (cause) {
      report(cause);
    } finally {
      setDeletingDocId('');
    }
  }

  async function saveRename(id: string) {
    const trimmed = renameValue.trim();
    if (!trimmed) { setRenamingId(''); return; }
    try {
      const updated = await api.renameConversation(id, trimmed);
      setConversations(items => items.map(item => item.id === id ? updated : item));
    } catch (cause) {
      report(cause);
    } finally {
      setRenamingId('');
    }
  }

  async function removeConversation(id: string) {
    try {
      await api.deleteConversation(id);
      setConversations(items => items.filter(item => item.id !== id));
      if (conversationId === id) {
        setConversationId('');
        setMessages([]);
      }
    } catch (cause) {
      report(cause);
    }
  }

  async function askQuestion(rawText: string, sourceFilter?: string, failover?: { approved?: boolean; targetSlotId?: string }) {
    const text = rawText.trim();
    if (!text || chatController.current || loadingHistory) return;
    const controller = new AbortController();
    chatController.current = controller;
    setAsking(true);
    setError('');
    setSourcesNote('');
    setDraft('');
    setPendingQuestion(text);
    let id = conversationId;
    try {
      if (!id) {
        const conversation = await api.createConversation(text.slice(0, 80));
        setConversations(items => [conversation, ...items]);
        id = conversation.id;
      }
      const result = await api.ask(id, text, delta => setDraft(value => value + delta), controller.signal, aiMode, sourceFilter, {
        language: studyLanguage,
        ...(failover?.approved ? { approved_fallback: true } : {}),
        ...(failover?.targetSlotId ? { target_slot_id: failover.targetSlotId } : {}),
      });
      setQuestion('');
      if (id === conversationId) {
        setConversations(items => {
          const current = items.find(item => item.id === id);
          return current ? [current, ...items.filter(item => item.id !== id)] : items;
        });
        setMessages(await api.messages(id));
      } else {
        setConversationId(id);
      }
      if (!result.grounded) setSourcesNote('No grounded excerpts matched your question above threshold.');
    } catch (cause) {
      if (active.current) {
        if (id && id !== conversationId) setConversationId(id);
        if (!maybeOfferFailover(cause, targetSlotId => askQuestion(text, sourceFilter, { approved: true, targetSlotId }))) {
          report(cause);
        }
      }
    } finally {
      chatController.current = undefined;
      setDraft('');
      setPendingQuestion('');
      setAsking(false);
    }
  }

  function ask(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void askQuestion(question);
  }

  const matches = (name: string) => name.toLowerCase().includes(query.trim().toLowerCase());
  function openConversation(id: string) {
    setConversationId(id);
    setQuestion('');
    setError('');
    setSourcesNote('');
  }

  const visibleJobs = jobs.filter(job => matches(job.name) && (filter === 'ALL' || job.status === filter));
  const visibleDocuments = documents.filter(doc => matches(doc.name) && (typeFilter === 'ALL' || extOf(doc.name) === typeFilter));
  const docTypes = [...new Set(documents.map(doc => extOf(doc.name)))].sort();
  const totalChunks = documents.reduce((sum, doc) => sum + doc.chunks, 0);
  const maxChunks = Math.max(1, ...documents.map(doc => doc.chunks));
  const inProgress = jobs.filter(job => ['UPLOADING', 'UPLOADED', 'PROCESSING'].includes(job.status)).length;
  const totalBytes = documents.reduce((sum, doc) => sum + doc.size_bytes, 0);
  const masteredCount = documents.reduce((sum, doc) => sum + (doc.study_progress?.mastered_card_ids?.length ?? 0), 0);
  const scoredDocs = documents.filter(doc => doc.study_progress?.best_quiz_pct !== undefined);
  const avgBestScore = scoredDocs.length
    ? `${Math.round(scoredDocs.reduce((sum, d) => sum + (d.study_progress?.best_quiz_pct ?? 0), 0) / scoredDocs.length)}%`
    : '—';

  function refreshAiConfig() {
    api.aiConfig().then(cfg => {
      setAiConfig(cfg);
      setAiMode(cfg.cloud_configured ? 'cloud' : 'local');
    }).catch(() => undefined);
  }

  return <div className="min-h-screen">
    <WorkspaceShell
      tab={tab}
      profile={profile}
      jobs={jobs}
      studyDecks={studyDecks}
      aiConfig={aiConfig}
      serverNotifications={serverNotifications}
      usageQuota={usageQuota}
      demo={mockMode}
      signOut={() => signOut()}
      onOpenCreateDeck={() => setDeckModalOpen(true)}
      onOpenAdminKey={isAdmin ? () => setAdminKeyOpen(true) : undefined}
      onOpenSearch={() => setSearchOpen(true)}
    >
      {(error || loadError) && (
        <div role="alert" className="card flex items-center justify-between gap-3 border-rose-300/30 bg-rose-500/10 text-rose-200">
          <span>{error || loadError}</span>
          <button type="button" className="nav-button py-1 text-xs" onClick={() => { setError(''); setLoadError(''); }}>Dismiss</button>
        </div>
      )}

      <FailoverPromptBanner
        prompt={pendingFailover}
        busy={failoverBusy}
        onCancel={() => setPendingFailover(null)}
      />

      {tab === 'dashboard' && <>
        <header className="relative overflow-hidden rounded-3xl border border-white/15 bg-gradient-to-br from-teal-500/30 via-cyan-950/50 to-emerald-700/25 p-7 shadow-2xl shadow-black/30 backdrop-blur-xl">
          <div className="pointer-events-none absolute -right-16 -top-16 h-56 w-56 rounded-full bg-cyan-400/25 blur-3xl" />
          <div className="pointer-events-none absolute -bottom-20 left-1/3 h-56 w-56 rounded-full bg-teal-400/20 blur-3xl" />
          <div className="relative flex flex-wrap items-center justify-between gap-5">
            <div className="space-y-2">
              <p className="text-sm font-medium text-teal-200">Smart Study &amp; Interview Prep Engine</p>
              <h1 className="bg-gradient-to-r from-white via-violet-200 to-teal-200 bg-clip-text text-3xl font-bold tracking-tight text-transparent sm:text-4xl">
                Welcome back{profile ? `, ${profile.email.split('@')[0]}` : ''}
              </h1>
              <p className="max-w-xl text-slate-300">Upload PDFs, notes, or lectures to auto-generate Summaries, Interactive MCQs, 3D Flashcards, Viva Prep, and Cited Tutor Q&amp;A.</p>
            </div>
            <div className="flex flex-wrap gap-2.5">
              <a className="primary shadow-lg shadow-teal-500/25" href="#vault">Upload study material</a>
              <a className="nav-button py-2.5" href="#study">Open Study Studio</a>
            </div>
          </div>
        </header>

        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
          {([
            ['Study Decks', documents.filter(doc => doc.status === 'indexed').length, 'study', 'from-violet-500/30 to-violet-500/5 border-violet-300/20', 'text-violet-200', vaultLoading],
            ['Avg Best Quiz', avgBestScore, 'study', 'from-teal-400/30 to-teal-400/5 border-teal-300/20', 'text-teal-200', vaultLoading],
            ['Cards Mastered', masteredCount, 'study', 'from-emerald-400/30 to-emerald-400/5 border-emerald-300/20', 'text-emerald-200', vaultLoading],
            ['Active Jobs', inProgress, 'vault', 'from-amber-400/30 to-amber-400/5 border-amber-300/20', 'text-amber-200', vaultLoading],
          ] as const).map(([label, value, to, tone, accent, loading]) =>
            <a key={label} href={`#${to}`} className={`block rounded-2xl border bg-gradient-to-br p-5 shadow-xl shadow-black/25 backdrop-blur-lg transition-all duration-200 hover:-translate-y-1 hover:border-white/30 hover:shadow-2xl ${tone}`}>
              <span className={`block text-sm font-medium ${accent}`}>{label}</span>
              {loading ? <span className="skeleton mt-3 block h-9 w-24" /> : <strong className="mt-3 block text-3xl tracking-tight">{value}</strong>}
            </a>)}
        </div>

        <section className="card space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 className="text-xl font-semibold">Recent Study Decks</h2>
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                className="nav-button border-violet-300/30 bg-violet-400/15 text-violet-100 hover:bg-violet-400/25"
                onClick={() => setDeckModalOpen(true)}
              >
                + Combine Docs into Subject Deck
              </button>
              <a className="nav-button" href="#study">Open Study Studio</a>
            </div>
          </div>
          {vaultLoading ? <SkeletonRows count={3} /> : (!documents.length && !studyDecks.length)
            ? <div className="empty space-y-3 text-center"><p>Drop your first PDF, notes, or lecture video in the Vault to auto-build MCQs, Flashcards &amp; Viva questions.</p><a className="primary inline-flex" href="#vault">Upload now</a></div>
            : <div className="grid gap-3 md:grid-cols-2 lg:grid-cols-3">
              {studyDecks.map(deck => (
                <button key={deck.id} type="button" onClick={() => openStudyDoc(deck.id)} className="pond-card group border-violet-300/30 text-left">
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <span className="inline-flex items-center rounded-full border border-violet-300/35 bg-violet-400/15 px-2 py-0.5 text-[10px] font-semibold text-violet-100">
                        Subject Deck · {deck.source_documents.length} Docs
                      </span>
                      <p className="mt-1 truncate font-semibold text-white group-hover:text-violet-200">{deck.title}</p>
                    </div>
                    {deck.progress?.best_quiz_pct !== undefined && (
                      <span className="rounded-full border border-teal-300/30 bg-teal-400/15 px-2 py-0.5 text-[11px] font-semibold text-teal-200">
                        {deck.progress.best_quiz_pct}%
                      </span>
                    )}
                  </div>
                  <p className="mt-1 text-xs text-slate-300">
                    {deck.study_stats
                      ? `${deck.study_stats.mcqs} MCQs · ${deck.study_stats.flashcards} Cards · ${deck.study_stats.viva} Viva`
                      : `${deck.source_documents.map(s => s.name).join(', ')}`}
                  </p>
                  <p className="mt-3 text-xs font-medium text-violet-200">Launch Unified Subject Studio →</p>
                </button>
              ))}
              {documents.slice(0, 6).map(doc => (
                <button key={doc.id} type="button" onClick={() => openStudyDoc(doc.id)} className="pond-card group text-left">
                  <div className="flex items-start justify-between gap-2">
                    <p className="truncate font-semibold text-white group-hover:text-teal-200">{doc.name}</p>
                    {doc.study_progress?.best_quiz_pct !== undefined && (
                      <span className="rounded-full border border-teal-300/30 bg-teal-400/15 px-2 py-0.5 text-[11px] font-semibold text-teal-200">
                        {doc.study_progress.best_quiz_pct}%
                      </span>
                    )}
                  </div>
                  <p className="mt-1 text-xs text-slate-300">
                    {doc.study_stats
                      ? `${doc.study_stats.mcqs} MCQs · ${doc.study_stats.flashcards} Cards · ${doc.study_stats.viva} Viva`
                      : `${doc.chunks} searchable chunks`}
                  </p>
                  <p className="mt-3 text-xs font-medium text-teal-200">Launch Quiz &amp; Flashcards →</p>
                </button>
              ))}
            </div>}
        </section>

        <DashboardAnalytics documents={documents} jobs={jobs} loading={vaultLoading} />

        <div className="grid gap-4 lg:grid-cols-2">
          <section className="card space-y-3">
            <div className="flex items-center justify-between gap-3"><h2 className="text-xl font-semibold">Recent uploads</h2><a className="nav-button" href="#vault">View all</a></div>
            {vaultLoading ? <SkeletonRows count={3} /> : !jobs.length
              ? <p className="empty">Your first upload will appear here as it moves through study-kit generation.</p>
              : jobs.slice(0, 5).map(job => (
                <a className="surface-row flex items-center justify-between gap-3" href="#vault" key={job.id}>
                  <div className="min-w-0 flex-1">
                    <p className="truncate font-medium">{job.name}</p>
                    {job.detail && job.status !== 'READY' && <p className="truncate text-xs text-teal-200/80">{job.detail}</p>}
                  </div>
                  <Status value={job.status} />
                </a>
              ))}
          </section>
          <section className="card space-y-3">
            <div className="flex items-center justify-between gap-3"><h2 className="text-xl font-semibold">Recent tutor chats</h2><a className="nav-button" href="#history">View all</a></div>
            {historyLoading ? <SkeletonRows count={3} /> : !conversations.length
              ? <div className="empty space-y-3"><p>Your tutor conversations will appear here after your first question.</p><a className="primary inline-block" href="#chat">Ask AI Tutor</a></div>
              : conversations.slice(0, 5).map(item => (
                <a className="surface-row block truncate" href="#chat" key={item.id} onClick={() => openConversation(item.id)}>{item.title}</a>
              ))}
          </section>
        </div>
      </>}

      {tab === 'study' && (
        <StudyWorkspace
          key={activeStudyDocId}
          documents={documents}
          studyDecks={studyDecks}
          activeDocId={activeStudyDocId}
          onSelectDoc={setActiveStudyDocId}
          onOpenCreateDeck={() => setDeckModalOpen(true)}
          onDeleteDeck={deckId => void removeDeck(deckId)}
          onOpenShare={() => {
            const activeDeck = studyDecks.find(d => d.id === activeStudyDocId);
            const activeDoc = documents.find(d => d.id === activeStudyDocId);
            const targetName = activeDeck?.title ?? activeDoc?.name;
            if (activeStudyDocId && targetName) setShareTarget({ id: activeStudyDocId, name: targetName });
          }}
          onExportKit={exportActiveKit}
          studyKit={studyKit}
          kitStatus={kitStatus}
          kitError={kitError}
          kitLoading={kitLoading}
          regenerating={regeneratingKit}
          progress={studyProgress}
          aiMode={aiMode}
          aiConfig={aiConfig}
          language={studyLanguage}
          onChangeLanguage={updateStudyLanguage}
          onChangeMode={setAiMode}
          onRegenerate={() => void regenerateActiveKit(false)}
          onForceRestart={() => void regenerateActiveKit(true)}
          onSaveProgress={update => void persistStudyProgress(update)}
          onEvaluateViva={evaluateVivaItem}
          onLoadTechProfile={handleLoadTechProfile}
          onStartAudioInterview={(docId, payload) => api.startAudioInterview(docId, { ...payload, language: studyLanguage, mode: aiMode })}
          onPrefetchAudioInterview={(docId, payload) => api.prefetchAudioInterview(docId, { ...payload, language: studyLanguage, mode: aiMode })}
          onAudioInterviewTurn={(docId, payload) => api.audioInterviewTurn(docId, { ...payload, language: studyLanguage, mode: aiMode })}
          onTranscribeAudio={blob => api.transcribeAudio(blob, 'answer.webm', studyLanguage)}
          onGenerateJdQuestions={(docId, payload) => api.generateJdQuestions(docId, { ...payload, language: studyLanguage, mode: aiMode })}
          onAskInside={handleAskInside}
          weakSpotDrill={weakSpotDrill}
          drillLoading={drillLoading}
          drillError={drillError}
          onStartWeakSpotDrill={() => void startWeakSpotDrill()}
          onExitWeakSpotDrill={() => { setWeakSpotDrill(null); setDrillError(null); }}
          onOpenCitation={setCitation}
          messages={messages}
          asking={asking}
          draft={draft}
          pendingQuestion={pendingQuestion}
          onAskTutor={(q, scoped) => {
            const activeDeck = studyDecks.find(d => d.id === activeStudyDocId);
            const activeDoc = documents.find(d => d.id === activeStudyDocId);
            void askQuestion(q, scoped ? (activeDeck ? activeDeck.id : activeDoc?.name) : undefined);
          }}
        />
      )}

      {tab === 'history' && <section className="card space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h1 className="text-2xl font-semibold">Conversation history</h1>
            <p className="text-sm text-slate-300">Resume, rename, or remove past study &amp; vault chats.</p>
          </div>
          <a className="primary" href="#chat" onClick={() => openConversation('')}>New conversation</a>
        </div>
        {historyLoading ? <SkeletonRows count={4} /> : !conversations.length
          ? <p className="empty">Your conversations will appear here after your first question.</p>
          : <div className="space-y-2.5">
            {conversations.map(item => (
              <div key={item.id} className="surface-row flex flex-wrap items-center justify-between gap-2">
                {renamingId === item.id ? (
                  <form className="flex flex-1 gap-2" onSubmit={e => { e.preventDefault(); void saveRename(item.id); }}>
                    <input className="field flex-1 py-1 text-sm" autoFocus value={renameValue} onChange={e => setRenameValue(e.target.value)} />
                    <button type="submit" className="primary py-1 text-xs">Save</button>
                    <button type="button" className="nav-button py-1 text-xs" onClick={() => setRenamingId('')}>Cancel</button>
                  </form>
                ) : (
                  <>
                    <button disabled={asking} className="min-w-0 flex-1 truncate text-left font-medium hover:text-teal-200"
                      onClick={() => { openConversation(item.id); window.location.hash = 'chat'; }}>
                      {item.title}
                    </button>
                    <div className="flex items-center gap-1.5">
                      <button type="button" className="nav-button py-1 text-xs" onClick={() => { setRenamingId(item.id); setRenameValue(item.title); }}>Rename</button>
                      <button type="button" className="danger-button py-1 text-xs" onClick={() => void removeConversation(item.id)}>Delete</button>
                    </div>
                  </>
                )}
              </div>
            ))}
          </div>}
      </section>}

      {tab === 'vault' && <>
        <header className="pond-hero">
          <p className="text-sm font-medium text-teal-200">Documents, Lectures &amp; Auto Study Kits</p>
          <h1 className="mt-1 bg-gradient-to-r from-white via-teal-100 to-cyan-200 bg-clip-text text-3xl font-bold tracking-tight text-transparent sm:text-4xl">Your Study Vault</h1>
          <p className="mt-2 max-w-xl text-slate-200">Every uploaded PDF, note, or lecture automatically builds Summary Notes, MCQs, 3D Flashcards, and Viva Prep.</p>
          <div className="mt-4 flex flex-wrap gap-2">
            <span className="pond-chip"><strong>{documents.length}</strong> study decks</span>
            <span className="pond-chip"><strong>{formatBytes(totalBytes)}</strong> stored</span>
            <span className="pond-chip"><strong>{totalChunks}</strong> chunks</span>
          </div>
          <Waves />
        </header>

        <input
          ref={picker}
          type="file"
          accept={allowVideoUpload ? VIDEO_AND_DOC_ACCEPT : EXTRACTABLE_ACCEPT}
          hidden
          onChange={event => {
            void upload(Array.from(event.target.files ?? []), target.current);
          }}
        />
        <button type="button" disabled={transferring} onClick={() => choose()}
          onDragEnter={event => { event.preventDefault(); setIsDragging(true); }}
          onDragOver={event => { event.preventDefault(); setIsDragging(true); }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={event => { event.preventDefault(); setIsDragging(false); void upload(Array.from(event.dataTransfer.files)); }}
          className={`pond-drop ${isDragging ? 'drag-active' : ''}`}>
          {[0, 2, 4].map(delay => <span key={delay} className="ripple-ring" style={{ animationDelay: `${delay}s` }} aria-hidden="true" />)}
          <span className="brand-mark pond-bob relative mx-auto mb-3" aria-hidden="true">↑</span>
          <span className="relative block text-lg font-semibold">
            {isDragging
              ? 'Release to upload & generate study kit'
              : allowVideoUpload
                ? 'Drop PDFs, Docs, Notes, or Video/Audio Lectures here'
                : 'Drop PDFs, DOCX, Notes, CSV, XLSX, or Markdown here'}
          </span>
          <span className="relative mt-1 block text-sm text-slate-300">
            Pipeline: Uploading → Reading → Creating MCQs &amp; Flashcards → Ready ({aiMode === 'local' ? '🔒 Local Vault Engine' : '⚡ Turbo Cloud Engine'})
          </span>
        </button>

        <div className="surface-row flex flex-wrap items-center justify-between gap-3">
          <label className="flex items-center gap-2.5 text-sm text-slate-200 cursor-pointer">
            <input
              type="checkbox"
              checked={allowVideoUpload}
              disabled={transferring}
              onChange={e => setAllowVideoUpload(e.target.checked)}
            />
            <span>
              <strong>Allow Video Upload</strong>
              <span className="ml-2 text-xs text-slate-400">
                {allowVideoUpload
                  ? 'Enabled: video & audio lectures permitted via resumable checkpoint pipeline.'
                  : 'OFF by default to save storage and processing time (PDF/DOCX/TXT/MD/CSV/XLSX/JSON/RTF only).'}
              </span>
            </span>
          </label>
          <select
            aria-label="Study kit generation language"
            className="field py-1.5 text-xs"
            value={studyLanguage}
            onChange={e => updateStudyLanguage(e.target.value as StudyLanguage)}
          >
            <option value="auto">🌐 Auto Language (Match Doc)</option>
            <option value="english">English</option>
            <option value="hinglish">Hinglish</option>
            <option value="hindi">हिन्दी (Hindi)</option>
          </select>
        </div>

        <EngineSelector mode={aiMode} onChange={setAiMode} aiConfig={aiConfig} disabled={transferring} />

        <div className="flex flex-wrap items-center gap-3">
          <input className="field w-full sm:max-w-xs" aria-label="Search files" placeholder="Search study files..." value={query} onChange={event => setQuery(event.target.value)} />
          <select className="field" aria-label="File type" value={typeFilter} onChange={event => setTypeFilter(event.target.value)}>
            <option value="ALL">All types</option>
            {docTypes.map(type => <option key={type} value={type}>.{type}</option>)}
          </select>
          <span className="ml-auto text-sm text-slate-300">{visibleDocuments.length} of {documents.length} shown</span>
        </div>

        <section className="space-y-3" aria-label="Documents">
          <h2 className="text-xl font-semibold">Study Materials</h2>
          {vaultLoading ? <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">{[0, 1, 2].map(i => <div key={i} className="skeleton h-36" />)}</div>
            : visibleDocuments.length === 0
              ? <div className="empty space-y-3 text-center"><p>{documents.length ? 'No documents match your search.' : 'Your study vault is empty. Drop your first file above to begin.'}</p></div>
              : <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
                {visibleDocuments.map(doc => <article key={doc.id} className="pond-card group flex flex-col justify-between gap-3">
                  <button type="button" className="w-full text-left" onClick={() => setSelected(doc)}>
                    <div className="flex items-start gap-3">
                      <span className={`grid h-12 w-12 shrink-0 place-items-center rounded-xl bg-gradient-to-br text-xs font-bold uppercase shadow-inner ${toneFor(doc.name)}`}>{extOf(doc.name)}</span>
                      <div className="min-w-0 flex-1">
                        <p className="truncate font-medium" title={doc.name}>{doc.name}</p>
                        <p className="text-xs text-slate-300">{formatBytes(doc.size_bytes)} · {doc.chunks} chunks</p>
                      </div>
                    </div>
                    <div className="mt-3 h-1.5 overflow-hidden rounded-full bg-white/10">
                      <div className="h-full rounded-full bg-gradient-to-r from-teal-300 to-cyan-400 transition-all duration-300" style={{ width: `${Math.max(6, (doc.chunks / maxChunks) * 100)}%` }} />
                    </div>
                  </button>
                  <div className="flex items-center justify-between gap-2 border-t border-white/10 pt-2.5">
                    <Status value={doc.status} />
                    <button type="button" className="nav-button py-1 text-xs border-teal-300/35 bg-teal-400/15 text-teal-100 hover:bg-teal-400/25" onClick={() => openStudyDoc(doc.id)}>
                      Study Studio →
                    </button>
                  </div>
                </article>)}
              </div>}
        </section>

        <section className="card space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 className="text-xl font-semibold">Upload &amp; Study Kit Queue</h2>
            <select className="field" aria-label="Upload status" value={filter} onChange={event => setFilter(event.target.value)}>
              {['ALL', 'UPLOADING', 'UPLOADED', 'PROCESSING', 'READY', 'FAILED'].map(status =>
                <option key={status} value={status}>{status === 'ALL' ? 'All statuses' : status}</option>)}
            </select>
          </div>
          {transferring && <div className="surface-row flex items-center justify-between gap-2 border-teal-300/30 bg-teal-500/10" role="status">
            <span className="flex min-w-0 items-center gap-2 break-all text-sm text-teal-100">
              <span className="h-3.5 w-3.5 shrink-0 animate-spin rounded-full border-2 border-teal-200 border-t-transparent" />
              {checkingFile ? `Computing fingerprint for ${checkingFile}…` : 'Uploading chunks…'}
            </span>
            <button className="nav-button py-1 text-xs" onClick={() => uploadController.current?.abort()}>Pause</button>
          </div>}
          {vaultLoading ? <SkeletonRows count={3} /> : visibleJobs.length === 0 && <p className="empty">No matching uploads.</p>}
          {visibleJobs.map(job => {
            const activeStep = pipelineStepIndex(job);
            return <article className="surface-row space-y-2.5" key={job.id}>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="break-all font-medium">{job.name}</span>
                <Status value={job.status} />
              </div>
              {job.status === 'UPLOADING' && <>
                <progress aria-label={`Upload progress for ${job.name}`} className="transfer-progress" value={transfer?.id === job.id ? transfer.bytes : job.bytes_received} max={job.size_bytes || 1} />
                <p className="text-xs text-slate-300">{size(transfer?.id === job.id ? transfer.bytes : job.bytes_received)} / {size(job.size_bytes)} uploaded</p>
              </>}
              {(job.status === 'UPLOADED' || job.status === 'PROCESSING') && (
                <div className="space-y-2">
                  <div className="h-2 w-full overflow-hidden rounded-full bg-white/10">
                    <div className="h-full rounded-full bg-gradient-to-r from-teal-300 via-cyan-300 to-emerald-300 transition-all duration-500"
                         style={{ width: `${Math.max(8, job.progress_pct ?? (job.status === 'UPLOADED' ? 10 : 35))}%` }} />
                  </div>
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-300">
                    <span>{job.detail || 'Processing in background · safe to navigate away'}</span>
                    <span className="font-semibold text-teal-200">{job.progress_pct ?? (job.status === 'UPLOADED' ? 10 : 35)}%</span>
                  </div>
                </div>
              )}
              {job.status !== 'FAILED' && (
                <div className="flex flex-wrap gap-1.5">
                  {PIPELINE_STEPS.map((step, idx) => {
                    const done = idx < activeStep || job.status === 'READY';
                    const current = idx === activeStep && job.status !== 'READY';
                    return <span key={step.key} className={`rounded-full border px-2.5 py-0.5 text-[11px] transition-colors ${
                      done ? 'border-emerald-300/35 bg-emerald-400/15 text-emerald-200'
                      : current ? 'border-teal-300/45 bg-teal-400/20 text-teal-100'
                      : 'border-white/10 bg-white/5 text-slate-400'
                    }`}>{done ? '✓ ' : ''}{step.label}</span>;
                  })}
                </div>
              )}
              {job.error_message && <p className="text-sm text-rose-300">{job.error_message}</p>}
              {(job.status === 'UPLOADING' || job.status === 'FAILED') &&
                <button className="nav-button mt-1" disabled={transferring} onClick={() => choose(job)}>
                  {job.status === 'UPLOADING' ? 'Resume upload' : 'Retry upload'}
                </button>}
            </article>;
          })}
        </section>
      </>}

      {tab === 'chat' && <div className="grid items-start gap-5 md:grid-cols-[16rem_minmax(0,1fr)]">
        <aside className="card space-y-3" aria-label="Conversation history">
          <div className="flex items-center justify-between gap-2">
            <h2 className="font-semibold">Chats</h2>
            <button className="nav-button py-1.5 text-xs" type="button" disabled={asking} onClick={() => openConversation('')}>+ New</button>
          </div>
          {historyLoading ? <SkeletonRows count={4} /> : conversations.length === 0 && <p className="empty text-xs">No conversations yet.</p>}
          <div className="max-h-48 space-y-1.5 overflow-auto pr-1 md:max-h-[65vh]">
            {conversations.map(item => (
              <div key={item.id} className="group flex items-center gap-1">
                <button type="button" className="nav-button min-w-0 flex-1 justify-start truncate text-left" title={item.title}
                  disabled={asking} aria-pressed={conversationId === item.id} onClick={() => openConversation(item.id)}>
                  <span className="truncate">{item.title}</span>
                </button>
                <button type="button" aria-label={`Delete ${item.title}`} disabled={asking}
                  className="rounded-lg p-1.5 text-xs text-slate-400 opacity-0 transition hover:bg-rose-500/20 hover:text-rose-200 group-hover:opacity-100 focus:opacity-100"
                  onClick={() => void removeConversation(item.id)}>✕</button>
              </div>
            ))}
          </div>
        </aside>

        <div className="space-y-4">
          <section className="card flex flex-col space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/10 pb-3">
              <div>
                <h1 className="min-w-0 truncate text-xl font-semibold sm:text-2xl">
                  {conversations.find(item => item.id === conversationId)?.title ?? 'AI Tutor Chat'}
                </h1>
                <p className="text-xs text-slate-300">Answers strictly grounded in your uploaded material with clickable citations.</p>
              </div>
              <span className="status-badge" data-status="READY">
                {aiMode === 'local' ? '🔒 Local Vault Engine' : '⚡ Turbo Cloud Engine'}
              </span>
            </div>

            {loadingHistory && <SkeletonRows count={3} />}
            {!loadingHistory && !asking && messages.length === 0 && (
              <div className="empty space-y-2 text-center">
                <p>{!vaultLoading && !loadError && documents.every(doc => doc.status !== 'indexed')
                  ? 'Upload a file in the Vault and let it finish indexing to ask grounded questions.'
                  : 'Ask a grounded question across all your indexed study materials.'}</p>
              </div>
            )}

            <div aria-live="polite" className="space-y-3">
              {messages.map(item => (
                <article key={item.id} className={item.role === 'user' ? 'chat-bubble-user' : 'chat-bubble-ai'}>
                  <p className={`text-xs font-semibold uppercase tracking-wider ${item.role === 'user' ? 'text-teal-200' : 'text-violet-200'}`}>
                    {item.role === 'user' ? 'You' : 'ContextVault Tutor'}
                  </p>
                  <CitationMessage content={item.content} sources={item.citations} open={setCitation} />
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
                    <span className="text-xs font-medium text-teal-200">Searching your vault &amp; verifying citations</span>
                    <span className="flex items-center gap-1" aria-hidden="true">
                      <span className="typing-dot" /><span className="typing-dot" /><span className="typing-dot" />
                    </span>
                  </div>
                  <BookFlip sources={documents.filter(doc => doc.status === 'indexed').map(doc => doc.name)} />
                </div>
              )}
              {asking && draft && (
                <article className="chat-bubble-ai" aria-live="off">
                  <p className="text-xs font-semibold uppercase tracking-wider text-violet-200">ContextVault Tutor</p>
                  <p className="mt-1 whitespace-pre-wrap break-words leading-relaxed text-slate-100">
                    {draft}
                    <span className="ml-1 inline-block h-4 w-1.5 animate-pulse rounded-sm bg-teal-300 align-middle" />
                  </p>
                </article>
              )}
              {sourcesNote && <p className="text-sm text-amber-200/90">{sourcesNote}</p>}
              <div ref={chatEndRef} />
            </div>

            <form className="flex flex-wrap gap-2 pt-2" onSubmit={ask}>
              <input className="field min-w-0 flex-1" aria-label="Question" placeholder="Ask a question grounded in your indexed files..." value={question} onChange={event => setQuestion(event.target.value)} disabled={asking || loadingHistory} required />
              <button className="primary" disabled={asking || loadingHistory || !question.trim()}>
                {asking && <span className="h-4 w-4 animate-spin rounded-full border-2 border-slate-950 border-t-transparent" />}
                {asking ? 'Thinking…' : 'Ask'}
              </button>
            </form>
          </section>

          <EngineSelector mode={aiMode} onChange={setAiMode} aiConfig={aiConfig} disabled={asking} compact />
        </div>
      </div>}

      {tab === 'analytics' && (
        <Suspense fallback={<div className="skeleton h-48" />}>
          <AnalyticsPanel
            summary={analyticsSummary}
            loading={analyticsLoading}
            days={analyticsDays}
            onChangeDays={setAnalyticsDays}
            onExportCsv={() => api.analyticsCsv(analyticsDays)}
          />
        </Suspense>
      )}

      {tab === 'settings' && <section className="space-y-4">
        <div className="card space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h1 className="text-2xl font-semibold">Workspace &amp; AI Settings</h1>
              <p className="text-sm text-slate-300">
                {profile ? `${profile.email} · ${(profile.role === 'ADMIN' || profile.is_admin) ? 'Administrator (ADMIN)' : 'Member (USER)'}` : 'Demo mode · browser storage'}
              </p>
            </div>
            <div className="flex flex-wrap gap-2">
              {isAdmin && (
                <button type="button" className="primary text-sm" onClick={() => setAdminKeyOpen(true)}>
                  Admin API Key Manager
                </button>
              )}
              {profile && <button className="danger-button" onClick={() => signOut()}>Sign out</button>}
            </div>
          </div>
          <p className="text-sm text-slate-300">
            {mockMode ? 'Set VITE_USE_MOCK_API=false and restart Vite to connect to the live FastAPI backend.' : 'Connected to the live ContextVault API.'}
          </p>
        </div>

        <EngineSelector mode={aiMode} onChange={setAiMode} aiConfig={aiConfig} />

        {aiConfig && <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          <div className="card-hover space-y-1">
            <span className="text-xs font-medium uppercase tracking-wider text-teal-200">Turbo Cloud Engine</span>
            <p className="text-xl font-semibold">{aiConfig.cloud_engine_label}</p>
            <p className="text-xs text-slate-300">
              Status: {aiConfig.cloud_configured ? (aiConfig.vault_status_label ?? 'Persisted in Vault • Survives Restarts') : 'Not configured'}
            </p>
          </div>
          <div className="card-hover space-y-1">
            <span className="text-xs font-medium uppercase tracking-wider text-amber-200">Local Vault Engine</span>
            <p className="text-xl font-semibold">{aiConfig.local_engine_label}</p>
            <p className="text-xs text-slate-300">100% offline private local inference</p>
          </div>
          <div className="card-hover space-y-1">
            <span className="text-xs font-medium uppercase tracking-wider text-violet-200">Retrieval Index</span>
            <p className="text-xl font-semibold">{aiConfig.retrieval_label}</p>
            <p className="text-xs text-slate-300">Mode: {aiConfig.embed_mode === 'cloud' ? 'Cloud Index' : 'Local Private Index'} · Top-K: {aiConfig.top_k} · Min score: {aiConfig.min_score}</p>
          </div>
        </div>}
      </section>}
    </WorkspaceShell>
    {isAdmin && adminKeyOpen && (
      <Suspense fallback={null}>
        <AdminKeyModal
          onLoadConfig={() => api.adminAiConfig()}
          onSaveConfig={payload => api.updateAdminAiConfig(payload)}
          onTestKey={candidate => api.testAdminAiConfig(candidate)}
          onWakeModels={() => api.wakeModels()}
          onUpdated={refreshAiConfig}
          close={() => setAdminKeyOpen(false)}
        />
      </Suspense>
    )}
    {searchOpen && (
      <Suspense fallback={null}>
        <CommandSearchModal
          documents={documents}
          studyDecks={studyDecks}
          onSelectDoc={id => openStudyDoc(id)}
          onNavigate={section => goTo(section)}
          close={() => setSearchOpen(false)}
        />
      </Suspense>
    )}
    {shareTarget && (
      <Suspense fallback={null}>
        <ShareModal
          resourceId={shareTarget.id}
          resourceName={shareTarget.name}
          onLoadShares={id => api.listShares(id)}
          onUpsertShare={(id, email, role) => api.upsertShare(id, email, role)}
          onRemoveShare={(id, email) => api.removeShare(id, email)}
          onSetLinkAccess={(id, role) => api.setLinkAccess(id, role)}
          close={() => setShareTarget(null)}
        />
      </Suspense>
    )}
    {deckModalOpen && (
      <Suspense fallback={null}>
        <SubjectDeckModal
          documents={documents}
          aiMode={aiMode}
          aiConfig={aiConfig}
          onChangeMode={setAiMode}
          onCreate={createDeck}
          close={() => setDeckModalOpen(false)}
        />
      </Suspense>
    )}
    {citation && <CitationPreview source={citation} token={mockMode ? '' : token} close={() => setCitation(null)} />}
    {selected && (
      <DocumentDetails
        document={selected}
        deleting={deletingDocId === selected.id}
        onOpenStudy={() => openStudyDoc(selected.id)}
        onDelete={() => void removeDocument(selected)}
        close={() => setSelected(null)}
      />
    )}
  </div>;
}

function Waves() {
  return <svg className="pointer-events-none absolute inset-x-0 bottom-0 h-16 w-full" viewBox="0 0 1200 80" preserveAspectRatio="none" aria-hidden="true">
    <path className="wave" d="M-100 42 C50 8 200 76 350 42 S650 8 800 42 S1100 76 1300 42 V80 H-100Z" fill="rgba(94,234,212,0.16)" />
    <path className="wave wave-b" d="M-100 52 C80 24 230 80 400 52 S700 24 860 52 S1120 80 1300 52 V80 H-100Z" fill="rgba(34,211,238,0.14)" />
  </svg>;
}

function Status({ value }: { value: string }) {
  const label = ({ UPLOADING: 'Uploading', UPLOADED: 'Queued', PROCESSING: 'Building Kit', READY: 'Ready', FAILED: 'Failed' })[value.toUpperCase()] ?? (value === 'indexed' ? 'Ready' : value);
  return <span className="status-badge" data-status={value.toUpperCase()}>
    {(value === 'PROCESSING' || value === 'UPLOADED') && <span className="h-2 w-2 animate-ping rounded-full bg-teal-300" />}
    {label}
  </span>;
}

function SkeletonRows({ count = 3 }: { count?: number }) {
  return <div role="status" aria-label="Loading" className="space-y-2.5">
    {Array.from({ length: count }, (_, idx) => <div key={idx} className="skeleton h-12" />)}
  </div>;
}

function DocumentDetails({ document, deleting, onOpenStudy, onDelete, close }: {
  document: VaultDocument; deleting: boolean; onOpenStudy: () => void; onDelete: () => void; close: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => { if (!dialog.current?.open) dialog.current?.showModal(); }, []);
  return <dialog ref={dialog} onClose={close} aria-labelledby="document-title" className="card modal">
    <div className="flex items-start justify-between gap-4">
      <h2 id="document-title" className="min-w-0 break-words text-xl font-semibold">{document.name}</h2>
      <button autoFocus className="nav-button" onClick={() => dialog.current?.close()}>Close</button>
    </div>
    <p className="mt-4 flex flex-wrap items-center gap-2 text-sm text-slate-200">
      <Status value={document.status} /> {size(document.size_bytes)} · {document.chunks} searchable chunks
    </p>
    {document.error_message && <p className="mt-3 rounded-xl border border-rose-300/20 bg-rose-500/10 p-3 text-sm text-rose-200">{document.error_message}</p>}
    <div className="mt-6 flex flex-wrap items-center justify-between gap-2 border-t border-white/10 pt-4">
      <button type="button" className="primary" onClick={onOpenStudy}>Open Study Studio →</button>
      <button type="button" className="danger-button" disabled={deleting} onClick={onDelete}>
        {deleting ? 'Removing…' : 'Delete document'}
      </button>
    </div>
  </dialog>;
}
