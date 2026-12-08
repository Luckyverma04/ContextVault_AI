import type {
  AdminAiConfig, AiConfig, AnalyticsSummary, AskInsideResponse, AudioInterviewPrefetchResponse, AudioInterviewStartResponse, AudioInterviewTurnResponse, Conversation, DocumentShareEntry, DocumentSharesResponse, DocumentTechProfile, JdQuestionsResponse, Message, NotificationsFeed, ProviderSlotConfig, StudyDeck, StudyDeckCreateRequest, StudyKit, StudyKitResponse, StudyLanguage, StudyProgress, UploadJob, VivaEvaluateRequest, VivaEvaluation, WeakSpotDrillResponse,
} from './client';
import { buildAnkiCsv, buildStudyKitMarkdown } from '../utils/exportUtils.ts';

type MockJob = UploadJob & { completed?: number; mode?: string };
type MockConversation = Conversation & { messages: Message[] };
type MockProviderKey = { id: string; label: string; rawKey: string; enabled: boolean };
type MockProviderSlot = { id: string; label: string; role_badge?: string; description: string; enabled: boolean; model: string; base_url: string; keys: MockProviderKey[] };
type State = {
  jobs: MockJob[];
  conversations: MockConversation[];
  progress: Record<string, StudyProgress>;
  decks: StudyDeck[];
  adminKey?: string | null;
  dailyLimit?: number;
  autoFailover?: boolean;
  allowVideoDefault?: boolean;
  providerSlots?: MockProviderSlot[];
  shares?: Record<string, { link_access?: 'viewer' | 'editor' | null; list: DocumentShareEntry[] }>;
};
const key = 'contextvault.mock.dashboard';

const DEFAULT_MOCK_SLOTS = (primaryKey: string | null): MockProviderSlot[] => [
  {
    id: 'cloud_primary',
    label: 'Turbo Cloud Slot A',
    role_badge: 'Upload & Ingestion Only (Protected Quota)',
    description: 'Upload & Ingestion Only — Protected high-context document, media & initial Study Kit engine',
    enabled: true,
    model: 'neural-studio-v2',
    base_url: 'cloud://primary-upload-only',
    keys: primaryKey ? [{ id: 'cloud_primary:0', label: 'Turbo Cloud Slot A Key #1', rawKey: primaryKey, enabled: true }] : [],
  },
  {
    id: 'fast_edge',
    label: 'Fast Edge Engine',
    role_badge: 'Primary Live Interview, Audio & Q&A Engine',
    description: 'Primary Live Engine — Ultra-fast interactive Q&A, AI Interviewer, JD Questions & audio STT',
    enabled: false,
    model: 'edge-oss-20b',
    base_url: 'cloud://fast-edge-live',
    keys: [],
  },
  {
    id: 'backup_router',
    label: 'Backup Cloud Router',
    role_badge: 'Multi-Model Interactive Backup',
    description: 'Multi-model resilient backup routing pool for interactive queries',
    enabled: false,
    model: 'router-balanced-pool',
    base_url: 'cloud://backup-router',
    keys: [],
  },
  {
    id: 'deep_neural',
    label: 'Deep Neural Engine',
    role_badge: 'Deep Technical Reasoning Backup',
    description: 'Deep-reasoning & cost-efficient technical interview backup',
    enabled: false,
    model: 'deep-reasoner-v1',
    base_url: 'cloud://deep-neural-engine',
    keys: [],
  },
  {
    id: 'local_vault',
    label: 'Local Vault Engine',
    role_badge: 'Automatic Zero-Downtime Backup Engine (Local / Cloud Key)',
    description: 'Automatic Zero-Downtime Backup — Keyless local runtime or encrypted cloud key endpoint',
    enabled: true,
    model: 'vault-qwen-7b',
    base_url: 'vault://local-or-cloud-backup',
    keys: [],
  },
];

function load(): State {
  try {
    const parsed = JSON.parse(localStorage.getItem(key) || 'null');
    const adminKey = parsed && Object.prototype.hasOwnProperty.call(parsed, 'adminKey') ? parsed.adminKey : 'demo-cloud-key-9842';
    return {
      jobs: parsed?.jobs ?? [],
      conversations: parsed?.conversations ?? [],
      progress: parsed?.progress ?? {},
      decks: parsed?.decks ?? [],
      adminKey,
      dailyLimit: typeof parsed?.dailyLimit === 'number' ? parsed.dailyLimit : 20,
      autoFailover: Boolean(parsed?.autoFailover ?? true),
      allowVideoDefault: Boolean(parsed?.allowVideoDefault ?? false),
      providerSlots: parsed?.providerSlots ?? DEFAULT_MOCK_SLOTS(adminKey),
      shares: parsed?.shares ?? {},
    };
  } catch {
    return {
      jobs: [], conversations: [], progress: {}, decks: [],
      adminKey: 'demo-cloud-key-9842', dailyLimit: 20,
      autoFailover: true, allowVideoDefault: false,
      providerSlots: DEFAULT_MOCK_SLOTS('demo-cloud-key-9842'),
      shares: {},
    };
  }
}

function save(state: State) {
  localStorage.setItem(key, JSON.stringify(state));
}

function buildMockKit(id: string, name: string, mode = 'cloud'): StudyKit {
  const cite = { ref: 1, title: name, file_id: id, score: 0.94, source_type: 'pdf', locator_label: 'p. 1' };
  return {
    summary: {
      overview: `Structured study guide generated for ${name}. Highlights core concepts, architectural tradeoffs, and high-yield exam takeaways grounded in the uploaded material.`,
      key_takeaways: [
        `Primary concepts and definitions extracted cleanly from ${name}.`,
        'Retrieval-augmented workflows reduce hallucination by grounding answers in numbered source chunks.',
        'Separating ingestion from indexing enables instant UI feedback and background batch embedding.',
      ],
      definitions: [
        { term: 'Grounded Citation', definition: 'An inline [n] reference bound to an exact page or media timestamp in the source file.', citation: cite },
        { term: 'Hybrid Retrieval', definition: 'Combines dense vector cosine similarity with exact full-text keyword matching.', citation: cite },
      ],
      highlights: [
        'Low sampling temperature (0.15) improves factual adherence during exam & viva generation.',
        'Chunk overlap preserves cross-boundary definitions and formulas.',
      ],
    },
    mcqs: [
      {
        id: 'mcq-1',
        question: `Why does ${name}'s study workflow bind every claim to a numbered excerpt?`,
        options: [
          'To trace answers back to exact verified locations and avoid fabrication',
          'To increase model creativity during open-ended brainstorming',
          'To bypass chunking during document ingestion',
          'To replace vector embeddings with random sampling',
        ],
        correct_index: 0,
        explanation: 'Numbered excerpts allow the system to validate every inline [n] citation against actual retrieved chunks.',
        difficulty: 'Easy',
        citation: cite,
      },
      {
        id: 'mcq-2',
        question: 'Which approach improves recall for exact IDs, names, and technical terms alongside semantic search?',
        options: [
          'Increasing temperature to 1.8',
          'Hybrid retrieval combining pgvector similarity with full-text keyword search',
          'Dropping chunk overlap to zero',
          'Disabling system instructions',
        ],
        correct_index: 1,
        explanation: 'Hybrid search fuses semantic similarity with exact lexical matching.',
        difficulty: 'Medium',
        citation: cite,
      },
    ],
    flashcards: [
      { id: 'card-1', front: 'What does strict RAG grounding enforce?', back: 'Answering solely from retrieved source excerpts and stating plainly when info is missing.', tag: 'Concept', citation: cite },
      { id: 'card-2', front: 'Why use overlapping chunks?', back: 'Prevents key definitions or formulas from being split across chunk boundaries.', tag: 'Architecture', citation: cite },
      { id: 'card-3', front: 'Turbo Cloud vs Local Vault Mode?', back: 'Turbo Cloud Engine runs fast study-kit generation; Local Vault Engine keeps inference 100% offline locally.', tag: 'Key Fact', citation: cite },
    ],
    viva_questions: [
      {
        id: 'viva-1',
        question: `Explain the core takeaway from ${name} and how you would apply it in practice.`,
        model_answer: `In ${name}, the central idea centers on structuring information into verifiable, indexed units so retrieval and reasoning remain auditable [1].`,
        difficulty: 'Easy',
        category: 'Concept',
        citation: cite,
      },
      {
        id: 'viva-2',
        question: 'If a follow-up user query says "tell me more about that", why does naive retrieval fail?',
        model_answer: 'Naive retrieval embeds the pronoun phrase alone without prior conversation context, retrieving unrelated chunks unless query rewriting carries forward the active topic.',
        difficulty: 'Hard',
        category: 'Scenario',
        citation: cite,
      },
    ],
    suggested_questions: [
      `What are the 3 most testable concepts in ${name}?`,
      'Walk me through a tricky viva scenario from this material.',
      'Summarize the key definitions with exact page/timestamp references.',
    ],
    provider: mode === 'local' ? 'local' : 'cloud',
    model: mode === 'local' ? 'Local Vault v2' : 'ContextVault Neural v2',
    generated_at: new Date().toISOString(),
  };
}

function current(job: MockJob): UploadJob {
  if (!job.completed) return job;
  const age = Date.now() - job.completed;
  if (age < 900) return { ...job, status: 'UPLOADED', stage: 'queued', progress_pct: 10, detail: 'Queued for background indexing...' };
  if (age < 2000) return { ...job, status: 'PROCESSING', stage: 'extracting', progress_pct: 40, detail: 'Reading & extracting content...' };
  if (age < 3200) return { ...job, status: 'PROCESSING', stage: 'study_kit', progress_pct: 82, detail: 'Creating MCQs, flashcards & viva prep...' };
  return { ...job, status: 'READY', stage: 'ready', progress_pct: 100, detail: 'Study kit ready' };
}

export const mockApi = {
  aiConfig: async (): Promise<AiConfig> => {
    const s = load();
    const configured = Boolean(s.adminKey);
    return {
      mode: 'hybrid',
      active_engine: configured ? 'cloud' : 'local',
      cloud_configured: configured,
      cloud_engine_label: 'ContextVault Neural v2',
      local_engine_label: 'Local Vault v2',
      retrieval_label: 'Hybrid Vector + Keyword',
      embed_mode: 'local',
      top_k: 6,
      min_score: 0.3,
      auto_failover: Boolean(s.autoFailover ?? true),
      allow_video_default: Boolean(s.allowVideoDefault ?? false),
      vault_persisted: configured,
      vault_status_label: configured ? 'Persisted in Vault • Survives Restarts' : 'Not Configured',
    };
  },
  adminAiConfig: async (): Promise<AdminAiConfig> => {
    const s = load();
    const raw = s.adminKey ?? '';
    const last4 = raw ? raw.slice(-4) : null;
    const defaults = DEFAULT_MOCK_SLOTS(raw);
    const slots: ProviderSlotConfig[] = (s.providerSlots ?? defaults).map(slot => {
      const def = defaults.find(d => d.id === slot.id);
      return {
        id: slot.id,
        label: slot.label,
        role_badge: slot.role_badge ?? def?.role_badge,
        description: slot.description,
        enabled: slot.enabled,
        model: slot.model,
        base_url: slot.base_url,
        keyless_local_ready: slot.id === 'local_vault' && slot.keys.length === 0,
        keys: slot.keys.map((k, idx) => ({
          id: `${slot.id}:${idx}`,
          label: k.label,
          masked_key: `Configured ••••${k.rawKey.slice(-4)}`,
          key_last4: k.rawKey.slice(-4),
          enabled: k.enabled,
        })),
      };
    });
    const anyCloud = Boolean(raw) || slots.some(sl => sl.enabled && sl.keys.some(k => k.enabled));
    return {
      cloud_configured: anyCloud,
      vault_persisted: anyCloud,
      vault_status_label: anyCloud ? 'Persisted in Vault • Survives Restarts' : 'Not Persisted Yet',
      masked_key: raw ? `Configured ••••${last4}` : 'Not Configured',
      key_last4: last4,
      active_engine: anyCloud ? 'cloud' : 'local',
      cloud_engine_label: 'ContextVault Neural v2',
      local_engine_label: 'Local Vault v2',
      retrieval_label: 'Hybrid Vector + Keyword',
      top_k: 6,
      min_score: 0.3,
      daily_limit: s.dailyLimit ?? 20,
      auto_failover: Boolean(s.autoFailover ?? true),
      allow_video_default: Boolean(s.allowVideoDefault ?? false),
      provider_slots: slots,
      router_status: {
        cascade: [
          { tier: 'Tier 1 Flash', calls_today: 4, resting: null },
          { tier: 'Tier 2 Flash', calls_today: 0, resting: null },
        ],
        active_tiers: 2,
        resting_tiers: 0,
        next_daily_reset_ist: '1:30 pm IST',
      },
    };
  },
  updateAdminAiConfig: async (payload: {
    cloud_api_key?: string;
    clear_key?: boolean;
    test_connection?: boolean;
    daily_limit?: number;
    auto_failover?: boolean;
    allow_video_default?: boolean;
    provider_updates?: Record<string, Record<string, unknown>>;
  }): Promise<AdminAiConfig> => {
    const state = load();
    state.providerSlots ??= DEFAULT_MOCK_SLOTS(state.adminKey ?? null);
    if (payload.clear_key) {
      state.adminKey = null;
      const primary = state.providerSlots.find(s => s.id === 'cloud_primary');
      if (primary) primary.keys = [];
    } else if (payload.cloud_api_key !== undefined) {
      state.adminKey = payload.cloud_api_key.trim() || null;
      const primary = state.providerSlots.find(s => s.id === 'cloud_primary');
      if (primary && state.adminKey) {
        primary.enabled = true;
        primary.keys = [{ id: 'cloud_primary:0', label: 'Turbo Cloud Slot A Key #1', rawKey: state.adminKey, enabled: true }];
      }
    }
    if (typeof payload.daily_limit === 'number') state.dailyLimit = Math.max(0, payload.daily_limit);
    if (typeof payload.auto_failover === 'boolean') state.autoFailover = payload.auto_failover;
    if (typeof payload.allow_video_default === 'boolean') state.allowVideoDefault = payload.allow_video_default;
    if (payload.provider_updates) {
      for (const [pid, upd] of Object.entries(payload.provider_updates)) {
        const slot = state.providerSlots.find(s => s.id === pid);
        if (!slot) continue;
        if (typeof upd.enabled === 'boolean') slot.enabled = upd.enabled;
        if (typeof upd.model === 'string' && upd.model.trim()) slot.model = upd.model.trim();
        if (typeof upd.base_url === 'string' && upd.base_url.trim()) slot.base_url = upd.base_url.trim();
        if (typeof upd.add_key === 'string' && upd.add_key.trim()) {
          slot.enabled = true;
          slot.keys.push({
            id: `${pid}:${slot.keys.length}`,
            label: typeof upd.add_key_label === 'string' && upd.add_key_label.trim() ? upd.add_key_label.trim() : `${slot.label} Key #${slot.keys.length + 1}`,
            rawKey: upd.add_key.trim(),
            enabled: true,
          });
        }
        if (typeof upd.remove_key_id === 'string') {
          slot.keys = slot.keys.filter((_, idx) => `${pid}:${idx}` !== upd.remove_key_id);
        }
        if (typeof upd.toggle_key_id === 'string') {
          slot.keys = slot.keys.map((k, idx) => `${pid}:${idx}` === upd.toggle_key_id ? { ...k, enabled: !k.enabled } : k);
        }
        slot.keys = slot.keys.map((k, idx) => ({ ...k, id: `${pid}:${idx}` }));
        if (pid === 'cloud_primary') state.adminKey = slot.keys.find(k => k.enabled)?.rawKey ?? null;
      }
    }
    save(state);
    const cfg = await mockApi.adminAiConfig();
    return {
      ...cfg,
      connection_test: payload.test_connection && state.adminKey
        ? { ok: true, message: 'Cloud AI Engine connected and verified (demo).' }
        : null,
    };
  },
  wakeModels: async () => ({
    woken: 0,
    router_status: (await mockApi.adminAiConfig()).router_status!,
  }),
  notifications: async (): Promise<NotificationsFeed> => {
    const state = load();
    const limit = state.dailyLimit ?? 20;
    const used = state.jobs.filter(j => j.completed).length;
    return {
      items: [],
      usage: { limit, used, left: Math.max(0, limit - used), unlimited: limit === 0, next_free: '1:30 pm' },
    };
  },
  analyticsSummary: async (days = 14): Promise<AnalyticsSummary> => {
    const state = load();
    const jobs = state.jobs.map(current);
    const readyCount = jobs.filter(j => j.status === 'READY').length;
    const totalCalls = Math.max(readyCount * 2, state.decks.length + state.conversations.length);
    const limit = state.dailyLimit ?? 20;
    return {
      window_days: days,
      usage: { limit, used: jobs.length, left: Math.max(0, limit - jobs.length), unlimited: limit === 0, next_free: '1:30 pm' },
      overview: {
        total_calls: totalCalls,
        ok_calls: totalCalls,
        error_calls: 0,
        success_rate_pct: 100,
        fallback_calls: 0,
        total_tokens: totalCalls * 1850,
        p50_latency_ms: 920,
        p90_latency_ms: 1480,
        uploads_ready: readyCount,
        uploads_failed: jobs.filter(j => j.status === 'FAILED').length,
        upload_p50_sec: 3.1,
        upload_p90_sec: 4.8,
        avg_quiz_pct: 84,
      },
      by_step: [
        { step: 'study_kit', calls: Math.max(1, readyCount), p50_ms: 980, p90_ms: 1450, tokens: Math.max(1, readyCount) * 2400 },
        { step: 'ask', calls: Math.max(1, state.conversations.length), p50_ms: 720, p90_ms: 1120, tokens: Math.max(1, state.conversations.length) * 950 },
      ],
      engine_breakdown: [
        { engine: 'Turbo Cloud Neural v2', calls: Math.max(1, totalCalls) },
      ],
      upload_timings: { kept: jobs.length, max: 200, uploads: [] },
    };
  },
  analyticsCsv: async () => new Blob(['Timestamp,Step,Engine,Status,DurationMs,Tokens,FallbackUsed,ErrorKind\n'], { type: 'text/csv;charset=utf-8' }),
  listShares: async (id: string): Promise<DocumentSharesResponse> => {
    const entry = load().shares?.[id];
    return { file_id: id, link_access: entry?.link_access ?? null, shares: entry?.list ?? [] };
  },
  upsertShare: async (id: string, email: string, role: 'viewer' | 'editor') => {
    const state = load();
    state.shares ??= {};
    const entry = state.shares[id] ?? { link_access: null, list: [] };
    const clean = email.trim().toLowerCase();
    entry.list = [...entry.list.filter(item => item.email !== clean), { email: clean, role, created_at: new Date().toISOString() }];
    state.shares[id] = entry;
    save(state);
    return { file_id: id, email: clean, role };
  },
  removeShare: async (id: string, email: string) => {
    const state = load();
    const clean = email.trim().toLowerCase();
    if (state.shares?.[id]) {
      state.shares[id].list = state.shares[id].list.filter(item => item.email !== clean);
      save(state);
    }
    return { removed: clean };
  },
  setLinkAccess: async (id: string, role: 'viewer' | 'editor' | null) => {
    const state = load();
    state.shares ??= {};
    const entry = state.shares[id] ?? { link_access: null, list: [] };
    entry.link_access = role;
    state.shares[id] = entry;
    save(state);
    return { file_id: id, link_access: role };
  },
  testAdminAiConfig: async (input?: string | { cloud_api_key?: string; provider_id?: string }) => {
    const rawKey = typeof input === 'string' ? input : input?.cloud_api_key;
    const keyVal = (rawKey ?? load().adminKey ?? '').trim();
    if (!keyVal) throw new Error('No Cloud AI API key configured to test.');
    return { ok: true, message: 'Cloud AI Engine connected and verified (demo).' };
  },
  jobs: async () => load().jobs.map(current),
  documents: async () => {
    const state = load();
    return state.jobs.map(current).filter(job => job.status === 'READY').map(job => ({
      id: job.id,
      name: job.name,
      status: 'indexed',
      size_bytes: job.size_bytes,
      chunks: Math.max(2, Math.ceil(job.size_bytes / 1800)),
      study_kit_status: 'ready' as const,
      study_stats: { mcqs: 2, flashcards: 3, viva: 2 },
      study_progress: state.progress[job.id] ?? {},
    }));
  },
  deleteDocument: async (id: string) => {
    const state = load();
    state.jobs = state.jobs.filter(job => job.id !== id);
    delete state.progress[id];
    save(state);
    return { deleted: id };
  },
  studyKit: async (id: string): Promise<StudyKitResponse> => {
    const state = load();
    const deck = state.decks.find(item => item.id === id);
    if (deck) {
      return {
        file_id: deck.id,
        document_name: deck.title,
        status: deck.status,
        error: null,
        study_kit: deck.study_kit ?? null,
        progress: state.progress[deck.id] ?? deck.progress ?? {},
      };
    }
    const job = state.jobs.find(item => item.id === id);
    if (!job) throw new Error('Document not found.');
    return {
      file_id: id,
      document_name: job.name,
      status: 'ready',
      error: null,
      study_kit: buildMockKit(id, job.name, job.mode),
      progress: state.progress[id] ?? {},
    };
  },
  regenerateStudyKit: async (id: string, mode?: string): Promise<StudyKitResponse> => {
    const state = load();
    const deck = state.decks.find(item => item.id === id);
    if (deck) {
      const updated = buildMockKit(deck.source_file_ids[0] ?? deck.id, deck.title, mode || 'cloud');
      deck.study_kit = updated;
      deck.provider = mode === 'local' ? 'local' : 'cloud';
      save(state);
      return {
        file_id: deck.id,
        document_name: deck.title,
        status: 'ready',
        error: null,
        study_kit: updated,
        progress: state.progress[deck.id] ?? {},
      };
    }
    const job = state.jobs.find(item => item.id === id);
    if (!job) throw new Error('Document not found.');
    job.mode = mode || 'cloud';
    save(state);
    return {
      file_id: id,
      document_name: job.name,
      status: 'ready',
      error: null,
      study_kit: buildMockKit(id, job.name, job.mode),
      progress: state.progress[id] ?? {},
    };
  },
  listStudyDecks: async (): Promise<StudyDeck[]> => {
    const state = load();
    return state.decks.map(deck => ({ ...deck, progress: state.progress[deck.id] ?? deck.progress ?? {} }));
  },
  getStudyDeck: async (deckId: string): Promise<StudyDeck> => {
    const state = load();
    const deck = state.decks.find(item => item.id === deckId);
    if (!deck) throw new Error('Study deck not found.');
    return { ...deck, progress: state.progress[deck.id] ?? deck.progress ?? {} };
  },
  createStudyDeck: async (payload: StudyDeckCreateRequest): Promise<StudyDeck> => {
    await new Promise(resolve => setTimeout(resolve, 250));
    const title = payload.title.trim();
    if (!title) throw new Error('Deck title must not be empty.');
    const uniqueIds = [...new Set(payload.file_ids)];
    if (uniqueIds.length < 2 || uniqueIds.length > 5) {
      throw new Error('Select between 2 and 5 documents to combine.');
    }
    const state = load();
    const sourceDocs = uniqueIds.map(fid => {
      const job = state.jobs.find(item => item.id === fid);
      if (!job) throw new Error(`Document '${fid}' was not found.`);
      return { id: job.id, name: job.name, source_type: 'pdf' };
    });
    const deckId = `deck-${crypto.randomUUID().replace(/-/g, '').slice(0, 24)}`;
    const primary = sourceDocs[0];
    const secondary = sourceDocs[1];
    const citeA = { ref: 1, title: primary.name, file_id: primary.id, score: 0.96, source_type: 'pdf', locator_label: 'p. 2' };
    const citeB = { ref: 2, title: secondary.name, file_id: secondary.id, score: 0.93, source_type: 'pdf', locator_label: 'p. 5' };
    const baseKit = buildMockKit(primary.id, title, payload.mode);
    const multiKit: StudyKit = {
      ...baseKit,
      summary: {
        ...baseKit.summary,
        overview: `Unified Subject Study Deck "${title}" synthesizing ${sourceDocs.map(d => d.name).join(', ')}. Connects shared foundations across all selected sources.`,
        definitions: [
          { term: `Core Concept (${primary.name})`, definition: 'Primary definition synthesized from the first source document.', citation: citeA },
          { term: `Cross-Topic Link (${secondary.name})`, definition: 'Complementary mechanism synthesized from the second source document.', citation: citeB },
        ],
      },
      mcqs: baseKit.mcqs.map((m, idx) => ({ ...m, citation: idx % 2 === 0 ? citeA : citeB })),
      flashcards: baseKit.flashcards.map((c, idx) => ({ ...c, citation: idx % 2 === 0 ? citeA : citeB })),
      viva_questions: baseKit.viva_questions.map((v, idx) => ({ ...v, citation: idx % 2 === 0 ? citeA : citeB })),
    };
    const deck: StudyDeck = {
      id: deckId,
      title,
      status: 'ready',
      source_file_ids: sourceDocs.map(d => d.id),
      source_documents: sourceDocs,
      chunks: sourceDocs.length * 4,
      study_stats: { mcqs: multiKit.mcqs.length, flashcards: multiKit.flashcards.length, viva: multiKit.viva_questions.length },
      progress: {},
      provider: payload.mode === 'local' ? 'local' : 'cloud',
      model: payload.mode === 'local' ? 'Local Vault v2' : 'ContextVault Neural v2',
      created_at: new Date().toISOString(),
      study_kit: multiKit,
    };
    state.decks.unshift(deck);
    save(state);
    return deck;
  },
  deleteStudyDeck: async (deckId: string) => {
    const state = load();
    state.decks = state.decks.filter(item => item.id !== deckId);
    delete state.progress[deckId];
    save(state);
    return { deleted: deckId };
  },
  exportStudyKit: async (id: string, format: 'md' | 'csv'): Promise<Blob> => {
    const res = await mockApi.studyKit(id);
    if (!res.study_kit) throw new Error('Study kit not available.');
    const content = format === 'csv'
      ? buildAnkiCsv(res.document_name, res.study_kit)
      : buildStudyKitMarkdown(res.document_name, res.study_kit);
    return new Blob([content], { type: format === 'csv' ? 'text/csv;charset=utf-8' : 'text/markdown;charset=utf-8' });
  },
  saveStudyProgress: async (id: string, update: Partial<StudyProgress> & { quiz_score?: number; quiz_total?: number }) => {
    const state = load();
    const prev = state.progress[id] ?? {};
    const next = { ...prev };
    if (update.quiz_score !== undefined && update.quiz_total) {
      const pct = Math.round((Math.max(0, update.quiz_score) / Math.max(1, update.quiz_total)) * 100);
      next.last_quiz_score = update.quiz_score;
      next.last_quiz_total = update.quiz_total;
      next.best_quiz_pct = Math.max(prev.best_quiz_pct ?? 0, pct);
      next.attempts = (prev.attempts ?? 0) + 1;
    }
    if (update.mastered_card_ids !== undefined) next.mastered_card_ids = update.mastered_card_ids;
    if (update.review_card_ids !== undefined || update.needs_review_cards !== undefined) {
      const reviewList = update.needs_review_cards ?? update.review_card_ids ?? [];
      next.review_card_ids = reviewList;
      next.needs_review_cards = reviewList;
    }
    if (update.missed_mcqs !== undefined) next.missed_mcqs = [...new Set(update.missed_mcqs)];
    if (update.viva_scores !== undefined) next.viva_scores = { ...(prev.viva_scores ?? {}), ...update.viva_scores };
    state.progress[id] = next;
    save(state);
    return { file_id: id, progress: next };
  },
  generateWeakSpotDrill: async (id: string): Promise<WeakSpotDrillResponse> => {
    await new Promise(resolve => setTimeout(resolve, 250));
    const state = load();
    const deck = state.decks.find(item => item.id === id);
    const job = state.jobs.find(item => item.id === id);
    if (!deck && !job) throw new Error('Document not found.');
    const kit = deck?.study_kit ?? buildMockKit(id, job!.name, job!.mode);
    const sourceName = deck ? deck.title : job!.name;
    const citeFileId = deck?.source_file_ids[0] ?? id;
    const prog = state.progress[id] ?? {};
    const missedIds = prog.missed_mcqs ?? [];
    const reviewIds = prog.needs_review_cards ?? prog.review_card_ids ?? [];
    const lowVivaIds = Object.entries(prog.viva_scores ?? {})
      .filter(([, entry]) => entry.score < 7)
      .map(([vid]) => vid);

    const topics: string[] = [];
    for (const mid of missedIds) {
      const found = kit.mcqs.find(m => m.id === mid);
      topics.push(found ? found.question.slice(0, 72) : mid);
    }
    for (const cid of reviewIds) {
      const found = kit.flashcards.find(c => c.id === cid);
      topics.push(found ? found.front.slice(0, 72) : cid);
    }
    for (const vid of lowVivaIds) {
      const found = kit.viva_questions.find(v => v.id === vid);
      topics.push(found ? found.question.slice(0, 72) : vid);
    }
    const uniqueTopics = [...new Set(topics)].slice(0, 6);
    if (!uniqueTopics.length) {
      return {
        has_weak_spots: false,
        message: 'No weak spots recorded yet. Miss a quiz question, flag a flashcard as Needs Review, or score below 7/10 in Viva.',
        weak_topics: [],
        mcqs: [],
        flashcards: [],
        citations: [],
      };
    }

    const cite = { ref: 1, title: sourceName, file_id: citeFileId, score: 0.95, source_type: 'pdf', locator_label: 'p. 1' };
    const mcqs = Array.from({ length: 6 }, (_, idx) => {
      const topic = uniqueTopics[idx % uniqueTopics.length];
      return {
        id: `drill-mcq-${idx + 1}`,
        question: `Follow-up check ${idx + 1} on "${topic}": which principle ensures grounded accuracy?`,
        options: [
          'Verifying claims strictly against numbered source excerpts with low temperature',
          'Generating answers without consulting retrieved document passages',
          'Using zero chunk overlap across all sections',
          'Mixing incompatible embedding spaces',
        ],
        correct_index: 0,
        explanation: `Targeted remediation for "${topic}": grounded retrieval keeps responses aligned with source evidence.`,
        difficulty: (idx % 2 === 0 ? 'Medium' : 'Hard') as 'Medium' | 'Hard',
        citation: cite,
      };
    });
    const flashcards = uniqueTopics.slice(0, 3).map((topic, idx) => ({
      id: `drill-card-${idx + 1}`,
      front: `Quick Revision: ${topic}`,
      back: 'Review the cited source passage, verify exact definitions, and test recall before re-attempting the quiz.',
      tag: 'Weak Spot',
      citation: cite,
    }));
    return {
      has_weak_spots: true,
      weak_topics: uniqueTopics,
      mcqs,
      flashcards,
      citations: [cite],
    };
  },
  evaluateViva: async (id: string, payload: VivaEvaluateRequest): Promise<VivaEvaluation> => {
    await new Promise(resolve => setTimeout(resolve, 300));
    const userWords = new Set(payload.user_answer.toLowerCase().split(/\W+/).filter(w => w.length >= 4));
    const modelWords = payload.model_answer.toLowerCase().split(/\W+/).filter(w => w.length >= 4);
    const uniqueModel = [...new Set(modelWords)];
    const matched = uniqueModel.filter(w => userWords.has(w));
    const missed = uniqueModel.filter(w => !userWords.has(w)).slice(0, 3);
    const ratio = uniqueModel.length ? matched.length / uniqueModel.length : 0.6;
    const score = Math.max(1, Math.min(10, Math.round(ratio * 10) + (payload.user_answer.trim().length > 40 ? 1 : 0)));
    const verdict: VivaEvaluation['verdict'] = score >= 8 ? 'Strong' : score >= 5 ? 'Partial' : 'Needs Work';
    const baseCites = payload.citations?.length
      ? payload.citations.map((c, idx) => ({ ...c, ref: idx + 1 }))
      : [{ ref: 1, title: 'Demo document', file_id: id, score: 0.92, source_type: 'pdf', locator_label: 'p. 1' }];

    const state = load();
    const prev = state.progress[id] ?? {};
    const nextProgress: StudyProgress = { ...prev };
    if (payload.question_id) {
      nextProgress.viva_scores = {
        ...(prev.viva_scores ?? {}),
        [payload.question_id]: { score, verdict },
      };
      state.progress[id] = nextProgress;
      save(state);
    }

    return {
      score,
      verdict,
      strengths: matched.length
        ? [`Addressed key concepts: ${matched.slice(0, 4).join(', ')}.`]
        : ['Provided an initial attempt addressing the prompt.'],
      missed_points: missed.length
        ? [`Consider elaborating on: ${missed.join(', ')}.`]
        : [],
      improved_answer: `${payload.model_answer.replace(/\s*\[\d+\]\s*$/, '')} [1]`,
      citations: baseCites,
      progress: nextProgress,
    };
  },
  techProfile: async (id: string): Promise<DocumentTechProfile> => {
    const state = load();
    const job = state.jobs.find(j => j.id === id);
    return {
      file_id: id,
      document_name: job?.name ?? 'Resume / Notes',
      languages: ['Python', 'TypeScript', 'SQL', 'JavaScript'],
      frameworks: ['FastAPI', 'React', 'PostgreSQL', 'Docker'],
      suggested_tags: ['Python', 'TypeScript', 'SQL', 'FastAPI', 'React', 'PostgreSQL'],
      highlights: ['Built multi-provider RAG workspace with chunked resume indexing', 'Designed PostgreSQL pgvector hybrid retrieval pipeline'],
    };
  },
  startAudioInterview: async (id: string, payload: { tech_tags?: string[]; jd_text?: string; language?: StudyLanguage }): Promise<AudioInterviewStartResponse> => {
    const tags = payload.tech_tags?.length ? payload.tech_tags : ['Python', 'FastAPI'];
    const langPrefix = payload.language === 'hinglish' ? '[Hinglish] ' : payload.language === 'hindi' ? '[Hindi] ' : '';
    return {
      question: `${langPrefix}Tell me how you designed ${tags[0]} & ${tags[1] ?? 'system reliability'} in your project, including key scaling trade-offs.`,
      focus_tag: tags[0],
      expected_points: ['Architecture rationale', 'Latency & concurrency choices', 'Error handling & observability'],
      interviewer_note: 'Explain the concrete problem you solved, why you picked that stack, and any bottleneck you fixed.',
      connection_rationale: payload.jd_text?.trim() ? 'Opening probe anchored to your resume, selected stack, and JD criteria.' : 'Opening probe anchored to your resume & stack.',
      tech_tags: tags,
      citation: { ref: 1, title: load().jobs.find(j => j.id === id)?.name ?? 'Document', file_id: id, score: 0.92, source_type: 'pdf', locator_label: 'p. 1' },
    };
  },
  prefetchAudioInterview: async (id: string, payload: { current_question: string; last_user_answer?: string; last_verdict?: string; tech_tags?: string[]; language?: StudyLanguage }): Promise<AudioInterviewPrefetchResponse> => {
    const tags = payload.tech_tags?.length ? payload.tech_tags : ['Python', 'FastAPI'];
    const nextTag = tags[1] ?? tags[0];
    const langPrefix = payload.language === 'hinglish' ? '[Hinglish] ' : payload.language === 'hindi' ? '[Hindi] ' : '';
    const snippet = (payload.last_user_answer || '').trim().slice(0, 48);
    const rationale = snippet
      ? `Building on "${snippet}..." (${payload.last_verdict || 'Follow-up'})`
      : `Connected deeper ${nextTag} follow-up`;
    return {
      question: `${langPrefix}Building on that ${nextTag} point, how would you isolate cascading timeouts or lock contention under peak load?`,
      focus_tag: nextTag,
      expected_points: ['Backpressure & bounded pools', 'Circuit-breaker / cooldowns', 'Metrics & alerts'],
      interviewer_note: 'Focus on concrete numbers, isolation boundaries, and graceful degradation.',
      connection_rationale: rationale,
      citation: { ref: 1, title: load().jobs.find(j => j.id === id)?.name ?? 'Document', file_id: id, score: 0.9, source_type: 'pdf', locator_label: 'p. 1' },
    };
  },
  audioInterviewTurn: async (id: string, payload: { question: string; user_answer: string; tech_tags?: string[]; language?: StudyLanguage }): Promise<AudioInterviewTurnResponse> => {
    await new Promise(resolve => setTimeout(resolve, 250));
    const words = payload.user_answer.trim().split(/\s+/).length;
    const score = words >= 18 ? 8 : words >= 8 ? 6 : 3;
    const verdict = score >= 8 ? 'Strong' : score >= 5 ? 'Partial' : 'Needs Work';
    const nextTag = payload.tech_tags?.[1] ?? payload.tech_tags?.[0] ?? 'Architecture';
    const langPrefix = payload.language === 'hinglish' ? '[Hinglish] ' : payload.language === 'hindi' ? '[Hindi] ' : '';
    return {
      score,
      verdict,
      strengths: ['Clearly addressed core system behavior.'],
      missed_points: score < 8 ? ['Add concrete latency numbers or failure-recovery edge cases.'] : [],
      improved_answer: `${langPrefix}A strong response connects your ${nextTag} design choices directly to measurable outcomes [1].`,
      citations: [{ ref: 1, title: load().jobs.find(j => j.id === id)?.name ?? 'Document', file_id: id, score: 0.9, source_type: 'pdf', locator_label: 'p. 1' }],
      connection_rationale: score >= 8 ? 'Escalating to production failure modes after a strong explanation.' : 'Reinforcing failure isolation and concrete trade-offs.',
      next_question: `${langPrefix}Following up on ${nextTag}: what happens when upstream traffic spikes 10x or a dependency times out?`,
      next_focus_tag: nextTag,
      next_expected_points: ['Backpressure / timeouts', 'Graceful degradation or queuing', 'Metrics & alerts'],
    };
  },
  transcribeAudio: async () => ({
    text: 'Simulated microphone transcription from Audio Speech Engine.',
    engine: 'Audio Speech Engine',
  }),
  generateJdQuestions: async (id: string, payload: { jd_text: string; difficulty?: 'Easy' | 'Medium' | 'Hard'; language?: StudyLanguage }): Promise<JdQuestionsResponse> => {
    await new Promise(resolve => setTimeout(resolve, 350));
    const docName = load().jobs.find(j => j.id === id)?.name ?? 'Candidate Resume';
    const cite = { ref: 1, title: docName, file_id: id, score: 0.91, source_type: 'pdf', locator_label: 'p. 1' };
    return {
      role_title: 'Senior Backend / Full-Stack Engineer',
      summary: 'Strong overlap on API architecture and TypeScript UI; deeper distributed caching/K8s scenarios recommended.',
      matched_skills: ['Python / FastAPI', 'React + TypeScript', 'PostgreSQL Hybrid Search'],
      skill_gaps: ['Multi-region Kubernetes Autoscaling', 'Kafka Dead-Letter Replay'],
      questions: [
        {
          id: 'jd-q-1',
          question: 'How would you harden a streaming API service for zero blind retries under downstream rate limits?',
          requirement_matched: 'API Resilience & Rate Limiting',
          match_status: 'matched',
          model_answer: 'Immediately place exhausted keys in cooldown, avoid retry storms, and route via explicit failover policy [1].',
          difficulty: payload.difficulty ?? 'Medium',
          citation: cite,
        },
        {
          id: 'jd-q-2',
          question: 'Walk through designing dead-letter recovery for bursty event pipelines at scale.',
          requirement_matched: 'Distributed Queue Recovery',
          match_status: 'gap',
          model_answer: 'Use idempotent consumer keys, bounded exponential backoff, and an inspectable dead-letter store [1].',
          difficulty: 'Hard',
          citation: cite,
        },
      ],
    };
  },
  askInsideQuestion: async (id: string, payload: { user_follow_up: string; question_text: string; language?: StudyLanguage }): Promise<AskInsideResponse> => {
    await new Promise(resolve => setTimeout(resolve, 250));
    const docName = load().jobs.find(j => j.id === id)?.name ?? 'Document';
    return {
      answer: `Focused explanation for "${payload.user_follow_up}": anchored directly to "${payload.question_text.slice(0, 80)}" using facts in ${docName} [1].`,
      suggested_follow_ups: ['Show a quick code or architecture example', 'Give a 1-line summary', 'Ask me a harder follow-up'],
      citations: [{ ref: 1, title: docName, file_id: id, score: 0.9, source_type: 'pdf', locator_label: 'p. 1' }],
    };
  },
  status: async (id: string) => current(load().jobs.find(job => job.id === id)!),
  start: async (file: File, fingerprint: string, options?: { allow_video_upload?: boolean; language?: StudyLanguage }) => {
    if (!file.size) throw new Error('Choose a non-empty file.');
    const state = load();
    const allowVideo = options?.allow_video_upload ?? Boolean(state.allowVideoDefault);
    const ext = file.name.includes('.') ? `.${file.name.split('.').pop()!.toLowerCase()}` : '';
    const videoExts = new Set(['.mp4', '.mov', '.mkv', '.webm', '.avi', '.m4v', '.mpeg', '.mpg', '.mp3', '.wav', '.m4a', '.ogg', '.flac', '.aac']);
    const docExts = new Set(['.pdf', '.docx', '.doc', '.txt', '.md', '.csv', '.xlsx', '.xls', '.json', '.rtf']);
    if (videoExts.has(ext) && !allowVideo) {
      throw new Error("Video & media uploads are disabled by default to save storage and processing time. Enable 'Allow Video Upload' to upload video files.");
    }
    if (!docExts.has(ext) && !videoExts.has(ext)) {
      throw new Error(`Unsupported file format '${ext || 'unknown'}'. Upload PDF, DOCX, DOC, TXT, MD, CSV, XLSX, XLS, JSON, or RTF.`);
    }
    const job: MockJob = {
      id: crypto.randomUUID(), name: file.name, status: 'UPLOADING', size_bytes: file.size,
      bytes_received: 0, next_part: 1, fingerprint,
    };
    state.jobs.unshift(job);
    save(state);
    return job;
  },
  chunk: async (job: UploadJob, part: Blob, signal: AbortSignal, progress: (bytes: number) => void) => {
    await new Promise(resolve => setTimeout(resolve, 200));
    signal.throwIfAborted();
    progress(part.size);
    const state = load();
    const saved = state.jobs.find(item => item.id === job.id)!;
    if (saved.bytes_received !== job.bytes_received) throw new Error('Upload checkpoint changed.');
    saved.bytes_received += part.size;
    saved.next_part += 1;
    save(state);
    return saved;
  },
  complete: async (id: string, mode?: string) => {
    const state = load();
    const job = state.jobs.find(item => item.id === id)!;
    job.completed ??= Date.now();
    if (mode) job.mode = mode;
    save(state);
    return current(job);
  },
  conversations: async () => load().conversations.map(({ id, title }) => ({ id, title })),
  createConversation: async (title: string) => {
    const state = load();
    const conversation = { id: crypto.randomUUID(), title, messages: [] };
    state.conversations.unshift(conversation);
    save(state);
    return conversation;
  },
  renameConversation: async (id: string, title: string) => {
    const state = load();
    const conversation = state.conversations.find(item => item.id === id);
    if (!conversation) throw new Error('Conversation not found.');
    conversation.title = title;
    save(state);
    return { id: conversation.id, title: conversation.title };
  },
  deleteConversation: async (id: string) => {
    const state = load();
    state.conversations = state.conversations.filter(item => item.id !== id);
    save(state);
    return { deleted: id };
  },
  messages: async (id: string) => load().conversations.find(item => item.id === id)?.messages ?? [],
  ask: async (id: string, question: string, delta: (text: string) => void, signal: AbortSignal) => {
    const state = load();
    const conversation = state.conversations.find(item => item.id === id)!;
    const answer = 'Demo response. Switch to live mode to search your indexed documents.';
    signal.throwIfAborted();
    delta(answer);
    conversation.messages.push(
      { id: conversation.messages.length + 1, role: 'user', content: question, citations: [] },
      { id: conversation.messages.length + 2, role: 'assistant', content: answer, citations: [] },
    );
    save(state);
    return { answer, grounded: false, sources: [], retrieved_sources: [] };
  },
};
