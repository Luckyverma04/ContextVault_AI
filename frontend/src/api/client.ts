export type UploadStatus = 'UPLOADING' | 'UPLOADED' | 'PROCESSING' | 'READY' | 'FAILED';
export type AiMode = 'auto' | 'cloud' | 'local';
export type StudyLanguage = 'auto' | 'english' | 'hinglish' | 'hindi';

export type ProviderSlotKeyInfo = {
  id: string;
  label: string;
  masked_key: string;
  key_last4: string | null;
  enabled: boolean;
};

export type ProviderSlotConfig = {
  id: string;
  label: string;
  role_badge?: string;
  description: string;
  enabled: boolean;
  model: string;
  base_url: string;
  keyless_local_ready?: boolean;
  keys: ProviderSlotKeyInfo[];
};

export type UploadJob = {
  id: string; name: string; status: UploadStatus; size_bytes: number;
  bytes_received: number; next_part: number; error_message?: string | null;
  fingerprint?: string | null;
  stage?: string; progress_pct?: number; detail?: string;
};

export type VivaScoreEntry = {
  score: number;
  verdict: 'Strong' | 'Partial' | 'Needs Work' | string;
};

export type StudyProgress = {
  last_quiz_score?: number;
  last_quiz_total?: number;
  best_quiz_pct?: number;
  attempts?: number;
  mastered_card_ids?: string[];
  review_card_ids?: string[];
  needs_review_cards?: string[];
  missed_mcqs?: string[];
  viva_scores?: Record<string, VivaScoreEntry>;
};

export type VaultDocument = {
  id: string; name: string; status: string; size_bytes: number; chunks: number; error_message?: string | null;
  study_kit_status?: 'ready' | 'generating' | 'failed' | 'pending' | 'missing';
  study_stats?: { mcqs: number; flashcards: number; viva: number };
  study_progress?: StudyProgress;
  my_role?: 'owner' | 'editor' | 'viewer' | 'admin';
  access_group?: 'mine' | 'shared';
  link_access?: 'viewer' | 'editor' | null;
};

export type Profile = { id: string; email: string; is_admin: boolean; role?: 'ADMIN' | 'MEMBER' };
export type Conversation = { id: string; title: string };
export type Source = { ref: number; title: string; file_id: string; score: number; start?: number; end?: number; source_type?: string; locator_label?: string };
export type Message = { id: number; role: string; content: string; citations: Source[] };
export type Answer = { answer: string; grounded: boolean; sources: Source[]; retrieved_sources: Source[]; engine_used?: string; failover_recovered?: boolean };
export type AiConfig = {
  mode: 'cloud' | 'local' | 'hybrid';
  active_engine: 'cloud' | 'local';
  cloud_configured: boolean;
  cloud_engine_label: string;
  local_engine_label: string;
  retrieval_label: string;
  embed_mode: 'cloud' | 'local';
  top_k: number;
  min_score: number;
  auto_failover?: boolean;
  allow_video_default?: boolean;
  vault_persisted?: boolean;
  vault_status_label?: string;
};
export type RouterTierStatus = {
  tier: string;
  calls_today: number;
  resting?: { kind?: string; detail?: string; until_iso?: string; seconds_left?: number } | null;
};
export type RouterStatus = {
  cascade: RouterTierStatus[];
  active_tiers: number;
  resting_tiers: number;
  next_daily_reset_ist: string;
};
export type AdminAiConfig = {
  cloud_configured: boolean;
  masked_key: string;
  key_last4: string | null;
  active_engine: 'cloud' | 'local';
  cloud_engine_label: string;
  local_engine_label: string;
  retrieval_label: string;
  top_k: number;
  min_score: number;
  daily_limit?: number;
  auto_failover?: boolean;
  allow_video_default?: boolean;
  vault_persisted?: boolean;
  vault_status_label?: string;
  provider_slots?: ProviderSlotConfig[];
  router_status?: RouterStatus;
  connection_test?: { ok: boolean; message: string } | null;
};

export type DocumentTechProfile = {
  file_id: string;
  document_name: string;
  languages: string[];
  frameworks: string[];
  suggested_tags: string[];
  highlights: string[];
};

export type AudioInterviewStartResponse = {
  question: string;
  focus_tag: string;
  expected_points: string[];
  interviewer_note: string;
  connection_rationale?: string;
  tech_tags: string[];
  citation?: Source | null;
  engine_used?: string;
  failover_recovered?: boolean;
};

export type AudioInterviewPrefetchResponse = {
  question: string;
  focus_tag: string;
  expected_points: string[];
  interviewer_note: string;
  connection_rationale: string;
  citation?: Source | null;
  engine_used?: string;
  failover_recovered?: boolean;
};

export type AudioInterviewTurnResponse = {
  score: number;
  verdict: 'Strong' | 'Partial' | 'Needs Work' | string;
  strengths: string[];
  missed_points: string[];
  improved_answer: string;
  citations: Source[];
  connection_rationale?: string;
  next_question: string;
  next_focus_tag: string;
  next_expected_points: string[];
  next_citation?: Source | null;
  engine_used?: string;
  failover_recovered?: boolean;
};

export type JdQuestionItem = {
  id: string;
  question: string;
  requirement_matched: string;
  match_status: 'matched' | 'gap' | 'stretch';
  model_answer: string;
  difficulty: 'Easy' | 'Medium' | 'Hard';
  citation?: Source | null;
};

export type JdQuestionsResponse = {
  role_title: string;
  summary: string;
  matched_skills: string[];
  skill_gaps: string[];
  questions: JdQuestionItem[];
  engine_used?: string;
  failover_recovered?: boolean;
};

export type AskInsideResponse = {
  answer: string;
  suggested_follow_ups: string[];
  citations: Source[];
  engine_used?: string;
  failover_recovered?: boolean;
};
export type UsageQuotaSummary = {
  limit: number;
  unlimited?: boolean;
  used?: number;
  left?: number;
  next_free_at?: string | null;
  next_free?: string | null;
};
export type ServerNotificationItem = {
  id: string;
  kind: string;
  at: string;
  tone: 'info' | 'success' | 'danger' | 'warn';
  title: string;
  detail: string;
  badge?: string;
};
export type NotificationsFeed = {
  items: ServerNotificationItem[];
  usage: UsageQuotaSummary;
};
export type AnalyticsSummary = {
  window_days: number;
  usage: UsageQuotaSummary;
  overview: {
    total_calls: number;
    ok_calls: number;
    error_calls: number;
    success_rate_pct: number;
    fallback_calls: number;
    total_tokens: number;
    p50_latency_ms: number;
    p90_latency_ms: number;
    uploads_ready: number;
    uploads_failed: number;
    upload_p50_sec: number;
    upload_p90_sec: number;
    avg_quiz_pct: number | null;
  };
  by_step: Array<{ step: string; calls: number; p50_ms: number; p90_ms: number; tokens: number }>;
  engine_breakdown: Array<{ engine: string; calls: number }>;
  upload_timings?: { kept: number; max: number; uploads: Array<{ upload: string; by: string | null; pieces: number; total_mb: number; receive_sec: number; mbps: number | null; errors: number; done: boolean }> } | null;
};
export type DocumentShareEntry = { email: string; role: 'viewer' | 'editor'; created_at?: string | null };
export type DocumentSharesResponse = { file_id: string; link_access?: 'viewer' | 'editor' | null; shares: DocumentShareEntry[] };

export type StudyDefinition = { term: string; definition: string; citation?: Source | null };
export type StudySummary = {
  overview: string;
  key_takeaways: string[];
  definitions: StudyDefinition[];
  highlights: string[];
};
export type StudyMcq = {
  id: string;
  question: string;
  options: string[];
  correct_index: number;
  explanation: string;
  difficulty: 'Easy' | 'Medium' | 'Hard';
  citation?: Source | null;
};
export type StudyFlashcard = {
  id: string;
  front: string;
  back: string;
  tag: string;
  citation?: Source | null;
};
export type StudyViva = {
  id: string;
  question: string;
  model_answer: string;
  difficulty: 'Easy' | 'Medium' | 'Hard';
  category: 'Concept' | 'Scenario' | 'Follow-up';
  citation?: Source | null;
};
export type StudyKit = {
  summary: StudySummary;
  mcqs: StudyMcq[];
  flashcards: StudyFlashcard[];
  viva_questions: StudyViva[];
  suggested_questions: string[];
  provider: string;
  model: string;
  generated_at: string;
};
export type StudyKitResponse = {
  file_id: string;
  document_name: string;
  status: 'ready' | 'generating' | 'failed' | 'missing';
  error?: string | null;
  study_kit: StudyKit | null;
  progress: StudyProgress;
};
export type VivaEvaluateRequest = {
  question: string;
  model_answer: string;
  user_answer: string;
  citations?: Source[];
  mode?: AiMode;
  question_id?: string;
};
export type VivaEvaluation = {
  score: number;
  verdict: 'Strong' | 'Partial' | 'Needs Work';
  strengths: string[];
  missed_points: string[];
  improved_answer: string;
  citations: Source[];
  progress?: StudyProgress;
};
export type WeakSpotDrillRequest = {
  mode?: AiMode;
};
export type WeakSpotDrillResponse = {
  has_weak_spots: boolean;
  message?: string;
  weak_topics: string[];
  mcqs: StudyMcq[];
  flashcards: StudyFlashcard[];
  citations: Source[];
};
export type DeckSourceDocument = {
  id: string;
  name: string;
  source_type?: string;
};
export type StudyDeck = {
  id: string;
  title: string;
  status: 'ready' | 'generating' | 'failed' | 'missing';
  source_file_ids: string[];
  source_documents: DeckSourceDocument[];
  chunks: number;
  study_stats: { mcqs: number; flashcards: number; viva: number };
  progress: StudyProgress;
  provider?: string | null;
  model?: string | null;
  created_at?: string | null;
  study_kit?: StudyKit | null;
  my_role?: 'owner' | 'editor' | 'viewer' | 'admin';
  access_group?: 'mine' | 'shared';
  link_access?: 'viewer' | 'editor' | null;
};
export type StudyDeckCreateRequest = {
  title: string;
  file_ids: string[];
  mode?: AiMode;
};

export const mockMode = import.meta.env?.VITE_USE_MOCK_API !== 'false';
const base = (import.meta.env?.VITE_API_BASE_URL || '/api').replace(/\/$/, '');

export class ApiError extends Error {
  status: number;
  code?: string;
  cooldown_seconds?: number;
  failed_slot_id?: string;
  failed_slot_label?: string;
  available_backup_slot?: string | null;
  backup_label?: string | null;

  constructor(
    status: number,
    message: string,
    extra?: {
      code?: string;
      cooldown_seconds?: number;
      failed_slot_id?: string;
      failed_slot_label?: string;
      available_backup_slot?: string | null;
      backup_label?: string | null;
    },
  ) {
    super(message);
    this.status = status;
    if (extra) Object.assign(this, extra);
  }
}

export function createApi(token = '') {
  async function fetchResponse(path: string, init?: RequestInit): Promise<Response> {
    const headers = new Headers(init?.headers);
    if (token) headers.set('Authorization', `Bearer ${token}`);
    const response = await fetch(`${base}${path}`, { ...init, headers });
    if (!response.ok) {
      const body = await response.json().catch(() => null);
      throw new ApiError(
        response.status,
        typeof body?.detail === 'string' ? body.detail : `Request failed (${response.status}).`,
        body && typeof body === 'object' ? {
          code: typeof body.code === 'string' ? body.code : undefined,
          cooldown_seconds: typeof body.cooldown_seconds === 'number' ? body.cooldown_seconds : undefined,
          failed_slot_id: typeof body.failed_slot_id === 'string' ? body.failed_slot_id : undefined,
          failed_slot_label: typeof body.failed_slot_label === 'string' ? body.failed_slot_label : undefined,
          available_backup_slot: body.available_backup_slot ?? undefined,
          backup_label: body.backup_label ?? undefined,
        } : undefined,
      );
    }
    return response;
  }
  const request = async <T>(path: string, init?: RequestInit): Promise<T> =>
    (await fetchResponse(path, init)).json();

  const post = <T>(path: string, body: object) => request<T>(path, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  });

  async function ask(
    id: string,
    question: string,
    delta: (text: string) => void,
    signal: AbortSignal,
    mode?: AiMode,
    source?: string,
    options?: { language?: StudyLanguage; approved_fallback?: boolean; target_slot_id?: string },
  ): Promise<Answer> {
    const payload: Record<string, unknown> = { question };
    if (mode && mode !== 'auto') payload.mode = mode;
    if (source) payload.source = source;
    if (options?.language && options.language !== 'auto') payload.language = options.language;
    if (options?.approved_fallback) payload.approved_fallback = true;
    if (options?.target_slot_id) payload.target_slot_id = options.target_slot_id;
    const response = await fetchResponse(`/conversations/${id}/ask/stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal,
    });
    if (!response.body) throw new Error('The answer stream is unavailable.');
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let pending = '';
    try {
      for (;;) {
        const { value, done } = await reader.read();
        if (done) throw new Error('The answer stream ended early. Reopen the conversation to check its history.');
        pending += value;
        let newline = pending.indexOf('\n');
        while (newline !== -1) {
          const line = pending.slice(0, newline);
          pending = pending.slice(newline + 1);
          newline = pending.indexOf('\n');
          if (!line) continue;
          const event = JSON.parse(line);
          if (event.type === 'error') {
            throw new ApiError(event.status, event.detail, {
              code: event.code,
              cooldown_seconds: event.cooldown_seconds,
              failed_slot_id: event.failed_slot_id,
              failed_slot_label: event.failed_slot_label,
              available_backup_slot: event.available_backup_slot,
              backup_label: event.backup_label,
            });
          }
          if (event.type === 'answer') return event.result;
          if (event.type === 'delta') delta(event.text);
        }
      }
    } finally {
      await reader.cancel().catch(() => undefined);
      reader.releaseLock();
    }
  }

  function chunk(job: UploadJob, part: Blob, signal: AbortSignal, progress: (bytes: number) => void) {
    const body = new FormData();
    body.append('chunk', part, job.name);
    return new Promise<UploadJob>((resolve, reject) => {
      signal.throwIfAborted();
      const xhr = new XMLHttpRequest();
      xhr.open('PUT', `${base}/uploads/${job.id}/chunks?part_number=${job.next_part}&offset=${job.bytes_received}`);
      if (token) xhr.setRequestHeader('Authorization', `Bearer ${token}`);
      xhr.responseType = 'json';
      xhr.timeout = 120_000;
      const abort = () => xhr.abort();
      signal.addEventListener('abort', abort, { once: true });
      xhr.onloadend = () => signal.removeEventListener('abort', abort);
      xhr.upload.onprogress = event => {
        if (event.lengthComputable) progress(Math.min(part.size, Math.floor(part.size * event.loaded / event.total)));
      };
      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300 && xhr.response) resolve(xhr.response);
        else reject(new ApiError(xhr.status, xhr.response?.detail || `Upload failed (${xhr.status}).`));
      };
      xhr.onerror = xhr.ontimeout = () => reject(new Error('Transfer interrupted. Resume to continue from the saved checkpoint.'));
      xhr.onabort = () => reject(signal.reason ?? new DOMException('Upload paused.', 'AbortError'));
      xhr.send(body);
    });
  }

  return {
    login: (email: string, password: string) => post<{ access_token: string }>('/auth/login', { email, password }),
    register: (email: string, password: string) => post<{ access_token: string }>('/auth/register', { email, password }),
    me: () => request<Profile>('/me'),
    aiConfig: () => request<AiConfig>('/system/ai-config'),
    adminAiConfig: () => request<AdminAiConfig>('/admin/ai-config'),
    updateAdminAiConfig: (payload: {
      cloud_api_key?: string;
      clear_key?: boolean;
      test_connection?: boolean;
      daily_limit?: number;
      auto_failover?: boolean;
      allow_video_default?: boolean;
      provider_updates?: Record<string, Record<string, unknown>>;
    }) =>
      request<AdminAiConfig>('/admin/ai-config', {
        method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload),
      }),
    testAdminAiConfig: (input?: string | { cloud_api_key?: string; provider_id?: string; model?: string; base_url?: string }) =>
      post<{ ok: boolean; message: string }>(
        '/admin/ai-config/test',
        typeof input === 'string' ? { cloud_api_key: input } : (input ?? {}),
      ),
    wakeModels: () => post<{ woken: number; router_status: RouterStatus }>('/admin/models/wake', {}),
    notifications: () => request<NotificationsFeed>('/notifications'),
    analyticsSummary: (days = 14) => request<AnalyticsSummary>(`/analytics/summary?days=${days}`),
    analyticsCsv: async (days = 30) => (await fetchResponse(`/analytics/telemetry.csv?days=${days}`)).blob(),
    listShares: (id: string) => request<DocumentSharesResponse>(`/documents/${encodeURIComponent(id)}/shares`),
    upsertShare: (id: string, email: string, role: 'viewer' | 'editor') =>
      post<{ file_id: string; email: string; role: 'viewer' | 'editor' }>(`/documents/${encodeURIComponent(id)}/shares`, { email, role }),
    removeShare: (id: string, email: string) =>
      request<{ removed: string }>(`/documents/${encodeURIComponent(id)}/shares/${encodeURIComponent(email)}`, { method: 'DELETE' }),
    setLinkAccess: (id: string, role: 'viewer' | 'editor' | null) =>
      request<{ file_id: string; link_access: 'viewer' | 'editor' | null }>(`/documents/${encodeURIComponent(id)}/link-access`, {
        method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ role }),
      }),
    documents: () => request<VaultDocument[]>('/documents'),
    deleteDocument: (id: string) => request<{ deleted: string }>(`/documents/${encodeURIComponent(id)}`, { method: 'DELETE' }),
    studyKit: (id: string) => request<StudyKitResponse>(`/documents/${encodeURIComponent(id)}/study-kit`),
    regenerateStudyKit: (id: string, mode?: AiMode, forceRestart?: boolean, options?: { language?: StudyLanguage; approved_fallback?: boolean; target_slot_id?: string }) =>
      post<StudyKitResponse>(`/documents/${encodeURIComponent(id)}/study-kit/regenerate`, {
        ...(mode ? { mode } : {}),
        ...(forceRestart ? { force_restart: true } : {}),
        ...(options?.language && options.language !== 'auto' ? { language: options.language } : {}),
        ...(options?.approved_fallback ? { approved_fallback: true } : {}),
        ...(options?.target_slot_id ? { target_slot_id: options.target_slot_id } : {}),
      }),
    evaluateViva: (id: string, payload: VivaEvaluateRequest & { language?: StudyLanguage; approved_fallback?: boolean; target_slot_id?: string }) =>
      post<VivaEvaluation>(`/documents/${encodeURIComponent(id)}/viva/evaluate`, payload),
    generateWeakSpotDrill: (id: string, mode?: AiMode, options?: { language?: StudyLanguage; approved_fallback?: boolean; target_slot_id?: string }) =>
      post<WeakSpotDrillResponse>(`/documents/${encodeURIComponent(id)}/study-kit/weak-spot-drill`, {
        ...(mode ? { mode } : {}),
        ...(options?.language && options.language !== 'auto' ? { language: options.language } : {}),
        ...(options?.approved_fallback ? { approved_fallback: true } : {}),
        ...(options?.target_slot_id ? { target_slot_id: options.target_slot_id } : {}),
      }),
    exportStudyKit: async (id: string, format: 'md' | 'csv') =>
      (await fetchResponse(`/documents/${encodeURIComponent(id)}/study-kit/export?format=${format}`)).blob(),
    techProfile: (id: string) => request<DocumentTechProfile>(`/documents/${encodeURIComponent(id)}/tech-profile`),
    startAudioInterview: (id: string, payload: { tech_tags?: string[]; role_focus?: string; jd_text?: string; difficulty?: 'Easy' | 'Medium' | 'Hard'; language?: StudyLanguage; mode?: AiMode; approved_fallback?: boolean; target_slot_id?: string }) =>
      post<AudioInterviewStartResponse>(`/documents/${encodeURIComponent(id)}/interview/audio/start`, payload),
    prefetchAudioInterview: (id: string, payload: { current_question: string; last_user_answer?: string; last_verdict?: string; tech_tags?: string[]; jd_text?: string; history?: Array<{ question: string; answer: string }>; difficulty?: 'Easy' | 'Medium' | 'Hard'; language?: StudyLanguage; mode?: AiMode; approved_fallback?: boolean; target_slot_id?: string }) =>
      post<AudioInterviewPrefetchResponse>(`/documents/${encodeURIComponent(id)}/interview/audio/prefetch`, payload),
    audioInterviewTurn: (id: string, payload: { question: string; expected_points?: string[]; user_answer: string; tech_tags?: string[]; jd_text?: string; history?: Array<{ question: string; answer: string }>; difficulty?: 'Easy' | 'Medium' | 'Hard'; language?: StudyLanguage; eval_only?: boolean; mode?: AiMode; approved_fallback?: boolean; target_slot_id?: string }) =>
      post<AudioInterviewTurnResponse>(`/documents/${encodeURIComponent(id)}/interview/audio/turn`, payload),
    transcribeAudio: async (blob: Blob, filename = 'answer.webm', language?: StudyLanguage) => {
      const form = new FormData();
      form.append('audio', blob, filename);
      if (language && language !== 'auto') form.append('language', language);
      return request<{ text: string; engine: string }>('/audio/transcribe', { method: 'POST', body: form });
    },
    generateJdQuestions: (id: string, payload: { jd_text: string; difficulty?: 'Easy' | 'Medium' | 'Hard'; language?: StudyLanguage; mode?: AiMode; approved_fallback?: boolean; target_slot_id?: string }) =>
      post<JdQuestionsResponse>(`/documents/${encodeURIComponent(id)}/jd/questions`, payload),
    askInsideQuestion: (id: string, payload: { context_type: string; question_text: string; user_follow_up: string; model_answer?: string; user_answer?: string; language?: StudyLanguage; mode?: AiMode; approved_fallback?: boolean; target_slot_id?: string }) =>
      post<AskInsideResponse>(`/documents/${encodeURIComponent(id)}/questions/ask-inside`, payload),
    listStudyDecks: () => request<StudyDeck[]>('/study-decks'),
    getStudyDeck: (deckId: string) => request<StudyDeck>(`/study-decks/${encodeURIComponent(deckId)}`),
    createStudyDeck: (payload: StudyDeckCreateRequest & { language?: StudyLanguage; approved_fallback?: boolean; target_slot_id?: string }) =>
      post<StudyDeck>('/study-decks', payload),
    deleteStudyDeck: (deckId: string) => request<{ deleted: string }>(`/study-decks/${encodeURIComponent(deckId)}`, { method: 'DELETE' }),
    saveStudyProgress: (id: string, progress: Partial<StudyProgress> & { quiz_score?: number; quiz_total?: number }) =>
      request<{ file_id: string; progress: StudyProgress }>(`/documents/${encodeURIComponent(id)}/study-progress`, {
        method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(progress),
      }),
    preview: async (id: string, signal: AbortSignal) =>
      (await fetchResponse(`/documents/${encodeURIComponent(id)}/preview`, { signal })).blob(),
    jobs: () => request<UploadJob[]>('/uploads'),
    status: (id: string) => request<UploadJob>(`/uploads/${id}`),
    start: (file: File, fingerprint: string, options?: { allow_video_upload?: boolean; language?: StudyLanguage }) => post<UploadJob>('/uploads', {
      filename: file.name,
      size_bytes: file.size,
      content_type: file.type || 'application/octet-stream',
      fingerprint,
      ...(options?.allow_video_upload !== undefined ? { allow_video_upload: options.allow_video_upload } : {}),
      ...(options?.language && options.language !== 'auto' ? { language: options.language } : {}),
    }),
    chunk,
    complete: (id: string, mode?: AiMode) =>
      request<Pick<UploadJob, 'id' | 'status'>>(`/uploads/${id}/complete${mode ? `?mode=${encodeURIComponent(mode)}` : ''}`, { method: 'POST' }),
    conversations: () => request<Conversation[]>('/conversations'),
    createConversation: (title: string) => post<Conversation>('/conversations', { title }),
    renameConversation: (id: string, title: string) => request<Conversation>(`/conversations/${id}`, {
      method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ title }),
    }),
    deleteConversation: (id: string) => request<{ deleted: string }>(`/conversations/${id}`, { method: 'DELETE' }),
    messages: (id: string) => request<Message[]>(`/conversations/${id}/messages`),
    ask,
  };
}
