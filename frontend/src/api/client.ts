export type UploadStatus = 'UPLOADING' | 'UPLOADED' | 'PROCESSING' | 'READY' | 'FAILED';
export type AiMode = 'auto' | 'cloud' | 'local';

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
};

export type Profile = { id: string; email: string; is_admin: boolean; role?: 'ADMIN' | 'MEMBER' };
export type Conversation = { id: string; title: string };
export type Source = { ref: number; title: string; file_id: string; score: number; start?: number; end?: number; source_type?: string; locator_label?: string };
export type Message = { id: number; role: string; content: string; citations: Source[] };
export type Answer = { answer: string; grounded: boolean; sources: Source[]; retrieved_sources: Source[] };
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
  connection_test?: { ok: boolean; message: string } | null;
};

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
};
export type StudyDeckCreateRequest = {
  title: string;
  file_ids: string[];
  mode?: AiMode;
};

export const mockMode = import.meta.env.VITE_USE_MOCK_API !== 'false';
const base = (import.meta.env.VITE_API_BASE_URL || '/api').replace(/\/$/, '');

export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

export function createApi(token = '') {
  async function fetchResponse(path: string, init?: RequestInit): Promise<Response> {
    const headers = new Headers(init?.headers);
    if (token) headers.set('Authorization', `Bearer ${token}`);
    const response = await fetch(`${base}${path}`, { ...init, headers });
    if (!response.ok) {
      const body = await response.json().catch(() => null);
      throw new ApiError(response.status, typeof body?.detail === 'string' ? body.detail : `Request failed (${response.status}).`);
    }
    return response;
  }
  const request = async <T>(path: string, init?: RequestInit): Promise<T> =>
    (await fetchResponse(path, init)).json();

  const post = <T>(path: string, body: object) => request<T>(path, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  });

  async function ask(id: string, question: string, delta: (text: string) => void, signal: AbortSignal, mode?: AiMode, source?: string): Promise<Answer> {
    const payload: Record<string, string> = { question };
    if (mode && mode !== 'auto') payload.mode = mode;
    if (source) payload.source = source;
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
          if (event.type === 'error') throw new ApiError(event.status, event.detail);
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
    updateAdminAiConfig: (payload: { cloud_api_key?: string; clear_key?: boolean; test_connection?: boolean }) =>
      request<AdminAiConfig>('/admin/ai-config', {
        method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload),
      }),
    testAdminAiConfig: (cloud_api_key?: string) =>
      post<{ ok: boolean; message: string }>('/admin/ai-config/test', cloud_api_key ? { cloud_api_key } : {}),
    documents: () => request<VaultDocument[]>('/documents'),
    deleteDocument: (id: string) => request<{ deleted: string }>(`/documents/${encodeURIComponent(id)}`, { method: 'DELETE' }),
    studyKit: (id: string) => request<StudyKitResponse>(`/documents/${encodeURIComponent(id)}/study-kit`),
    regenerateStudyKit: (id: string, mode?: AiMode) =>
      post<StudyKitResponse>(`/documents/${encodeURIComponent(id)}/study-kit/regenerate`, mode ? { mode } : {}),
    evaluateViva: (id: string, payload: VivaEvaluateRequest) =>
      post<VivaEvaluation>(`/documents/${encodeURIComponent(id)}/viva/evaluate`, payload),
    generateWeakSpotDrill: (id: string, mode?: AiMode) =>
      post<WeakSpotDrillResponse>(`/documents/${encodeURIComponent(id)}/study-kit/weak-spot-drill`, mode ? { mode } : {}),
    exportStudyKit: async (id: string, format: 'md' | 'csv') =>
      (await fetchResponse(`/documents/${encodeURIComponent(id)}/study-kit/export?format=${format}`)).blob(),
    listStudyDecks: () => request<StudyDeck[]>('/study-decks'),
    getStudyDeck: (deckId: string) => request<StudyDeck>(`/study-decks/${encodeURIComponent(deckId)}`),
    createStudyDeck: (payload: StudyDeckCreateRequest) => post<StudyDeck>('/study-decks', payload),
    deleteStudyDeck: (deckId: string) => request<{ deleted: string }>(`/study-decks/${encodeURIComponent(deckId)}`, { method: 'DELETE' }),
    saveStudyProgress: (id: string, progress: Partial<StudyProgress> & { quiz_score?: number; quiz_total?: number }) =>
      request<{ file_id: string; progress: StudyProgress }>(`/documents/${encodeURIComponent(id)}/study-progress`, {
        method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(progress),
      }),
    preview: async (id: string, signal: AbortSignal) =>
      (await fetchResponse(`/documents/${encodeURIComponent(id)}/preview`, { signal })).blob(),
    jobs: () => request<UploadJob[]>('/uploads'),
    status: (id: string) => request<UploadJob>(`/uploads/${id}`),
    start: (file: File, fingerprint: string) => post<UploadJob>('/uploads', {
      filename: file.name, size_bytes: file.size, content_type: file.type || 'application/octet-stream', fingerprint,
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
