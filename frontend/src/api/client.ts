export type UploadStatus = 'UPLOADING' | 'UPLOADED' | 'PROCESSING' | 'READY' | 'FAILED';
export type UploadJob = {
  id: string; name: string; status: UploadStatus; size_bytes: number;
  bytes_received: number; next_part: number; error_message?: string | null;
  fingerprint?: string | null;
};
export type VaultDocument = {
  id: string; name: string; status: string; size_bytes: number; chunks: number; error_message?: string | null;
};
export type Profile = { id: string; email: string; is_admin: boolean };
export type Conversation = { id: string; title: string };
export type Source = { ref: number; title: string; file_id: string; score: number; start?: number; end?: number; source_type?: string; locator_label?: string };
export type Message = { id: number; role: string; content: string; citations: Source[] };
export type Answer = { answer: string; grounded: boolean; sources: Source[]; retrieved_sources: Source[] };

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

  async function ask(id: string, question: string, delta: (text: string) => void, signal: AbortSignal): Promise<Answer> {
    const response = await fetchResponse(`/conversations/${id}/ask/stream`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ question }), signal,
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
    me: () => request<Profile>('/me'),
    documents: () => request<VaultDocument[]>('/documents'),
    preview: async (id: string, signal: AbortSignal) =>
      (await fetchResponse(`/documents/${encodeURIComponent(id)}/preview`, { signal })).blob(),
    jobs: () => request<UploadJob[]>('/uploads'),
    status: (id: string) => request<UploadJob>(`/uploads/${id}`),
    start: (file: File, fingerprint: string) => post<UploadJob>('/uploads', {
      filename: file.name, size_bytes: file.size, content_type: file.type || 'application/octet-stream', fingerprint,
    }),
    chunk,
    complete: (id: string) => request<Pick<UploadJob, 'id' | 'status'>>(`/uploads/${id}/complete`, { method: 'POST' }),
    conversations: () => request<Conversation[]>('/conversations'),
    createConversation: (title: string) => post<Conversation>('/conversations', { title }),
    messages: (id: string) => request<Message[]>(`/conversations/${id}/messages`),
    ask,
  };
}
