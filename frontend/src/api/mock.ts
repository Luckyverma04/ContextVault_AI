import type { Conversation, Message, UploadJob } from './client';

type MockJob = UploadJob & { completed?: number };
type MockConversation = Conversation & { messages: Message[] };
type State = { jobs: MockJob[]; conversations: MockConversation[] };
const key = 'contextvault.mock.dashboard';

function load(): State {
  try {
    return JSON.parse(localStorage.getItem(key) || 'null') ?? { jobs: [], conversations: [] };
  } catch {
    return { jobs: [], conversations: [] };
  }
}

function save(state: State) {
  localStorage.setItem(key, JSON.stringify(state));
}

function current(job: MockJob): UploadJob {
  if (!job.completed) return job;
  const age = Date.now() - job.completed;
  return { ...job, status: age < 1000 ? 'UPLOADED' : age < 5000 ? 'PROCESSING' : 'READY' };
}

export const mockApi = {
  jobs: async () => load().jobs.map(current),
  documents: async () => load().jobs.map(current).filter(job => job.status === 'READY')
    .map(job => ({ id: job.id, name: job.name, status: 'indexed', size_bytes: job.size_bytes, chunks: 0 })),
  status: async (id: string) => current(load().jobs.find(job => job.id === id)!),
  start: async (file: File, fingerprint: string) => {
    if (!file.size) throw new Error('Choose a non-empty file.');
    const state = load();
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
  complete: async (id: string) => {
    const state = load();
    const job = state.jobs.find(item => item.id === id)!;
    job.completed ??= Date.now();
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
