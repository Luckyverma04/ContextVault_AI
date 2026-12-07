import { useEffect, useMemo, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { ApiError, createApi, mockMode } from './api/client';
import type { Conversation, Message, Profile, Source, UploadJob, VaultDocument } from './api/client';
import { mockApi } from './api/mock';
import { assertResumeFile, fingerprintFile, partSize } from './api/upload';

import { CitationMessage, CitationPreview } from './components/CitationPreview';
import { WorkspaceShell } from './components/WorkspaceShell';

const tokenKey = 'contextvault.session';
const sections = ['dashboard', 'vault', 'chat', 'history', 'settings'] as const;
type Section = typeof sections[number];
function currentSection(): Section {
  return sections.find(section => `#${section}` === window.location.hash) ?? 'dashboard';
}
const message = (error: unknown) => error instanceof Error ? error.message : 'Something went wrong.';
const size = (bytes: number) => `${(bytes / 1024 / 1024).toFixed(2)} MB`;

export default function App() {
  const [token, setToken] = useState(() => sessionStorage.getItem(tokenKey) ?? '');
  const [profile, setProfile] = useState<Profile | null>(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [sessionAttempt, setSessionAttempt] = useState(0);

  function signOut(notice = '') {
    sessionStorage.removeItem(tokenKey);
    setToken('');
    setProfile(null);
    setError(notice);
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

  async function login(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    setBusy(true);
    setError('');
    try {
      const { access_token } = await createApi().login(String(form.get('email')), String(form.get('password')));
      sessionStorage.setItem(tokenKey, access_token);
      window.location.hash = 'dashboard';
      setToken(access_token);
    } catch (cause) {
      setError(message(cause));
    } finally {
      setBusy(false);
    }
  }

  if (mockMode || profile) return <Dashboard token={token} profile={profile} signOut={signOut} />;
  if (token) return <main className="mx-auto max-w-md px-5 py-24">
    <div className="card space-y-4">
      <p role={error ? 'alert' : 'status'}>{error || 'Checking your session…'}</p>
      {error && <div className="flex gap-2">
        <button className="primary" onClick={() => { setError(''); setSessionAttempt(value => value + 1); }}>Retry</button>
        <button className="nav-button" onClick={() => signOut()}>Sign out</button>
      </div>}
    </div>
  </main>;
  return <main className="mx-auto flex min-h-screen max-w-md flex-col justify-center px-5 py-12">
    <div className="brand-mark mb-5" aria-hidden="true">C</div>
    <h1 className="mb-2 text-4xl font-semibold tracking-tight">ContextVault AI</h1>
    <p className="mb-7 text-slate-300">Sign in to your private workspace.</p>
    <form className="card space-y-4" onSubmit={login}>
      <label className="block">Email<input className="field mt-1 w-full" name="email" type="email" autoComplete="username" required /></label>
      <label className="block">Password<input className="field mt-1 w-full" name="password" type="password" autoComplete="current-password" required /></label>
      {error && <p role="alert" className="text-red-300">{error}</p>}
      <button className="primary w-full" disabled={busy}>{busy ? 'Signing in…' : 'Sign in'}</button>
    </form>
  </main>;
}

function Dashboard({ token, profile, signOut }: { token: string; profile: Profile | null; signOut: (notice?: string) => void }) {
  const api = useMemo(() => mockMode ? mockApi : createApi(token), [token]);
  const [jobs, setJobs] = useState<UploadJob[]>([]);
  const [documents, setDocuments] = useState<VaultDocument[]>([]);
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [conversationId, setConversationId] = useState('');
  const [messages, setMessages] = useState<Message[]>([]);
  const [loadingHistory, setLoadingHistory] = useState(false);
  const [sourcesNote, setSourcesNote] = useState('');
  const [tab, setTab] = useState(currentSection);
  const [query, setQuery] = useState('');
  const [filter, setFilter] = useState('ALL');
  const [citation, setCitation] = useState<Source | null>(null);
  const [selected, setSelected] = useState<VaultDocument | null>(null);
  const [question, setQuestion] = useState('');
  const [error, setError] = useState('');
  const [loadError, setLoadError] = useState('');
  const [transferring, setTransferring] = useState(false);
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

  function report(cause: unknown, setter: (value: string) => void = setError) {
    if (cause instanceof ApiError && cause.status === 401) signOut('Your session expired. Sign in again.');
    else setter(message(cause));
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
        const [nextJobs, nextDocuments] = await Promise.all([api.jobs(), api.documents()]);
        if (!stopped && generation === vaultGeneration.current) {
          setJobs(nextJobs);
          setDocuments(nextDocuments);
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
    const timer = window.setInterval(refresh, 2500);
    return () => {
      active.current = false;
      stopped = true;
      uploadController.current?.abort();
      chatController.current?.abort();
      window.clearInterval(timer);
    };
  }, [api]);

  useEffect(() => {
    const sync = () => setTab(currentSection());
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

  function showJob(job: UploadJob) {
    setJobs(items => [job, ...items.filter(item => item.id !== job.id)]);
  }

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
            job = await api.start(file, fingerprint);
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
            const completed = await api.complete(job.id);
            showJob({ ...job, status: completed.status });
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

  async function ask(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const text = question.trim();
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
      const result = await api.ask(id, text, delta => setDraft(value => value + delta), controller.signal);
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
      if (!result.grounded) setSourcesNote('No grounded answer was found.');
    } catch (cause) {
      if (active.current) {
        if (id && id !== conversationId) setConversationId(id);
        report(cause);
      }
    } finally {
      chatController.current = undefined;
      setDraft('');
      setPendingQuestion('');
      setAsking(false);
    }
  }

  const matches = (name: string) => name.toLowerCase().includes(query.trim().toLowerCase());
  function openConversation(id: string) {
    setConversationId(id);
    setQuestion('');
    setError('');
    setSourcesNote('');
  }
  const visibleJobs = jobs.filter(job => matches(job.name) && (filter === 'ALL' || job.status === filter));
  const visibleDocuments = documents.filter(doc => matches(doc.name));

  return <div className="min-h-screen">
    <WorkspaceShell tab={tab} profile={profile} jobs={jobs}>
      {(error || loadError) && <p role="alert" className="card text-red-300">{error || loadError}</p>}
      {tab === 'dashboard' && <>
        <header className="space-y-2"><p className="text-sm text-teal-200">Workspace overview</p><h1 className="text-4xl font-semibold tracking-tight">Dashboard</h1></header>
        <div className="grid gap-4 sm:grid-cols-3">
          {([['Indexed documents', documents.filter(doc => doc.status === 'indexed').length, 'vault'],
             ['In progress', jobs.filter(job => ['PROCESSING','UPLOADING','UPLOADED'].includes(job.status)).length, 'vault'],
             ['Conversations', conversations.length, 'history']] as const).map(([label,count,to]) =>
            <a className="card block hover:border-teal-300/40" key={label} href={`#${to}`}>
              <span className="block text-sm text-slate-300">{label}</span>
              <strong className="mt-3 block text-3xl">{(to === 'history' ? historyLoading : vaultLoading) ? '�' : count}</strong>
            </a>)}
        </div>
        <section className="card space-y-4"><div className="flex flex-wrap items-center justify-between gap-3"><h2 className="text-xl font-semibold">Recent uploads</h2><a className="primary" href="#vault">Upload files</a></div>
          {vaultLoading ? <Skeleton /> : !jobs.length ? <p className="empty">Your first upload will appear here as it moves through indexing.</p> :
            jobs.slice(0,5).map(job => <a className="surface-row flex items-center justify-between gap-3" href="#vault" key={job.id}><span className="truncate">{job.name}</span><Status value={job.status}/></a>)}
        </section>
      </>}
      {tab === 'history' && <section className="card space-y-3"><h1 className="text-2xl font-semibold">Conversation history</h1>
        <a className="nav-button inline-block" href="#chat" onClick={() => openConversation('')}>New conversation</a>
        {historyLoading ? <Skeleton/> : !conversations.length && <p className="empty">Your conversations will appear here after your first question.</p>}
        {conversations.map(item => <button disabled={asking} key={item.id} className="surface-row block w-full text-left" onClick={() => { openConversation(item.id); window.location.hash = 'chat'; }}>{item.title}</button>)}
      </section>}
      {tab === 'vault' && <>
        <h1 className="text-3xl font-semibold">Your vault</h1>
        <input ref={picker} type="file" hidden onChange={event => {
          void upload(Array.from(event.target.files ?? []), target.current);
        }} />
        <button type="button" disabled={transferring} onClick={() => choose()}
          onDragOver={event => event.preventDefault()}
          onDrop={event => { event.preventDefault(); void upload(Array.from(event.dataTransfer.files)); }}
          className="dropzone group w-full py-10 text-center">
          <span className="brand-mark mx-auto mb-3" aria-hidden="true">↑</span>
          <span className="block text-lg font-semibold">Drop files here or choose files</span>
          <span className="mt-1 block text-sm text-slate-300">Upload documents, audio, and video for indexing.</span>
        </button>
        <input className="field w-full sm:max-w-xs" aria-label="Search files" placeholder="Search files" value={query} onChange={event => setQuery(event.target.value)} />
        <section className="card space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 className="text-xl font-semibold">Uploads</h2>
            <select className="field" aria-label="Upload status" value={filter} onChange={event => setFilter(event.target.value)}>
              {['ALL', 'UPLOADING', 'UPLOADED', 'PROCESSING', 'READY', 'FAILED'].map(status =>
                <option key={status} value={status}>{status === 'ALL' ? 'All statuses' : status}</option>)}
            </select>
          </div>
          {transferring && <div className="flex items-center justify-between gap-2" role="status">
            <span className="min-w-0 break-all text-sm text-slate-300">{checkingFile ? `Verifying ${checkingFile}…` : 'Transferring files…'}</span>
            <button className="nav-button" onClick={() => uploadController.current?.abort()}>Pause</button>
          </div>}
          {vaultLoading ? <Skeleton /> : visibleJobs.length === 0 && <p className="empty">No matching uploads.</p>}
          {visibleJobs.map(job => <article className="surface-row" key={job.id}>
            <div className="flex flex-wrap justify-between gap-2">
              <span className="break-all">{job.name}</span>
              <Status value={job.status} />
            </div>
            {job.status === 'UPLOADING' && <>
              <progress aria-label={`Upload progress for ${job.name}`} className="transfer-progress" value={transfer?.id === job.id ? transfer.bytes : job.bytes_received} max={job.size_bytes || 1} />
              <p className="text-sm text-slate-300">{size(job.bytes_received)} / {size(job.size_bytes)} saved</p>
            </>}
            {job.status === 'PROCESSING' && <p className="text-sm text-slate-300">Processing in background · safe to leave</p>}
            {job.error_message && <p className="text-sm text-red-300">{job.error_message}</p>}
            {(job.status === 'UPLOADING' || job.status === 'FAILED') &&
              <button className="nav-button mt-2" disabled={transferring} onClick={() => choose(job)}>
                {job.status === 'UPLOADING' ? 'Resume' : 'Retry upload'}
              </button>}
          </article>)}
        </section>
        <section className="card space-y-3">
          <h2 className="text-xl font-semibold">Documents</h2>
          {vaultLoading ? <Skeleton /> : visibleDocuments.length === 0 && <p className="empty">No matching documents.</p>}
          {visibleDocuments.map(doc => <button key={doc.id} className="surface-row flex w-full flex-wrap items-center justify-between gap-2 break-all text-left hover:bg-white/10" onClick={() => setSelected(doc)}>
            {doc.name} <Status value={doc.status} />
          </button>)}
        </section>
      </>}
      {tab === 'chat' && <div className="grid items-start gap-5 md:grid-cols-[15rem_minmax(0,1fr)]">
        <aside className="card space-y-3" aria-label="Conversation history">
          <div className="flex items-center justify-between gap-2">
            <h2 className="font-semibold">History</h2>
            <button className="nav-button" type="button" disabled={asking} onClick={() => openConversation('')}>New chat</button>
          </div>
          {historyLoading ? <Skeleton /> : conversations.length === 0 && <p className="empty">No conversations yet.</p>}
          <div className="max-h-48 space-y-1 overflow-auto md:max-h-[65vh]">
            {conversations.map(item => <button key={item.id} type="button" className="nav-button block w-full truncate text-left" title={item.title}
              disabled={asking} aria-pressed={conversationId === item.id} onClick={() => openConversation(item.id)}>{item.title}</button>)}
          </div>
        </aside>
        <section className="card space-y-4">
        <h1 className="text-2xl font-semibold">{conversations.find(item => item.id === conversationId)?.title ?? 'New conversation'}</h1>
        {loadingHistory && <Skeleton />}
        {!loadingHistory && !asking && messages.length === 0 &&
          <p className="empty">{!vaultLoading && !loadError && documents.every(doc => doc.status !== 'indexed')
            ? 'Upload a file and let it finish indexing to ask grounded questions.'
            : 'Ask a question about your indexed files.'}</p>}
        <div aria-live="polite" className="space-y-3">
          {messages.map(item => <article key={item.id} className="surface-row">
            <p className="text-sm font-semibold capitalize text-violet-200">{item.role}</p>
            <CitationMessage content={item.content} sources={item.citations} open={setCitation} />
          </article>)}
          {asking && <p className="surface-row whitespace-pre-wrap break-words">{pendingQuestion}</p>}
          {asking && <div className="surface-row whitespace-pre-wrap break-words" aria-live="off">{draft || 'Searching your vault…'}</div>}
          {sourcesNote && <p className="text-sm text-slate-300">{sourcesNote}</p>}
        </div>
        <form className="flex flex-wrap gap-2" onSubmit={ask}>
          <input className="field min-w-0 flex-1" aria-label="Question" placeholder="Ask about your indexed context" value={question} onChange={event => setQuestion(event.target.value)} disabled={asking || loadingHistory} required />
          <button className="primary" disabled={asking || loadingHistory || !question.trim()}>{asking ? 'Asking…' : 'Ask'}</button>
        </form>
      </section></div>}
      {tab === 'settings' && <section className="card space-y-3">
        <h1 className="text-2xl font-semibold">Settings</h1>
        <p>{profile ? `${profile.email} · ${profile.is_admin ? 'Administrator' : 'User'}` : 'Mock mode · demo data stored in this browser'}</p>
        <p className="text-sm text-slate-300">{mockMode ? 'Set VITE_USE_MOCK_API=false and restart Vite to use the backend.' : 'Connected to the ContextVault API.'}</p>
        {profile && <button className="nav-button" onClick={() => signOut()}>Sign out</button>}
      </section>}
    </WorkspaceShell>
    {citation && <CitationPreview source={citation} token={mockMode ? '' : token} close={() => setCitation(null)} />}
    {selected && <DocumentDetails document={selected} close={() => setSelected(null)} />}
  </div>;
}

function Status({ value }: { value: string }) {
  const label = ({ UPLOADING: 'Uploading', UPLOADED: 'Uploaded · safe to leave', PROCESSING: 'Indexing', READY: 'Ready', FAILED: 'Failed' })[value.toUpperCase()] ?? (value === 'indexed' ? 'Ready' : value);
  return <span className="status-badge" data-status={value.toUpperCase()}>{label}</span>;
}

function Skeleton() {
  return <div role="status" aria-label="Loading" className="skeleton" />;
}

function DocumentDetails({ document, close }: { document: VaultDocument; close: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => { if (!dialog.current?.open) dialog.current?.showModal(); }, []);
  return <dialog ref={dialog} onClose={close} aria-labelledby="document-title" className="card modal">
    <div className="flex items-start justify-between gap-4">
      <h2 id="document-title" className="min-w-0 break-words text-xl font-semibold">{document.name}</h2>
      <button autoFocus className="nav-button" onClick={() => dialog.current?.close()}>Close</button>
    </div>
    <p className="mt-4 flex flex-wrap items-center gap-2"><Status value={document.status} /> {size(document.size_bytes)} · {document.chunks} chunks</p>
    {document.error_message && <p className="mt-3 text-red-300">{document.error_message}</p>}
  </dialog>;
}
