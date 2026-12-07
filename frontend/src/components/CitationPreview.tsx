import { lazy, Suspense, Fragment, useEffect, useRef, useState } from 'react';
import type { SyntheticEvent } from 'react';
import { createApi } from '../api/client';
import type { Source } from '../api/client';

const PdfPage = lazy(() => import('./PdfPage'));

function timestamp(seconds: number) {
  const total = Math.max(0, Math.floor(seconds));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor(total / 60) % 60;
  const rest = String(total % 60).padStart(2, '0');
  return hours ? `${hours}:${String(minutes).padStart(2, '0')}:${rest}` : `${minutes}:${rest}`;
}

function timed(source: Source) {
  return ['audio', 'video', 'mp3', 'wav', 'mp4', 'webm', 'mov', 'mkv'].includes((source.source_type || '').toLowerCase());
}

function location(source: Source) {
  return timed(source) && typeof source.start === 'number' && Number.isFinite(source.start)
    ? timestamp(source.start) : source.locator_label;
}

export function CitationMessage({ content, sources, open }: {
  content: string; sources?: Source[]; open: (source: Source) => void;
}) {
  const safeSources = Array.isArray(sources) ? sources : [];
  const byRef = new Map(safeSources.map(source => [source.ref, source]));
  return <>
    <p className="mt-1 whitespace-pre-wrap break-words leading-relaxed text-slate-100">
      {(content || '').split(/(\[\d+\])/g).map((part, index) => {
        const source = /^\[\d+\]$/.test(part) ? byRef.get(Number(part.slice(1, -1))) : undefined;
        return <Fragment key={index}>{source
          ? <button type="button" className="mx-0.5 inline-flex items-center rounded-md border border-teal-300/30 bg-teal-400/15 px-1.5 py-0.5 text-xs font-semibold text-teal-200 transition-all hover:-translate-y-0.5 hover:border-teal-300/60 hover:bg-teal-400/25" aria-label={`Open citation ${source.ref}: ${source.title}`} onClick={() => open(source)}>{part}</button>
          : part}</Fragment>;
      })}
    </p>
    {safeSources.length > 0 && <ul className="mt-3 flex flex-wrap gap-2">
      {safeSources.map(source => <li key={source.ref}>
        <button type="button" className="nav-button py-1.5 text-left text-xs hover:border-teal-300/40 hover:text-teal-100" onClick={() => open(source)}>
          <span className="font-semibold text-teal-300">[{source.ref}]</span>
          <span className="max-w-44 truncate">{source.title}</span>
          {location(source) && <span className="text-slate-400">· {location(source)}</span>}
        </button>
      </li>)}
    </ul>}
  </>;
}

export function CitationPreview({ source, token, close }: { source: Source; token: string; close: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [preview, setPreview] = useState<{ url: string; type: string }>();
  const [error, setError] = useState('');
  const canPreview = Boolean(token && source.file_id);
  const start = typeof source.start === 'number' && Number.isFinite(source.start) ? Math.max(0, source.start) : 0;
  const page = Number(source.locator_label?.match(/^pp?\.\s*(\d+)/i)?.[1]) || 1;

  useEffect(() => { dialog.current?.showModal(); }, []);
  useEffect(() => {
    if (!canPreview) return;
    let url: string | undefined;
    const controller = new AbortController();
    createApi(token).preview(source.file_id, controller.signal).then(blob => {
      if (controller.signal.aborted) return;
      url = URL.createObjectURL(blob);
      setPreview({ url, type: blob.type });
    }).catch(cause => {
      if (!controller.signal.aborted) setError(cause instanceof Error ? cause.message : 'Preview unavailable.');
    });
    return () => {
      controller.abort();
      if (url) URL.revokeObjectURL(url);
    };
  }, [canPreview, source.file_id, token]);

  const mediaUrl = preview ? `${preview.url}#t=${start}` : '';
  function seek(event: SyntheticEvent<HTMLMediaElement>) {
    const player = event.currentTarget;
    if (start > 0 && Number.isFinite(player.duration)) {
      player.currentTime = Math.min(start, player.duration);
    }
  }
  return <dialog ref={dialog} onClose={close} aria-labelledby="citation-title"
    className="w-[min(94vw,64rem)] max-h-[92vh] overflow-auto rounded-2xl border border-white/10 bg-slate-900/80 p-6 shadow-2xl shadow-black/50 backdrop-blur-xl text-white backdrop:bg-black/70">
    <header className="mb-4 flex items-start justify-between gap-4">
      <div className="min-w-0">
        <p className="mb-1 text-sm text-teal-200">Source preview · Citation {source.ref}</p>
        <h2 id="citation-title" className="break-words text-xl font-semibold">{source.title}</h2>
        {location(source) && <p className="mt-1 text-sm text-violet-200">{location(source)}</p>}
      </div>
      <button autoFocus className="nav-button" onClick={() => dialog.current?.close()}>Close</button>
    </header>
    {error && <p role="alert" className="text-slate-300">{error}</p>}
    {(!canPreview || error) && <dl className="surface-row mt-3 grid gap-x-4 gap-y-1 text-sm sm:grid-cols-[8rem_1fr]">
      <dt className="text-slate-400">File</dt><dd className="break-all">{source.title}</dd>
      {source.source_type && <><dt className="text-slate-400">Type</dt><dd className="uppercase">{source.source_type}</dd></>}
      {location(source) && <><dt className="text-slate-400">Location</dt><dd>{location(source)}</dd></>}
      <dt className="text-slate-400">Status</dt><dd>The original file is not linked, so only the saved location is shown.</dd>
    </dl>}
    {canPreview && !preview && !error && <p role="status">Loading original file…</p>}
    {preview?.type === 'application/pdf' && <Suspense fallback={<p role="status">Loading PDF viewer…</p>}>
      <PdfPage url={preview.url} page={page} />
    </Suspense>}
    {preview?.type.startsWith('video/') && <video className="max-h-[65vh] w-full rounded-lg bg-black" src={mediaUrl} controls playsInline onLoadedMetadata={seek} onError={() => setError('This browser could not play the video format.')} />}
    {preview?.type.startsWith('audio/') && <audio className="w-full" src={mediaUrl} controls onLoadedMetadata={seek} onError={() => setError('This browser could not play the audio format.')} />}
  </dialog>;
}
