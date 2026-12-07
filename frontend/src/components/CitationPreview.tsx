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
  return source.source_type === 'audio' || source.source_type === 'video';
}

function location(source: Source) {
  return timed(source) && typeof source.start === 'number' && Number.isFinite(source.start)
    ? timestamp(source.start) : source.locator_label;
}

export function CitationMessage({ content, sources, open }: {
  content: string; sources: Source[]; open: (source: Source) => void;
}) {
  const byRef = new Map(sources.map(source => [source.ref, source]));
  return <>
    <p className="mt-1 whitespace-pre-wrap break-words">
      {content.split(/(\[\d+\])/g).map((part, index) => {
        const source = /^\[\d+\]$/.test(part) ? byRef.get(Number(part.slice(1, -1))) : undefined;
        return <Fragment key={index}>{source
          ? <button type="button" className="font-semibold text-violet-300 underline" aria-label={`Open citation ${source.ref}: ${source.title}`} onClick={() => open(source)}>{part}</button>
          : part}</Fragment>;
      })}
    </p>
    {sources.length > 0 && <ul className="mt-3 flex flex-wrap gap-2">
      {sources.map(source => <li key={source.ref}>
        <button type="button" className="nav-button text-left" onClick={() => open(source)}>
          [{source.ref}] {source.title}{location(source) ? ` Â· ${location(source)}` : ''}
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
    className="w-[min(94vw,64rem)] max-h-[92vh] overflow-auto rounded-2xl border border-white/10 bg-slate-900/95 p-6 backdrop-blur-lg text-white backdrop:bg-black/70">
    <header className="mb-4 flex items-start justify-between gap-4">
      <div className="min-w-0">
        <p className="mb-1 text-sm text-teal-200">Source preview · Citation {source.ref}</p>
        <h2 id="citation-title" className="break-words text-xl font-semibold">{source.title}</h2>
        {location(source) && <p className="mt-1 text-sm text-violet-200">{location(source)}</p>}
      </div>
      <button autoFocus className="nav-button" onClick={() => dialog.current?.close()}>Close</button>
    </header>
    {error && <p role="alert" className="text-slate-300">{error}</p>}
    {!canPreview && <p className="text-slate-300">The original file is unavailable for preview.</p>}
    {canPreview && !preview && !error && <p role="status">Loading original fileâ€¦</p>}
    {preview?.type === 'application/pdf' && <Suspense fallback={<p role="status">Loading PDF viewer…</p>}>
      <PdfPage url={preview.url} page={page} />
    </Suspense>}
    {preview?.type.startsWith('video/') && <video className="max-h-[65vh] w-full rounded-lg bg-black" src={mediaUrl} controls playsInline onLoadedMetadata={seek} onError={() => setError('This browser could not play the video format.')} />}
    {preview?.type.startsWith('audio/') && <audio className="w-full" src={mediaUrl} controls onLoadedMetadata={seek} onError={() => setError('This browser could not play the audio format.')} />}
  </dialog>;
}
