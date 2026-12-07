import { useEffect, useRef, useState } from 'react';
import { getDocument, GlobalWorkerOptions } from 'pdfjs-dist';
import workerUrl from 'pdfjs-dist/build/pdf.worker.min.mjs?url';

GlobalWorkerOptions.workerSrc = workerUrl;

export default function PdfPage({ url, page }: { url: string; page: number }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [error, setError] = useState('');
  const [loaded, setLoaded] = useState(false);
  useEffect(() => {
    let active = true;
    const task = getDocument({ url, isEvalSupported: false });
    async function render() {
      const pdf = await task.promise;
      const sheet = await pdf.getPage(page);
      const target = canvas.current;
      if (!active || !target) return;
      const base = sheet.getViewport({ scale: 1 });
      const viewport = sheet.getViewport({ scale: Math.min(2, 1400 / Math.max(base.width, base.height)) });
      target.width = viewport.width;
      target.height = viewport.height;
      await sheet.render({ canvasContext: target.getContext('2d')!, viewport }).promise;
      if (active) setLoaded(true);
    }
    render().catch(() => { if (active) setError('Could not display the cited page. Open the original PDF below.'); });
    return () => { active = false; void task.destroy(); };
  }, [url, page]);
  return <>
    {error ? <p role="alert">{error}</p> : !loaded && <p role="status">Rendering page {page}…</p>}
    <canvas ref={canvas} hidden={!loaded} aria-label={`Cited page ${page}`} className="max-w-full rounded-lg" />
    <a className="inline-block py-2 text-violet-300 underline" href={`${url}#page=${page}`} target="_blank" rel="noopener noreferrer">Open full PDF at page {page}</a>
  </>;
}
