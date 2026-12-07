import type { ReactNode } from 'react';
import type { UploadJob, VaultDocument } from '../api/client';

export type Slice = { label: string; value: number; color: string };

const palette = ['#a78bfa', '#2dd4bf', '#fbbf24', '#fb7185', '#60a5fa', '#34d399', '#f472b6'];
const axis = '#94a3b8';
const grid = 'rgba(255,255,255,0.08)';

export function formatBytes(bytes: number) {
  if (bytes < 1024) return `${bytes} B`;
  const units = ['KB', 'MB', 'GB', 'TB'];
  let value = bytes / 1024;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) { value /= 1024; unit += 1; }
  return `${value >= 100 ? value.toFixed(0) : value.toFixed(1)} ${units[unit]}`;
}

function niceMax(max: number) {
  if (max <= 0) return 1;
  const power = 10 ** Math.floor(Math.log10(max));
  const n = max / power;
  return (n <= 1 ? 1 : n <= 2 ? 2 : n <= 5 ? 5 : 10) * power;
}

const short = (text: string, max = 9) => text.length > max ? `${text.slice(0, max - 1)}…` : text;

function Panel({ title, badge, children, className = '' }: { title: string; badge?: string; children: ReactNode; className?: string }) {
  return <section className={`card space-y-4 ${className}`}>
    <div className="flex items-center justify-between gap-3">
      <h2 className="text-lg font-semibold">{title}</h2>
      {badge && <span className="status-badge">{badge}</span>}
    </div>
    {children}
  </section>;
}

function ColumnChart({ id, data, format }: { id: string; data: Slice[]; format: (n: number) => string }) {
  const W = 560, H = 260, L = 56, R = 12, T = 14, B = 54;
  const max = niceMax(Math.max(0, ...data.map(d => d.value)));
  const iw = W - L - R, ih = H - T - B, step = iw / data.length, bw = Math.min(46, step * 0.62);
  const y = (v: number) => T + ih - (v / max) * ih;
  return <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={data.map(d => `${d.label}: ${format(d.value)}`).join(', ')}>
    <defs>{data.map((d, i) => <linearGradient key={i} id={`${id}-${i}`} x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stopColor={d.color} /><stop offset="100%" stopColor={d.color} stopOpacity="0.2" />
    </linearGradient>)}</defs>
    {[0, 0.25, 0.5, 0.75, 1].map(t => <g key={t}>
      <line x1={L} x2={W - R} y1={y(max * t)} y2={y(max * t)} stroke={grid} />
      <text x={L - 8} y={y(max * t) + 4} textAnchor="end" fontSize="10" fill={axis}>{format(max * t)}</text>
    </g>)}
    {data.map((d, i) => {
      const x = L + step * i + (step - bw) / 2;
      return <g key={d.label + i}>
        <title>{`${d.label}: ${format(d.value)}`}</title>
        <rect x={x} y={y(d.value)} width={bw} height={Math.max(2, T + ih - y(d.value))} rx="6" fill={`url(#${id}-${i})`} stroke={d.color} strokeOpacity="0.6" />
        <text x={x + bw / 2} y={y(d.value) - 6} textAnchor="middle" fontSize="10" fill="#e2e8f0">{format(d.value)}</text>
        <text x={x + bw / 2} y={H - B + 14} textAnchor="end" fontSize="10" fill={axis} transform={`rotate(-28 ${x + bw / 2} ${H - B + 14})`}>{short(d.label)}</text>
      </g>;
    })}
  </svg>;
}

function AreaChart({ id, points, format }: { id: string; points: { label: string; value: number }[]; format: (n: number) => string }) {
  const W = 560, H = 260, L = 56, R = 16, T = 14, B = 30;
  const max = niceMax(Math.max(0, ...points.map(p => p.value)));
  const iw = W - L - R, ih = H - T - B;
  const x = (i: number) => L + (iw * i) / Math.max(1, points.length - 1);
  const y = (v: number) => T + ih - (v / max) * ih;
  const line = points.map((p, i) => `${i ? 'L' : 'M'}${x(i)},${y(p.value)}`).join(' ');
  const area = `${line} L${x(points.length - 1)},${T + ih} L${x(0)},${T + ih} Z`;
  return <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label="Cumulative storage growth">
    <defs>
      <linearGradient id={`${id}-fill`} x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#a78bfa" stopOpacity="0.55" /><stop offset="100%" stopColor="#2dd4bf" stopOpacity="0.02" /></linearGradient>
      <linearGradient id={`${id}-line`} x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stopColor="#a78bfa" /><stop offset="100%" stopColor="#2dd4bf" /></linearGradient>
    </defs>
    {[0, 0.25, 0.5, 0.75, 1].map(t => <g key={t}>
      <line x1={L} x2={W - R} y1={y(max * t)} y2={y(max * t)} stroke={grid} />
      <text x={L - 8} y={y(max * t) + 4} textAnchor="end" fontSize="10" fill={axis}>{format(max * t)}</text>
    </g>)}
    <path d={area} fill={`url(#${id}-fill)`} />
    <path d={line} fill="none" stroke={`url(#${id}-line)`} strokeWidth="3" strokeLinejoin="round" style={{ filter: 'drop-shadow(0 0 6px #a78bfa99)' }} />
    {points.map((p, i) => <g key={i}>
      <title>{`${p.label}: ${format(p.value)} total`}</title>
      <circle cx={x(i)} cy={y(p.value)} r="4.5" fill="#0f172a" stroke="#2dd4bf" strokeWidth="2" />
    </g>)}
    <text x={L} y={H - 8} fontSize="10" fill={axis}>Oldest document</text>
    <text x={W - R} y={H - 8} textAnchor="end" fontSize="10" fill={axis}>Newest document</text>
  </svg>;
}

function ScatterPlot({ points }: { points: { label: string; x: number; y: number; color: string }[] }) {
  const W = 560, H = 260, L = 56, R = 16, T = 14, B = 36;
  const maxX = niceMax(Math.max(0, ...points.map(p => p.x)));
  const maxY = niceMax(Math.max(0, ...points.map(p => p.y)));
  const iw = W - L - R, ih = H - T - B;
  const px = (v: number) => L + (v / maxX) * iw;
  const py = (v: number) => T + ih - (v / maxY) * ih;
  return <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label="File size versus chunk count">
    {[0, 0.25, 0.5, 0.75, 1].map(t => <g key={t}>
      <line x1={L} x2={W - R} y1={py(maxY * t)} y2={py(maxY * t)} stroke={grid} />
      <text x={L - 8} y={py(maxY * t) + 4} textAnchor="end" fontSize="10" fill={axis}>{Math.round(maxY * t)}</text>
      <line y1={T} y2={T + ih} x1={px(maxX * t)} x2={px(maxX * t)} stroke={grid} />
      <text x={px(maxX * t)} y={H - 18} textAnchor="middle" fontSize="10" fill={axis}>{formatBytes(maxX * t)}</text>
    </g>)}
    {points.map((p, i) => <g key={i}>
      <title>{`${p.label}: ${formatBytes(p.x)}, ${p.y} chunks`}</title>
      <circle cx={px(p.x)} cy={py(p.y)} r="13" fill={p.color} opacity="0.18" />
      <circle cx={px(p.x)} cy={py(p.y)} r="6" fill={p.color} stroke="#fff" strokeOpacity="0.6" />
    </g>)}
    <text x={W - R} y={H - 2} textAnchor="end" fontSize="10" fill={axis}>File size →</text>
    <text x={12} y={T + 8} fontSize="10" fill={axis}>Chunks ↑</text>
  </svg>;
}

function Donut({ data, center, centerLabel }: { data: Slice[]; center: string; centerLabel: string }) {
  const total = data.reduce((sum, s) => sum + s.value, 0);
  const r = 42, c = 2 * Math.PI * r;
  let used = 0;
  return <div className="flex flex-wrap items-center gap-6">
    <div className="relative h-40 w-40 shrink-0">
      <svg viewBox="0 0 120 120" className="h-full w-full -rotate-90" role="img" aria-label={data.map(s => `${s.label}: ${s.value}`).join(', ')}>
        <circle cx="60" cy="60" r={r} fill="none" stroke={grid} strokeWidth="14" />
        {total > 0 && data.filter(s => s.value > 0).map(s => {
          const len = (s.value / total) * c;
          const el = <circle key={s.label} cx="60" cy="60" r={r} fill="none" stroke={s.color} strokeWidth="14"
            strokeDasharray={`${Math.max(0, len - 1.5)} ${c - Math.max(0, len - 1.5)}`} strokeDashoffset={-used}
            style={{ filter: `drop-shadow(0 0 6px ${s.color}88)` }}><title>{`${s.label}: ${s.value}`}</title></circle>;
          used += len;
          return el;
        })}
      </svg>
      <div className="absolute inset-0 grid place-items-center text-center">
        <div><strong className="block text-2xl">{center}</strong><span className="text-xs text-slate-300">{centerLabel}</span></div>
      </div>
    </div>
    <ul className="min-w-0 flex-1 space-y-2 text-sm">
      {data.map(s => <li key={s.label} className="flex items-center gap-2">
        <span className="h-3 w-3 shrink-0 rounded-full" style={{ background: s.color, boxShadow: `0 0 8px ${s.color}` }} />
        <span className="truncate text-slate-200">{s.label}</span>
        <span className="ml-auto shrink-0 pl-3 font-semibold">{s.value}</span>
      </li>)}
    </ul>
  </div>;
}

function HBars({ data, unit }: { data: Slice[]; unit: string }) {
  const max = Math.max(1, ...data.map(s => s.value));
  return <ul className="space-y-3">
    {data.map(s => <li key={s.label}>
      <div className="mb-1 flex items-center justify-between gap-3 text-sm">
        <span className="min-w-0 truncate text-slate-200" title={s.label}>{s.label}</span>
        <span className="shrink-0 text-slate-300">{s.value} {unit}</span>
      </div>
      <div className="h-3 overflow-hidden rounded-full bg-white/10">
        <div className="h-full rounded-full" style={{ width: `${Math.max(4, (s.value / max) * 100)}%`, background: `linear-gradient(90deg, ${s.color}, ${s.color}88)`, boxShadow: `0 0 12px ${s.color}66` }} />
      </div>
    </li>)}
  </ul>;
}

function Gauge({ percent, ready, total }: { percent: number; ready: number; total: number }) {
  const r = 52, c = 2 * Math.PI * r, arc = c * 0.75;
  return <div className="relative mx-auto h-44 w-44">
    <svg viewBox="0 0 140 140" className="h-full w-full" role="img" aria-label={`${percent}% of uploads ready`}>
      <defs><linearGradient id="gauge" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stopColor="#34d399" /><stop offset="100%" stopColor="#2dd4bf" /></linearGradient></defs>
      <circle cx="70" cy="70" r={r} fill="none" stroke={grid} strokeWidth="12" strokeLinecap="round" strokeDasharray={`${arc} ${c}`} transform="rotate(135 70 70)" />
      <circle cx="70" cy="70" r={r} fill="none" stroke="url(#gauge)" strokeWidth="12" strokeLinecap="round"
        strokeDasharray={`${arc * percent / 100} ${c}`} transform="rotate(135 70 70)" style={{ filter: 'drop-shadow(0 0 8px #34d39988)' }} />
    </svg>
    <div className="absolute inset-0 grid place-items-center text-center">
      <div><strong className="block text-3xl">{percent}%</strong><span className="text-xs text-slate-300">{ready} of {total} ready</span></div>
    </div>
  </div>;
}

export function DashboardAnalytics({ documents, jobs, loading }: { documents: VaultDocument[]; jobs: UploadJob[]; loading: boolean }) {
  if (loading) return <div className="grid gap-4 lg:grid-cols-2">{[0, 1, 2, 3].map(i => <div key={i} className="skeleton h-64" />)}</div>;
  if (!documents.length) return <section className="card space-y-3 text-center">
    <h2 className="text-lg font-semibold">Analytics will appear here</h2>
    <p className="empty">Upload and index a document to see storage growth, file types, chunk counts and more.</p>
    <a className="primary mx-auto inline-block" href="#vault">Upload your first file</a>
  </section>;

  const chronological = [...documents].reverse();
  let running = 0;
  const growth = chronological.map(doc => ({ label: doc.name, value: (running += doc.size_bytes) }));
  const totalBytes = running;

  const byType = new Map<string, number>();
  for (const doc of documents) {
    const ext = doc.name.includes('.') ? doc.name.split('.').pop()!.toLowerCase() : 'other';
    byType.set(ext, (byType.get(ext) ?? 0) + doc.size_bytes);
  }
  const typeSlices: Slice[] = [...byType.entries()].sort((a, b) => b[1] - a[1]).slice(0, 6)
    .map(([label, value], i) => ({ label: `.${label} · ${formatBytes(value)}`, value: Math.round(value / 1024), color: palette[i % palette.length] }));

  const largest = [...documents].sort((a, b) => b.size_bytes - a.size_bytes).slice(0, 7);
  const columns: Slice[] = largest.map((doc, i) => ({ label: doc.name, value: doc.size_bytes, color: palette[i % palette.length] }));
  const topChunks: Slice[] = [...documents].sort((a, b) => b.chunks - a.chunks).slice(0, 6)
    .map((doc, i) => ({ label: doc.name, value: doc.chunks, color: palette[i % palette.length] }));
  const scatter = documents.map((doc, i) => ({ label: doc.name, x: doc.size_bytes, y: doc.chunks, color: palette[i % palette.length] }));

  const ready = jobs.filter(job => job.status === 'READY').length;
  const percent = jobs.length ? Math.round((ready / jobs.length) * 100) : 0;
  const statusSlices: Slice[] = [
    { label: 'Ready', value: ready, color: '#34d399' },
    { label: 'In progress', value: jobs.filter(job => ['UPLOADING', 'UPLOADED', 'PROCESSING'].includes(job.status)).length, color: '#a78bfa' },
    { label: 'Failed', value: jobs.filter(job => job.status === 'FAILED').length, color: '#fb7185' },
  ];

  return <div className="grid gap-4 lg:grid-cols-3">
    <Panel title="Storage growth" badge={formatBytes(totalBytes)} className="lg:col-span-2">
      {growth.length < 2
        ? <p className="empty">Add one more document to see how your storage grows.</p>
        : <AreaChart id="growth" points={growth} format={formatBytes} />}
    </Panel>
    <Panel title="Storage by file type" badge={`${byType.size} types`}>
      <Donut data={typeSlices} center={formatBytes(totalBytes)} centerLabel="total" />
    </Panel>
    <Panel title="Largest documents" badge="by size" className="lg:col-span-2">
      <ColumnChart id="size" data={columns} format={formatBytes} />
    </Panel>
    <Panel title="Upload success rate" badge={`${jobs.length} uploads`}>
      <Gauge percent={percent} ready={ready} total={jobs.length} />
      <ul className="flex flex-wrap justify-center gap-x-4 gap-y-1 text-sm">
        {statusSlices.map(s => <li key={s.label} className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full" style={{ background: s.color }} />{s.label} <strong>{s.value}</strong>
        </li>)}
      </ul>
    </Panel>
    <Panel title="Chunks per document" badge="searchable pieces" className="lg:col-span-1">
      <HBars data={topChunks} unit="chunks" />
    </Panel>
    <Panel title="File size vs chunks" badge="scatter" className="lg:col-span-2">
      <ScatterPlot points={scatter} />
    </Panel>
  </div>;
}