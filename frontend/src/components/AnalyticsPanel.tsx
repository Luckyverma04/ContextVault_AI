import { useState } from 'react';
import type { AnalyticsSummary } from '../api/client';
import { triggerDownload } from '../utils/exportUtils';

export function AnalyticsPanel({
  summary,
  loading,
  days,
  onChangeDays,
  onExportCsv,
}: {
  summary: AnalyticsSummary | null;
  loading: boolean;
  days: number;
  onChangeDays: (days: number) => void;
  onExportCsv: () => Promise<Blob>;
}) {
  const [exporting, setExporting] = useState(false);

  async function handleCsv() {
    setExporting(true);
    try {
      const blob = await onExportCsv();
      triggerDownload(blob, 'contextvault-telemetry.csv', 'text/csv;charset=utf-8');
    } finally {
      setExporting(false);
    }
  }

  const ov = summary?.overview;
  const usage = summary?.usage;
  const maxStepMs = Math.max(1, ...(summary?.by_step.map(s => s.p90_ms) ?? [1]));

  return (
    <section className="space-y-4">
      <div className="card flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-semibold text-white">Workspace Telemetry &amp; Quota Analytics</h1>
          <p className="text-sm text-slate-300">
            Stage latency percentiles, AI engine breakdown, token efficiency &amp; rolling 24-hour allowance.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <select
            className="field py-1.5 text-xs font-medium"
            aria-label="Analytics window"
            value={days}
            onChange={e => onChangeDays(Number(e.target.value))}
          >
            <option value={7}>Last 7 days</option>
            <option value={14}>Last 14 days</option>
            <option value={30}>Last 30 days</option>
          </select>
          <button
            type="button"
            disabled={exporting || loading}
            onClick={() => void handleCsv()}
            className="primary py-2 text-xs"
          >
            {exporting ? 'Preparing CSV…' : '⬇ Export Telemetry CSV'}
          </button>
        </div>
      </div>

      {loading && !summary ? (
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {[1, 2, 3, 4].map(n => <div key={n} className="skeleton h-28" />)}
        </div>
      ) : summary && ov ? (
        <>
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="card-hover space-y-1">
              <span className="text-xs font-medium uppercase tracking-wider text-teal-200">AI Success Rate</span>
              <p className="text-3xl font-bold text-white">{ov.success_rate_pct}%</p>
              <p className="text-xs text-slate-300">
                {ov.ok_calls} succeeded · {ov.fallback_calls} lower-tier fallback{ov.fallback_calls === 1 ? '' : 's'}
              </p>
            </div>

            <div className="card-hover space-y-1">
              <span className="text-xs font-medium uppercase tracking-wider text-amber-200">AI Stage Latency</span>
              <p className="text-3xl font-bold text-white">{ov.p50_latency_ms} ms</p>
              <p className="text-xs text-slate-300">p50 median · p90 {ov.p90_latency_ms} ms</p>
            </div>

            <div className="card-hover space-y-1">
              <span className="text-xs font-medium uppercase tracking-wider text-violet-200">Total Tokens</span>
              <p className="text-3xl font-bold text-white">{ov.total_tokens.toLocaleString()}</p>
              <p className="text-xs text-slate-300">Across {ov.total_calls} grounded operations</p>
            </div>

            <div className="card-hover space-y-1">
              <span className="text-xs font-medium uppercase tracking-wider text-emerald-200">24h Run Allowance</span>
              {usage?.unlimited ? (
                <>
                  <p className="text-3xl font-bold text-white">Unlimited</p>
                  <p className="text-xs text-slate-300">Administrator exemption active</p>
                </>
              ) : (
                <>
                  <p className="text-3xl font-bold text-white">{usage?.used ?? 0} / {usage?.limit ?? 0}</p>
                  <p className="text-xs text-slate-300">
                    {usage?.left ?? 0} remaining{usage?.next_free ? ` · next free ${usage.next_free}` : ''}
                  </p>
                </>
              )}
            </div>
          </div>

          <div className="grid gap-4 lg:grid-cols-2">
            <section className="card space-y-3">
              <h2 className="text-base font-semibold text-white">Latency &amp; Token Usage by Stage</h2>
              {!summary.by_step.length ? (
                <p className="empty text-xs">Run a Study Kit generation, Viva evaluation, or AI Tutor query to collect stage telemetry.</p>
              ) : (
                <div className="space-y-3">
                  {summary.by_step.map(row => (
                    <div key={row.step} className="space-y-1">
                      <div className="flex items-center justify-between text-xs">
                        <span className="font-semibold text-white">{row.step}</span>
                        <span className="text-slate-300">
                          p50 {row.p50_ms}ms · p90 {row.p90_ms}ms · {row.tokens.toLocaleString()} tokens ({row.calls} runs)
                        </span>
                      </div>
                      <div className="h-2 overflow-hidden rounded-full bg-white/10">
                        <div
                          className="h-full rounded-full bg-gradient-to-r from-teal-300 to-amber-300 transition-all"
                          style={{ width: `${Math.max(6, Math.round((row.p90_ms / maxStepMs) * 100))}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </section>

            <section className="card space-y-3">
              <h2 className="text-base font-semibold text-white">Engine Breakdown &amp; Upload Pipeline</h2>
              <div className="grid gap-3 sm:grid-cols-2">
                <div className="surface-row">
                  <p className="text-xs text-slate-400">Indexed Uploads ({days}d)</p>
                  <p className="mt-1 text-xl font-bold text-white">{ov.uploads_ready} ready</p>
                  <p className="text-xs text-slate-300">p50 {ov.upload_p50_sec}s · p90 {ov.upload_p90_sec}s</p>
                </div>
                <div className="surface-row">
                  <p className="text-xs text-slate-400">Avg Quiz Mastery</p>
                  <p className="mt-1 text-xl font-bold text-white">{ov.avg_quiz_pct !== null ? `${ov.avg_quiz_pct}%` : '—'}</p>
                  <p className="text-xs text-slate-300">{ov.uploads_failed} failed upload job{ov.uploads_failed === 1 ? '' : 's'}</p>
                </div>
              </div>

              {summary.engine_breakdown.length > 0 && (
                <div className="space-y-1.5 pt-1">
                  {summary.engine_breakdown.map(item => (
                    <div key={item.engine} className="flex items-center justify-between rounded-xl border border-white/10 bg-white/[0.03] px-3 py-2 text-xs">
                      <span className="font-medium text-white">{item.engine}</span>
                      <span className="font-semibold text-teal-200">{item.calls} calls</span>
                    </div>
                  ))}
                </div>
              )}
            </section>
          </div>
        </>
      ) : null}
    </section>
  );
}
