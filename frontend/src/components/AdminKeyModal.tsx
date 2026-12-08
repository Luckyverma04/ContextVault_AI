import { useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import type { AdminAiConfig } from '../api/client';

export function AdminKeyModal({
  onLoadConfig,
  onSaveConfig,
  onTestKey,
  onWakeModels,
  onUpdated,
  close,
}: {
  onLoadConfig: () => Promise<AdminAiConfig>;
  onSaveConfig: (payload: { cloud_api_key?: string; clear_key?: boolean; test_connection?: boolean; daily_limit?: number }) => Promise<AdminAiConfig>;
  onTestKey: (cloudApiKey?: string) => Promise<{ ok: boolean; message: string }>;
  onWakeModels?: () => Promise<{ woken: number; router_status: AdminAiConfig['router_status'] }>;
  onUpdated: () => Promise<void> | void;
  close: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [config, setConfig] = useState<AdminAiConfig | null>(null);
  const [apiKeyInput, setApiKeyInput] = useState('');
  const [dailyLimitInput, setDailyLimitInput] = useState('20');
  const [showKey, setShowKey] = useState(false);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [testing, setTesting] = useState(false);
  const [waking, setWaking] = useState(false);
  const [statusMessage, setStatusMessage] = useState<{ ok: boolean; text: string } | null>(null);
  const [error, setError] = useState('');

  useEffect(() => {
    if (!dialog.current?.open) dialog.current?.showModal();
    let active = true;
    onLoadConfig()
      .then(cfg => {
        if (!active) return;
        setConfig(cfg);
        if (typeof cfg.daily_limit === 'number') setDailyLimitInput(String(cfg.daily_limit));
      })
      .catch(cause => { if (active) setError(cause instanceof Error ? cause.message : 'Unable to load admin AI configuration.'); })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [onLoadConfig]);

  async function handleSave(e: FormEvent) {
    e.preventDefault();
    const cleaned = apiKeyInput.trim();
    const parsedLimit = Math.max(0, Math.min(10000, Number.parseInt(dailyLimitInput || '0', 10) || 0));
    if (cleaned && cleaned.length < 10) {
      setError('Enter a valid Cloud AI API key (at least 10 characters), or leave blank to update only quota settings.');
      return;
    }
    setSaving(true);
    setError('');
    setStatusMessage(null);
    try {
      const updated = await onSaveConfig({
        ...(cleaned ? { cloud_api_key: cleaned, test_connection: true } : {}),
        daily_limit: parsedLimit,
      });
      setConfig(updated);
      setApiKeyInput('');
      if (updated.connection_test) {
        setStatusMessage({ ok: updated.connection_test.ok, text: updated.connection_test.message });
      } else {
        setStatusMessage({ ok: true, text: cleaned ? 'Cloud AI API key encrypted & hot-reloaded.' : 'Daily usage limit updated.' });
      }
      await onUpdated();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Could not update Cloud AI configuration.');
    } finally {
      setSaving(false);
    }
  }

  async function handleWake() {
    if (!onWakeModels) return;
    setWaking(true);
    try {
      const res = await onWakeModels();
      setConfig(prev => (prev ? { ...prev, router_status: res.router_status } : prev));
      setStatusMessage({ ok: true, text: `Woke ${res.woken} resting tier(s). Cascade reset.` });
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Could not wake resting tiers.');
    } finally {
      setWaking(false);
    }
  }

  async function handleTest() {
    setTesting(true);
    setError('');
    setStatusMessage(null);
    try {
      const candidate = apiKeyInput.trim() || undefined;
      const res = await onTestKey(candidate);
      setStatusMessage({ ok: res.ok, text: res.message });
    } catch (cause) {
      setStatusMessage({ ok: false, text: cause instanceof Error ? cause.message : 'Connectivity check failed.' });
    } finally {
      setTesting(false);
    }
  }

  async function handleClear() {
    setSaving(true);
    setError('');
    setStatusMessage(null);
    try {
      const updated = await onSaveConfig({ clear_key: true });
      setConfig(updated);
      setApiKeyInput('');
      setStatusMessage({ ok: true, text: 'Cloud AI API key cleared. Workspace switched to Local Vault fallback.' });
      await onUpdated();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Could not clear Cloud AI API key.');
    } finally {
      setSaving(false);
    }
  }

  return (
    <dialog
      ref={dialog}
      onClose={saving ? undefined : close}
      aria-labelledby="admin-key-title"
      className="card modal w-[min(94vw,36rem)] max-h-[90vh] overflow-auto"
    >
      <div className="flex items-start justify-between gap-4 border-b border-white/10 pb-3">
        <div>
          <p className="text-xs font-semibold uppercase tracking-wider text-amber-200">Administrator Control</p>
          <h2 id="admin-key-title" className="text-xl font-semibold text-white">Live Cloud AI API Key Manager</h2>
        </div>
        <button type="button" className="nav-button py-1.5 text-xs" disabled={saving} onClick={() => dialog.current?.close()}>
          Close
        </button>
      </div>

      <div className="mt-4 space-y-4">
        {loading ? (
          <div className="space-y-2.5">
            <div className="skeleton h-12" />
            <div className="skeleton h-10" />
          </div>
        ) : (
          <>
            <div className="surface-row flex flex-wrap items-center justify-between gap-3">
              <div>
                <p className="text-xs font-medium text-slate-300">Current Key Status</p>
                <p className="mt-0.5 text-sm font-semibold text-white">{config?.masked_key ?? 'Not Configured'}</p>
              </div>
              <span
                className="status-badge"
                data-status={config?.cloud_configured ? 'READY' : 'FAILED'}
              >
                {config?.cloud_configured ? '⚡ Turbo Cloud Ready' : 'Not Configured'}
              </span>
            </div>

            {config && (
              <div className="grid gap-2 text-xs text-slate-300 sm:grid-cols-2">
                <div className="rounded-xl border border-white/10 bg-white/[0.03] px-3 py-2">
                  <span className="block text-[11px] uppercase tracking-wider text-teal-200">Cloud Engine</span>
                  <span className="font-semibold text-white">{config.cloud_engine_label}</span>
                </div>
                <div className="rounded-xl border border-white/10 bg-white/[0.03] px-3 py-2">
                  <span className="block text-[11px] uppercase tracking-wider text-amber-200">Offline Engine</span>
                  <span className="font-semibold text-white">{config.local_engine_label}</span>
                </div>
              </div>
            )}

            <form className="space-y-3" onSubmit={handleSave}>
              <label className="block text-sm text-slate-200">
                New Cloud AI API Key
                <div className="mt-1.5 flex gap-2">
                  <input
                    className="field min-w-0 flex-1 font-mono text-sm"
                    type={showKey ? 'text' : 'password'}
                    autoComplete="off"
                    placeholder="Paste new Cloud AI API key…"
                    value={apiKeyInput}
                    disabled={saving || testing}
                    onChange={e => setApiKeyInput(e.target.value)}
                  />
                  <button
                    type="button"
                    className="nav-button shrink-0 text-xs"
                    onClick={() => setShowKey(prev => !prev)}
                  >
                    {showKey ? 'Hide' : 'Show'}
                  </button>
                </div>
                <span className="mt-1 block text-xs text-slate-400">
                  Encrypted with AES-256-GCM in PostgreSQL and hot-reloaded without restarting the server.
                </span>
              </label>

              <label className="block text-sm text-slate-200">
                Daily Run Limit per Member (24h rolling, 0 = unlimited)
                <input
                  type="number"
                  min={0}
                  max={10000}
                  className="field mt-1.5 w-full text-sm"
                  value={dailyLimitInput}
                  disabled={saving || testing}
                  onChange={e => setDailyLimitInput(e.target.value)}
                />
              </label>

              {config?.router_status && (
                <div className="surface-row space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-semibold text-white">
                      Flash Cascade ({config.router_status.active_tiers} active · {config.router_status.resting_tiers} resting)
                    </span>
                    {onWakeModels && config.router_status.resting_tiers > 0 && (
                      <button type="button" disabled={waking} onClick={() => void handleWake()} className="nav-button py-1 px-2.5 text-[11px]">
                        {waking ? 'Waking…' : 'Try All Tiers Now'}
                      </button>
                    )}
                  </div>
                  <div className="space-y-1">
                    {config.router_status.cascade.map(tier => (
                      <div key={tier.tier} className="flex items-center justify-between text-[11px] text-slate-300">
                        <span>{tier.tier}</span>
                        <span className={tier.resting ? 'text-amber-200' : 'text-emerald-200'}>
                          {tier.resting ? `Resting (${tier.resting.kind})` : `Ready · ${tier.calls_today} calls`}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {error && (
                <p role="alert" className="rounded-xl border border-rose-400/30 bg-rose-500/15 px-3 py-2 text-xs text-rose-200">
                  {error}
                </p>
              )}

              {statusMessage && (
                <p
                  role="status"
                  className={`rounded-xl border px-3 py-2 text-xs font-medium ${
                    statusMessage.ok
                      ? 'border-emerald-400/35 bg-emerald-500/15 text-emerald-200'
                      : 'border-rose-400/35 bg-rose-500/15 text-rose-200'
                  }`}
                >
                  {statusMessage.text}
                </p>
              )}

              <div className="flex flex-wrap items-center justify-between gap-2 border-t border-white/10 pt-3">
                <div className="flex flex-wrap gap-2">
                  <button
                    type="button"
                    className="nav-button text-xs"
                    disabled={saving || testing || (!apiKeyInput.trim() && !config?.cloud_configured)}
                    onClick={() => void handleTest()}
                  >
                    {testing ? 'Testing…' : 'Test Connectivity'}
                  </button>
                  {config?.cloud_configured && (
                    <button
                      type="button"
                      className="danger-button text-xs"
                      disabled={saving || testing}
                      onClick={() => void handleClear()}
                    >
                      Clear Key
                    </button>
                  )}
                </div>

                <button type="submit" className="primary text-sm" disabled={saving || testing || (Boolean(apiKeyInput.trim()) && apiKeyInput.trim().length < 10)}>
                  {saving ? 'Saving…' : 'Save & Hot-Reload Config'}
                </button>
              </div>
            </form>
          </>
        )}
      </div>
    </dialog>
  );
}
