import { useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import type { AdminAiConfig, ProviderSlotConfig } from '../api/client';

type AdminSavePayload = {
  cloud_api_key?: string;
  clear_key?: boolean;
  test_connection?: boolean;
  daily_limit?: number;
  auto_failover?: boolean;
  allow_video_default?: boolean;
  provider_updates?: Record<string, Record<string, unknown>>;
};

export function AdminKeyModal({
  onLoadConfig,
  onSaveConfig,
  onTestKey,
  onWakeModels,
  onUpdated,
  close,
}: {
  onLoadConfig: () => Promise<AdminAiConfig>;
  onSaveConfig: (payload: AdminSavePayload) => Promise<AdminAiConfig>;
  onTestKey: (input?: string | { cloud_api_key?: string; provider_id?: string; model?: string; base_url?: string }) => Promise<{ ok: boolean; message: string }>;
  onWakeModels?: () => Promise<{ woken: number; router_status: AdminAiConfig['router_status'] }>;
  onUpdated: () => Promise<void> | void;
  close: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [config, setConfig] = useState<AdminAiConfig | null>(null);
  const [apiKeyInput, setApiKeyInput] = useState('');
  const [dailyLimitInput, setDailyLimitInput] = useState('20');
  const [autoFailover, setAutoFailover] = useState(true);
  const [allowVideoDefault, setAllowVideoDefault] = useState(false);
  const [activeSlotId, setActiveSlotId] = useState<string>('cloud_primary');
  const [newSlotKey, setNewSlotKey] = useState('');
  const [newSlotKeyLabel, setNewSlotKeyLabel] = useState('');
  const [slotModelInput, setSlotModelInput] = useState('');
  const [slotBaseUrlInput, setSlotBaseUrlInput] = useState('');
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
        setAutoFailover(cfg.auto_failover ?? true);
        setAllowVideoDefault(Boolean(cfg.allow_video_default));
        const firstSlot = cfg.provider_slots?.[0];
        if (firstSlot) {
          setActiveSlotId(firstSlot.id);
          setSlotModelInput(firstSlot.model);
          setSlotBaseUrlInput(firstSlot.base_url);
        }
      })
      .catch(cause => { if (active) setError(cause instanceof Error ? cause.message : 'Unable to load admin AI configuration.'); })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [onLoadConfig]);

  const activeSlot: ProviderSlotConfig | null =
    config?.provider_slots?.find(s => s.id === activeSlotId) ?? config?.provider_slots?.[0] ?? null;

  function selectSlot(slot: ProviderSlotConfig) {
    setActiveSlotId(slot.id);
    setSlotModelInput(slot.model);
    setSlotBaseUrlInput(slot.base_url);
    setNewSlotKey('');
    setNewSlotKeyLabel('');
    setError('');
  }

  async function applySave(payload: AdminSavePayload, successText: string) {
    setSaving(true);
    setError('');
    setStatusMessage(null);
    try {
      const updated = await onSaveConfig(payload);
      setConfig(updated);
      setAutoFailover(Boolean(updated.auto_failover));
      setAllowVideoDefault(Boolean(updated.allow_video_default));
      if (updated.connection_test) {
        setStatusMessage({ ok: updated.connection_test.ok, text: updated.connection_test.message });
      } else {
        setStatusMessage({ ok: true, text: successText });
      }
      await onUpdated();
      return updated;
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Could not update Cloud AI configuration.');
      return null;
    } finally {
      setSaving(false);
    }
  }

  async function handleSave(e: FormEvent) {
    e.preventDefault();
    const cleaned = apiKeyInput.trim();
    const parsedLimit = Math.max(0, Math.min(10000, Number.parseInt(dailyLimitInput || '0', 10) || 0));
    if (cleaned && cleaned.length < 10) {
      setError('Enter a valid Cloud AI API key (at least 10 characters), or leave blank to save policy settings.');
      return;
    }
    const providerUpdates: Record<string, Record<string, unknown>> = {};
    if (activeSlot) {
      providerUpdates[activeSlot.id] = {
        model: slotModelInput.trim() || activeSlot.model,
        base_url: slotBaseUrlInput.trim() || activeSlot.base_url,
      };
    }
    const updated = await applySave({
      ...(cleaned ? { cloud_api_key: cleaned, test_connection: true } : {}),
      daily_limit: parsedLimit,
      auto_failover: autoFailover,
      allow_video_default: allowVideoDefault,
      ...(Object.keys(providerUpdates).length ? { provider_updates: providerUpdates } : {}),
    }, cleaned ? 'Cloud AI API key encrypted & hot-reloaded.' : 'AI Engine policies & quota updated.');
    if (updated) setApiKeyInput('');
  }

  async function handleAddSlotKey() {
    if (!activeSlot) return;
    const raw = newSlotKey.trim();
    if (raw.length < 10) {
      setError('Enter an API key of at least 10 characters before adding.');
      return;
    }
    const updated = await applySave({
      provider_updates: {
        [activeSlot.id]: {
          enabled: true,
          model: slotModelInput.trim() || activeSlot.model,
          base_url: slotBaseUrlInput.trim() || activeSlot.base_url,
          add_key: raw,
          ...(newSlotKeyLabel.trim() ? { add_key_label: newSlotKeyLabel.trim() } : {}),
        },
      },
    }, `Added encrypted backup key to ${activeSlot.label}.`);
    if (updated) {
      setNewSlotKey('');
      setNewSlotKeyLabel('');
    }
  }

  async function handleSlotAction(slotId: string, action: Record<string, unknown>, message: string) {
    await applySave({ provider_updates: { [slotId]: action } }, message);
  }

  async function handleMoveKey(slot: ProviderSlotConfig, idx: number, dir: -1 | 1) {
    const targetIdx = idx + dir;
    if (targetIdx < 0 || targetIdx >= slot.keys.length) return;
    const ids = slot.keys.map(k => k.id);
    const [item] = ids.splice(idx, 1);
    ids.splice(targetIdx, 0, item);
    await handleSlotAction(slot.id, { reorder_key_ids: ids }, 'Reordered engine key priority.');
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

  async function handleTest(providerId?: string) {
    setTesting(true);
    setError('');
    setStatusMessage(null);
    try {
      const pid = providerId || activeSlot?.id || 'cloud_primary';
      const candidate =
        (pid === activeSlot?.id ? newSlotKey.trim() : '') ||
        (pid === 'cloud_primary' ? apiKeyInput.trim() : '') ||
        undefined;
      const res = await onTestKey({
        provider_id: pid,
        ...(candidate ? { cloud_api_key: candidate } : {}),
        ...(pid === activeSlot?.id && slotModelInput.trim() ? { model: slotModelInput.trim() } : {}),
        ...(pid === activeSlot?.id && slotBaseUrlInput.trim() ? { base_url: slotBaseUrlInput.trim() } : {}),
      });
      setStatusMessage({ ok: res.ok, text: res.message });
    } catch (cause) {
      setStatusMessage({ ok: false, text: cause instanceof Error ? cause.message : 'Connectivity check failed.' });
    } finally {
      setTesting(false);
    }
  }

  async function handleClear() {
    const updated = await applySave({ clear_key: true }, 'Primary Cloud AI API key cleared.');
    if (updated) setApiKeyInput('');
  }

  return (
    <dialog
      ref={dialog}
      onClose={saving ? undefined : close}
      aria-labelledby="admin-key-title"
      className="card modal w-[min(96vw,48rem)] max-h-[92vh] overflow-auto"
    >
      <div className="flex items-start justify-between gap-4 border-b border-white/10 pb-3">
        <div>
          <p className="text-xs font-semibold uppercase tracking-wider text-amber-200">Administrator Control</p>
          <h2 id="admin-key-title" className="text-xl font-semibold text-white">Multi-Engine &amp; Encrypted Key Vault</h2>
        </div>
        <button type="button" className="nav-button py-1.5 text-xs" disabled={saving} onClick={() => dialog.current?.close()}>
          Close
        </button>
      </div>

      <div className="mt-4 space-y-4">
        {loading ? (
          <div className="space-y-2.5">
            <div className="skeleton h-12" />
            <div className="skeleton h-28" />
          </div>
        ) : (
          <>
            <div className="surface-row flex flex-wrap items-center justify-between gap-3">
              <div>
                <p className="text-xs font-medium text-slate-300">Primary Slot Status</p>
                <p className="mt-0.5 text-sm font-semibold text-white">{config?.masked_key ?? 'Not Configured'}</p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                {config?.vault_persisted && (
                  <span className="rounded-full border border-emerald-300/35 bg-emerald-400/15 px-3 py-1 text-[11px] font-semibold text-emerald-100">
                    🔒 {config.vault_status_label ?? 'Persisted in Vault • Survives Restarts'}
                  </span>
                )}
                <span className="status-badge" data-status={config?.cloud_configured ? 'READY' : 'FAILED'}>
                  {config?.cloud_configured ? '⚡ Multi-Engine Ready' : 'Not Configured'}
                </span>
              </div>
            </div>

            {config?.provider_slots && config.provider_slots.length > 0 && (
              <div className="space-y-3">
                <div className="flex flex-wrap gap-1.5">
                  {config.provider_slots.map(slot => (
                    <button
                      key={slot.id}
                      type="button"
                      onClick={() => selectSlot(slot)}
                      className={`rounded-xl border px-3 py-1.5 text-xs font-medium transition ${
                        activeSlot?.id === slot.id
                          ? 'border-teal-300/60 bg-teal-400/15 text-teal-100'
                          : 'border-white/10 bg-white/[0.03] text-slate-300 hover:bg-white/[0.06]'
                      }`}
                    >
                      <span>{slot.label}</span>
                      <span className="ml-1.5 opacity-75">
                        ({slot.id === 'local_vault'
                          ? (slot.keys.some(k => k.enabled) ? `${slot.keys.filter(k => k.enabled).length} cloud key` : slot.enabled ? 'Local Ready' : 'Off')
                          : `${slot.keys.filter(k => k.enabled).length} key`})
                      </span>
                    </button>
                  ))}
                </div>

                {activeSlot && (
                  <div className="surface-row space-y-3">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <div className="flex flex-wrap items-center gap-2">
                          <p className="text-sm font-semibold text-white">{activeSlot.label}</p>
                          {activeSlot.role_badge && (
                            <span className="rounded-full border border-sky-300/35 bg-sky-400/15 px-2.5 py-0.5 text-[10px] font-semibold text-sky-100">
                              {activeSlot.role_badge}
                            </span>
                          )}
                          {activeSlot.id === 'local_vault' && (
                            <span className="rounded-full border border-emerald-300/35 bg-emerald-400/15 px-2.5 py-0.5 text-[10px] font-semibold text-emerald-100">
                              {activeSlot.keys.some(k => k.enabled)
                                ? 'Cloud Key Mode'
                                : activeSlot.keyless_local_ready !== false
                                  ? 'Ready (Local No-Key Mode)'
                                  : 'Key Required for Remote URL'}
                            </span>
                          )}
                        </div>
                        <p className="mt-0.5 text-xs text-slate-300">{activeSlot.description}</p>
                      </div>
                      <label className="flex items-center gap-2 text-xs text-slate-200 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={activeSlot.enabled}
                          disabled={saving}
                          onChange={() => void handleSlotAction(activeSlot.id, { enabled: !activeSlot.enabled }, `${activeSlot.label} ${!activeSlot.enabled ? 'enabled' : 'disabled'}.`)}
                        />
                        Enabled
                      </label>
                    </div>

                    <div className="grid gap-2 sm:grid-cols-2">
                      <label className="block text-xs text-slate-300">
                        Engine Model ID
                        <input
                          className="field mt-1 w-full font-mono text-xs"
                          value={slotModelInput}
                          disabled={saving}
                          onChange={e => setSlotModelInput(e.target.value)}
                        />
                      </label>
                      <label className="block text-xs text-slate-300">
                        Endpoint Base URL
                        <input
                          className="field mt-1 w-full font-mono text-xs"
                          value={slotBaseUrlInput}
                          disabled={saving}
                          onChange={e => setSlotBaseUrlInput(e.target.value)}
                        />
                      </label>
                    </div>

                    <div className="space-y-2 border-t border-white/10 pt-2">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <p className="text-xs font-medium text-slate-200">
                          {activeSlot.id === 'local_vault'
                            ? `Optional Cloud Backup API Keys (${activeSlot.keys.length})`
                            : `Encrypted API Keys (${activeSlot.keys.length})`}
                        </p>
                        {activeSlot.id === 'local_vault' && (
                          <span className="text-[11px] text-slate-400">
                            Leave empty for local keyless runtime; add an encrypted key for remote cloud backup endpoints.
                          </span>
                        )}
                      </div>
                      {activeSlot.keys.length === 0 ? (
                        <p className="text-xs text-slate-400">
                          {activeSlot.id === 'local_vault'
                            ? 'No cloud key stored — local endpoint runs in zero-key mode when reachable.'
                            : `No keys stored in ${activeSlot.label} yet.`}
                        </p>
                      ) : (
                        <div className="space-y-1.5">
                          {activeSlot.keys.map((k, idx) => (
                            <div key={k.id} className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-white/10 bg-black/20 px-2.5 py-1.5 text-xs">
                              <div className="min-w-0">
                                <span className="font-medium text-white">{k.label}</span>
                                <span className="ml-2 font-mono text-slate-300">{k.masked_key}</span>
                              </div>
                              <div className="flex items-center gap-1.5">
                                <button type="button" className="nav-button py-0.5 px-2 text-[11px]" disabled={saving || idx === 0} onClick={() => void handleMoveKey(activeSlot, idx, -1)}>↑</button>
                                <button type="button" className="nav-button py-0.5 px-2 text-[11px]" disabled={saving || idx === activeSlot.keys.length - 1} onClick={() => void handleMoveKey(activeSlot, idx, 1)}>↓</button>
                                <button type="button" className="nav-button py-0.5 px-2 text-[11px]" disabled={saving} onClick={() => void handleSlotAction(activeSlot.id, { toggle_key_id: k.id }, 'Updated key state.')}>
                                  {k.enabled ? 'Active' : 'Paused'}
                                </button>
                                <button type="button" className="danger-button py-0.5 px-2 text-[11px]" disabled={saving} onClick={() => void handleSlotAction(activeSlot.id, { remove_key_id: k.id }, 'Removed key.')}>
                                  Remove
                                </button>
                              </div>
                            </div>
                          ))}
                        </div>
                      )}

                      <div className="grid gap-2 sm:grid-cols-[1fr_1.4fr_auto]">
                        <input
                          className="field text-xs"
                          placeholder="Optional label (e.g. Key #2)"
                          value={newSlotKeyLabel}
                          disabled={saving}
                          onChange={e => setNewSlotKeyLabel(e.target.value)}
                        />
                        <input
                          className="field font-mono text-xs"
                          type={showKey ? 'text' : 'password'}
                          placeholder={activeSlot.id === 'local_vault' ? 'Optional cloud backup key…' : `Paste key for ${activeSlot.label}…`}
                          value={newSlotKey}
                          disabled={saving}
                          onChange={e => setNewSlotKey(e.target.value)}
                        />
                        <button type="button" className="nav-button text-xs" disabled={saving || newSlotKey.trim().length < 10} onClick={() => void handleAddSlotKey()}>
                          + Add Key
                        </button>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}

            <form className="space-y-3" onSubmit={handleSave}>
              <label className="block text-sm text-slate-200">
                Quick-Set Primary Cloud API Key
                <div className="mt-1.5 flex gap-2">
                  <input
                    className="field min-w-0 flex-1 font-mono text-sm"
                    type={showKey ? 'text' : 'password'}
                    autoComplete="off"
                    placeholder="Paste primary Cloud AI API key…"
                    value={apiKeyInput}
                    disabled={saving || testing}
                    onChange={e => setApiKeyInput(e.target.value)}
                  />
                  <button type="button" className="nav-button shrink-0 text-xs" onClick={() => setShowKey(prev => !prev)}>
                    {showKey ? 'Hide' : 'Show'}
                  </button>
                </div>
                <span className="mt-1 block text-xs text-slate-400">
                  Encrypted with HKDF + AES-256-GCM in PostgreSQL and hot-reloaded with zero restart.
                </span>
              </label>

              <div className="grid gap-3 sm:grid-cols-2">
                <label className="flex items-start gap-2.5 rounded-xl border border-white/10 bg-white/[0.03] px-3 py-2.5 text-xs text-slate-200 cursor-pointer">
                  <input
                    type="checkbox"
                    className="mt-0.5"
                    checked={autoFailover}
                    disabled={saving}
                    onChange={e => setAutoFailover(e.target.checked)}
                  />
                  <span>
                    <strong className="block text-white">Auto-Failover Active (Zero-Downtime Chain)</strong>
                    <span className="text-slate-400">ON (default) seamlessly switches interactive Q&amp;A/interviews to backup engines on 429/503 without consuming upload quota.</span>
                  </span>
                </label>

                <label className="flex items-start gap-2.5 rounded-xl border border-white/10 bg-white/[0.03] px-3 py-2.5 text-xs text-slate-200 cursor-pointer">
                  <input
                    type="checkbox"
                    className="mt-0.5"
                    checked={allowVideoDefault}
                    disabled={saving}
                    onChange={e => setAllowVideoDefault(e.target.checked)}
                  />
                  <span>
                    <strong className="block text-white">Default Allow Video Uploads</strong>
                    <span className="text-slate-400">Keep OFF by default to prioritize fast document indexing &amp; save storage.</span>
                  </span>
                </label>
              </div>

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
                      Active Cascade &amp; Key Pool ({config.router_status.active_tiers} active · {config.router_status.resting_tiers} resting)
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
                    disabled={saving || testing}
                    onClick={() => void handleTest(activeSlot?.id)}
                  >
                    {testing ? 'Testing…' : `Test ${activeSlot?.label ?? 'Engine'}`}
                  </button>
                  {config?.cloud_configured && (
                    <button
                      type="button"
                      className="danger-button text-xs"
                      disabled={saving || testing}
                      onClick={() => void handleClear()}
                    >
                      Clear Primary Key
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
