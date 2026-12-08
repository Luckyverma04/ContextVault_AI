import type { AiConfig, AiMode } from '../api/client';

export function EngineSelector({
  mode,
  onChange,
  aiConfig,
  disabled = false,
  compact = false,
}: {
  mode: AiMode;
  onChange: (next: AiMode) => void;
  aiConfig: AiConfig | null;
  disabled?: boolean;
  compact?: boolean;
}) {
  const cloudReady = aiConfig?.cloud_configured ?? true;
  const isLocal = mode === 'local';

  return (
    <div className={`card ${compact ? 'p-3' : 'p-4'} space-y-2.5`}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <button
          type="button"
          disabled={disabled || !cloudReady}
          onClick={() => onChange('cloud')}
          className={`flex flex-1 items-center justify-between gap-3 rounded-xl border px-3.5 py-2.5 text-left transition-all ${
            !isLocal
              ? 'engine-cloud-active shadow-lg'
              : 'engine-option-idle'
          } disabled:cursor-not-allowed disabled:opacity-50`}
        >
          <div className="min-w-0">
            <p className="flex items-center gap-1.5 text-sm font-semibold">
              <span aria-hidden="true">⚡</span>
              <span>Turbo Cloud Engine</span>
            </p>
            <p className="text-xs opacity-80">
              {cloudReady
                ? `${aiConfig?.cloud_engine_label ?? 'ContextVault Neural v2'} · Strict Grounded Citations`
                : 'Ask an administrator to configure a Cloud AI API key'}
            </p>
          </div>
          {!isLocal && (
            <span className="engine-active-pill shrink-0 rounded-full px-2.5 py-0.5 text-[11px] font-semibold">
              Active
            </span>
          )}
        </button>
      </div>

      <div className="border-t border-white/10 pt-2">
        <label className="engine-option-idle flex cursor-pointer flex-wrap items-center justify-between gap-2 rounded-xl border px-3 py-2 text-xs transition-colors">
          <div className="flex items-center gap-2.5">
            <input
              type="checkbox"
              className="h-4 w-4 rounded accent-amber-400"
              disabled={disabled}
              checked={isLocal}
              onChange={event => onChange(event.target.checked ? 'local' : 'cloud')}
            />
            <span className="font-medium">🔒 Local Vault Engine</span>
          </div>
          <span className="engine-local-badge rounded-full px-2.5 py-0.5 text-[11px]">
            100% Offline Private Mode · Slower processing (~2–5 mins)
          </span>
        </label>
      </div>
    </div>
  );
}
