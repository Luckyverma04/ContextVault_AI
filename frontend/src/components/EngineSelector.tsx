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
  const geminiReady = aiConfig?.gemini_configured ?? true;
  const isLocal = mode === 'ollama';

  return (
    <div className={`rounded-2xl border border-white/10 bg-slate-900/60 backdrop-blur-md ${compact ? 'p-3' : 'p-4'} space-y-2.5`}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <button
          type="button"
          disabled={disabled || !geminiReady}
          onClick={() => onChange('gemini')}
          className={`flex flex-1 items-center justify-between gap-3 rounded-xl border px-3.5 py-2.5 text-left transition-all ${
            !isLocal
              ? 'border-teal-300/45 bg-gradient-to-r from-teal-500/20 to-cyan-500/15 text-teal-50 shadow-lg shadow-teal-950/30'
              : 'border-white/10 bg-white/[0.04] text-slate-300 hover:border-white/25 hover:bg-white/[0.08]'
          } disabled:cursor-not-allowed disabled:opacity-50`}
        >
          <div className="min-w-0">
            <p className="flex items-center gap-1.5 text-sm font-semibold">
              <span aria-hidden="true">⚡</span>
              <span>Fast Cloud Mode (Gemini)</span>
            </p>
            <p className="text-xs text-slate-300">
              {geminiReady
                ? `Default · ${aiConfig?.gemini_model ?? 'gemini-3.8-flash'} · Strict grounded citations`
                : 'Add GEMINI_API_KEY in .env to enable Fast Cloud Mode'}
            </p>
          </div>
          {!isLocal && (
            <span className="shrink-0 rounded-full border border-teal-300/40 bg-teal-400/20 px-2.5 py-0.5 text-[11px] font-semibold text-teal-100">
              Active
            </span>
          )}
        </button>
      </div>

      <div className="border-t border-white/10 pt-2">
        <label className="flex cursor-pointer flex-wrap items-center justify-between gap-2 rounded-xl border border-white/10 bg-white/[0.03] px-3 py-2 text-xs transition-colors hover:border-white/20">
          <div className="flex items-center gap-2.5">
            <input
              type="checkbox"
              className="h-4 w-4 rounded accent-amber-400"
              disabled={disabled}
              checked={isLocal}
              onChange={event => onChange(event.target.checked ? 'ollama' : 'gemini')}
            />
            <span className="font-medium text-slate-200">🔒 Use Local Ollama (Offline)</span>
          </div>
          <span className="rounded-full border border-amber-300/25 bg-amber-400/10 px-2.5 py-0.5 text-[11px] text-amber-200">
            Runs 100% locally · Slower processing (~2–5 mins)
          </span>
        </label>
      </div>
    </div>
  );
}
