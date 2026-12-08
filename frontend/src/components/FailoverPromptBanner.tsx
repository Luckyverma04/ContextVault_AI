import { memo } from 'react';

export type PendingFailoverPrompt = {
  message: string;
  cooldownSeconds?: number;
  failedSlotLabel?: string;
  availableBackupSlot?: string | null;
  backupLabel?: string | null;
  retry: (targetSlotId?: string) => Promise<void> | void;
};

export const FailoverPromptBanner = memo(function FailoverPromptBanner({
  prompt,
  busy = false,
  onCancel,
}: {
  prompt: PendingFailoverPrompt | null;
  busy?: boolean;
  onCancel: () => void;
}) {
  if (!prompt) return null;
  const hasBackup = Boolean(prompt.availableBackupSlot && prompt.backupLabel);
  return (
    <div
      role="alert"
      className="card border-amber-300/40 bg-amber-500/10 px-4 py-3 flex flex-wrap items-center justify-between gap-3"
    >
      <div className="min-w-0 flex-1 space-y-0.5">
        <p className="text-xs font-semibold uppercase tracking-wider text-amber-200">
          Engine Limit Reached · Permission Required
          {typeof prompt.cooldownSeconds === 'number' ? ` · Resets in ${prompt.cooldownSeconds}s` : ''}
        </p>
        <p className="text-sm text-white">
          {prompt.message || (
            hasBackup
              ? `${prompt.failedSlotLabel ?? 'Primary Engine'} limit reached. Switch to ${prompt.backupLabel} to retry?`
              : `${prompt.failedSlotLabel ?? 'Primary Engine'} limit reached.`
          )}
        </p>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        {hasBackup && (
          <button
            type="button"
            disabled={busy}
            className="primary text-xs py-1.5 px-3"
            onClick={() => void prompt.retry(prompt.availableBackupSlot ?? undefined)}
          >
            {busy ? 'Switching…' : `Switch to ${prompt.backupLabel} & Retry`}
          </button>
        )}
        <button
          type="button"
          disabled={busy}
          className="nav-button text-xs py-1.5 px-3"
          onClick={onCancel}
        >
          Cancel
        </button>
      </div>
    </div>
  );
});
