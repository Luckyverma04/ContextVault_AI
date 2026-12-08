import { useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import type { DocumentShareEntry } from '../api/client';

export function ShareModal({
  resourceId,
  resourceName,
  onLoadShares,
  onUpsertShare,
  onRemoveShare,
  onSetLinkAccess,
  close,
}: {
  resourceId: string;
  resourceName: string;
  onLoadShares: (id: string) => Promise<{ link_access?: 'viewer' | 'editor' | null; shares: DocumentShareEntry[] }>;
  onUpsertShare: (id: string, email: string, role: 'viewer' | 'editor') => Promise<unknown>;
  onRemoveShare: (id: string, email: string) => Promise<unknown>;
  onSetLinkAccess: (id: string, role: 'viewer' | 'editor' | null) => Promise<unknown>;
  close: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [shares, setShares] = useState<DocumentShareEntry[]>([]);
  const [linkAccess, setLinkAccess] = useState<'viewer' | 'editor' | null>(null);
  const [email, setEmail] = useState('');
  const [role, setRole] = useState<'viewer' | 'editor'>('viewer');
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    if (!dialog.current?.open) dialog.current?.showModal();
    let active = true;
    onLoadShares(resourceId)
      .then(res => {
        if (!active) return;
        setShares(res.shares ?? []);
        setLinkAccess(res.link_access ?? null);
      })
      .catch(cause => { if (active) setError(cause instanceof Error ? cause.message : 'Unable to load sharing settings.'); })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [resourceId, onLoadShares]);

  async function addCollaborator(e: FormEvent) {
    e.preventDefault();
    const cleaned = email.trim().toLowerCase();
    if (!cleaned) return;
    setBusy(true);
    setError('');
    try {
      await onUpsertShare(resourceId, cleaned, role);
      const updated = await onLoadShares(resourceId);
      setShares(updated.shares ?? []);
      setEmail('');
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Could not add collaborator.');
    } finally {
      setBusy(false);
    }
  }

  async function removeCollaborator(targetEmail: string) {
    setBusy(true);
    setError('');
    try {
      await onRemoveShare(resourceId, targetEmail);
      setShares(prev => prev.filter(item => item.email !== targetEmail));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Could not remove collaborator.');
    } finally {
      setBusy(false);
    }
  }

  async function updateLink(nextRole: 'viewer' | 'editor' | null) {
    setBusy(true);
    setError('');
    try {
      await onSetLinkAccess(resourceId, nextRole);
      setLinkAccess(nextRole);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Could not update link sharing.');
    } finally {
      setBusy(false);
    }
  }

  return (
    <dialog
      ref={dialog}
      onClose={busy ? undefined : close}
      aria-labelledby="share-modal-title"
      className="card modal w-[min(94vw,34rem)] max-h-[90vh] overflow-auto"
    >
      <div className="flex items-start justify-between gap-4 border-b border-white/10 pb-3">
        <div className="min-w-0">
          <p className="text-xs font-semibold uppercase tracking-wider text-teal-200">Granular Access Control</p>
          <h2 id="share-modal-title" className="truncate text-lg font-semibold text-white">Share “{resourceName}”</h2>
        </div>
        <button type="button" className="nav-button py-1.5 text-xs" disabled={busy} onClick={() => dialog.current?.close()}>
          Close
        </button>
      </div>

      <div className="mt-4 space-y-4">
        {loading ? (
          <div className="skeleton h-16" />
        ) : (
          <>
            <form className="flex flex-wrap gap-2" onSubmit={addCollaborator}>
              <input
                type="email"
                required
                disabled={busy}
                className="field min-w-0 flex-1 text-sm"
                placeholder="teammate@company.com"
                value={email}
                onChange={e => setEmail(e.target.value)}
              />
              <select
                className="field text-sm"
                aria-label="Collaborator role"
                value={role}
                disabled={busy}
                onChange={e => setRole(e.target.value as 'viewer' | 'editor')}
              >
                <option value="viewer">Viewer (read, quiz, export)</option>
                <option value="editor">Editor (+ regenerate, evaluate)</option>
              </select>
              <button type="submit" disabled={busy || !email.trim()} className="primary text-sm">
                Share
              </button>
            </form>

            {error && <p role="alert" className="rounded-xl border border-rose-400/30 bg-rose-500/15 px-3 py-2 text-xs text-rose-200">{error}</p>}

            <div className="space-y-2">
              <p className="text-xs font-semibold uppercase tracking-wider text-slate-400">People with access</p>
              {!shares.length ? (
                <p className="empty py-3 text-xs">Private to you — add a colleague above or enable link access below.</p>
              ) : (
                <div className="space-y-1.5">
                  {shares.map(item => (
                    <div key={item.email} className="surface-row flex items-center justify-between gap-2 py-2">
                      <div className="min-w-0">
                        <p className="truncate text-sm font-medium text-white">{item.email}</p>
                        <p className="text-[11px] uppercase tracking-wider text-teal-200">{item.role}</p>
                      </div>
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => void removeCollaborator(item.email)}
                        className="danger-button py-1 px-2.5 text-xs"
                      >
                        Remove
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>

            <div className="border-t border-white/10 pt-3">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <p className="text-sm font-medium text-white">Signed-in users with link</p>
                  <p className="text-xs text-slate-400">Controls whether signed-in team members with this ID can access it.</p>
                </div>
                <select
                  aria-label="Link sharing access"
                  disabled={busy}
                  className="field py-1.5 text-xs"
                  value={linkAccess ?? 'none'}
                  onChange={e => {
                    const val = e.target.value;
                    void updateLink(val === 'none' ? null : (val as 'viewer' | 'editor'));
                  }}
                >
                  <option value="none">Restricted (Owner &amp; invited only)</option>
                  <option value="viewer">Link: Viewer</option>
                  <option value="editor">Link: Editor</option>
                </select>
              </div>
            </div>
          </>
        )}
      </div>
    </dialog>
  );
}
