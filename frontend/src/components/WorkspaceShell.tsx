import { useEffect, useMemo, useRef, useState } from 'react';
import { applyTheme, cancelDismiss, clearDismissTimers, scheduleDismiss } from '../utils/workspaceState';
import { completionChime } from '../utils/chime';
import type { ReactNode } from 'react';
import type { AiConfig, Profile, ServerNotificationItem, StudyDeck, UploadJob, UsageQuotaSummary } from '../api/client';

export const sections = {
  dashboard: { label: 'Dashboard', group: 'Home', icon: 'M4 13h6V4H4v9Zm0 7h6v-5H4v5Zm10 0h6V11h-6v9Zm0-16v5h6V4h-6Z' },
  study: { label: 'Study Studio', group: 'Workspace', icon: 'M12 6.253v13m0-13C10.832 5.477 9.246 5 7.5 5S4.168 5.477 3 6.253v13C4.168 18.477 5.754 18 7.5 18s3.332.477 4.5 1.253m0-13C13.168 5.477 14.754 5 16.5 5c1.747 0 3.332.477 4.5 1.253v13C19.832 18.477 18.247 18 16.5 18c-1.746 0-3.332.477-4.5 1.253' },
  vault: { label: 'Documents & uploads', group: 'Workspace', icon: 'M7 3h7l5 5v13H7V3Zm7 0v5h5M10 13h6M10 17h6' },
  chat: { label: 'AI Tutor Chat', group: 'Workspace', icon: 'M4 5h16v11H9l-5 4V5Z' },
  analytics: { label: 'Telemetry', group: 'Workspace', icon: 'M3 3v18h18M7 16l4-4 4 3 5-6' },
  history: { label: 'History', group: 'Workspace', icon: 'M12 7v5l3 2M4 12a8 8 0 1 0 2.5-5.8M4 4v4h4' },
  settings: { label: 'Settings', group: 'System', icon: 'M12 15a3 3 0 1 0 0-6 3 3 0 0 0 0 6Zm7-3-2-.7a5.9 5.9 0 0 0-.5-1.2l1-1.9-1.4-1.4-1.9 1a5.9 5.9 0 0 0-1.2-.5L12 5h-2l-.7 2.3c-.4.1-.8.3-1.2.5l-1.9-1L4.8 8.2l1 1.9c-.2.4-.4.8-.5 1.2L3 12v2l2.3.7c.1.4.3.8.5 1.2l-1 1.9 1.4 1.4 1.9-1c.4.2.8.4 1.2.5L10 21h2l.7-2.3c.4-.1.8-.3 1.2-.5l1.9 1 1.4-1.4-1-1.9c.2-.4.4-.8.5-1.2L19 14v-2Z' },
} as const;
export type Section = keyof typeof sections;

type ThemeMode = 'sunrise' | 'sunset';

type NotificationItem = {
  id: string;
  title: string;
  detail: string;
  tone: 'info' | 'success' | 'danger' | 'warn';
  href: string;
  badge?: string;
};

const THEME_STORAGE_KEY = 'contextvault.theme';
const SIDEBAR_STORAGE_KEY = 'contextvault.sidebarCollapsed';
const IGNORE_DELAY_MS = 5000;

function Icon({ path, size = 18 }: { path: string; size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" className="shrink-0" aria-hidden="true">
      <path d={path} />
    </svg>
  );
}

function readStoredTheme(): ThemeMode {
  try {
    return localStorage.getItem(THEME_STORAGE_KEY) === 'sunrise' ? 'sunrise' : 'sunset';
  } catch {
    return 'sunset';
  }
}

function readStoredCollapsed(): boolean {
  try {
    return localStorage.getItem(SIDEBAR_STORAGE_KEY) === 'true';
  } catch {
    return false;
  }
}

export function WorkspaceShell({
  tab,
  profile,
  jobs,
  studyDecks = [],
  serverNotifications = [],
  usageQuota,
  aiConfig,
  demo,
  signOut,
  onOpenCreateDeck,
  onOpenAdminKey,
  onOpenSearch,
  children,
}: {
  tab: Section;
  profile: Profile | null;
  jobs: UploadJob[];
  studyDecks?: StudyDeck[];
  serverNotifications?: ServerNotificationItem[];
  usageQuota?: UsageQuotaSummary | null;
  aiConfig?: AiConfig | null;
  demo: boolean;
  signOut: () => void;
  onOpenCreateDeck?: () => void;
  onOpenAdminKey?: () => void;
  onOpenSearch?: () => void;
  children: ReactNode;
}) {
  const [theme, setTheme] = useState<ThemeMode>(readStoredTheme);
  const [collapsed, setCollapsed] = useState<boolean>(readStoredCollapsed);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [soundOn, setSoundOn] = useState(() => completionChime.isEnabled());

  const [dismissedIds, setDismissedIds] = useState<string[]>([]);
  const [ignoring, setIgnoring] = useState<Record<string, number>>({});
  const [nowMs, setNowMs] = useState(() => Date.now());
  const timersRef = useRef<Map<string, number>>(new Map());

  const isAdmin = Boolean(profile?.role === 'ADMIN' || profile?.is_admin || demo);
  const roleLabel = profile ? (isAdmin ? 'ADMIN' : 'MEMBER') : 'DEMO ADMIN';
  const displayName = profile?.email ?? 'Demo workspace';

  useEffect(() => {
    applyTheme(theme, document.documentElement, localStorage);
    try {
      localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // ignore storage errors
    }
  }, [theme]);

  useEffect(() => {
    try {
      localStorage.setItem(SIDEBAR_STORAGE_KEY, String(collapsed));
    } catch {
      // ignore storage errors
    }
  }, [collapsed]);

  useEffect(() => {
    const activeTimers = timersRef.current;
    return () => {
      clearDismissTimers(activeTimers);
    };
  }, []);

  const hasCountdown = Object.keys(ignoring).length > 0;
  useEffect(() => {
    if (!hasCountdown) return;
    setNowMs(Date.now());
    const interval = window.setInterval(() => setNowMs(Date.now()), 250);
    return () => window.clearInterval(interval);
  }, [hasCountdown]);

  const rawNotifications = useMemo<NotificationItem[]>(() => {
    const items: NotificationItem[] = [];
    const seenIds = new Set<string>();
    for (const notice of serverNotifications) {
      if (seenIds.has(notice.id)) continue;
      seenIds.add(notice.id);
      items.push({
        id: notice.id,
        title: notice.title,
        detail: notice.detail,
        tone: notice.tone,
        href: notice.kind === 'upload_ready' ? '#study' : notice.kind.startsWith('limit_') ? '#analytics' : '#vault',
        badge: notice.badge,
      });
    }
    for (const job of jobs.slice(0, 8)) {
      if (['UPLOADING', 'UPLOADED', 'PROCESSING'].includes(job.status)) {
        const id = `job-active-${job.id}`;
        if (seenIds.has(id)) continue;
        seenIds.add(id);
        items.push({
          id,
          title: job.name,
          detail: job.detail || `Processing (${job.progress_pct ?? 0}%)`,
          tone: 'info',
          href: '#vault',
          badge: `${job.progress_pct ?? 0}%`,
        });
      } else if (job.status === 'READY') {
        const id = `job-ready-${job.id}`;
        if (seenIds.has(id)) continue;
        seenIds.add(id);
        items.push({
          id,
          title: job.name,
          detail: 'Indexed & Study Kit ready for quiz and viva',
          tone: 'success',
          href: '#study',
          badge: 'Ready',
        });
      } else if (job.status === 'FAILED') {
        const id = `job-fail-${job.id}`;
        if (seenIds.has(id)) continue;
        seenIds.add(id);
        items.push({
          id,
          title: job.name,
          detail: job.error_message || 'Processing failed. Review upload details.',
          tone: 'danger',
          href: '#vault',
          badge: 'Failed',
        });
      }
    }
    if (aiConfig && !aiConfig.cloud_configured) {
      items.push({
        id: 'system-cloud-missing',
        title: 'Turbo Cloud Engine paused',
        detail: isAdmin
          ? 'Configure a Cloud AI API key in Admin API Key Manager.'
          : 'Workspace is running on Local Vault Engine until an Admin adds a key.',
        tone: 'warn',
        href: '#settings',
        badge: 'Alert',
      });
    }
    return items;
  }, [jobs, serverNotifications, aiConfig, isAdmin]);

  const notifications = useMemo(
    () => rawNotifications.filter(item => !dismissedIds.includes(item.id)),
    [rawNotifications, dismissedIds],
  );

  function startIgnore(id: string) {
    if (timersRef.current.has(id)) return;
    const deadline = Date.now() + IGNORE_DELAY_MS;
    const timeoutId = scheduleDismiss(() => {
      timersRef.current.delete(id);
      setIgnoring(prev => {
        const next = { ...prev };
        delete next[id];
        return next;
      });
      setDismissedIds(prev => (prev.includes(id) ? prev : [...prev, id]));
    });
    timersRef.current.set(id, timeoutId);
    setIgnoring(prev => ({ ...prev, [id]: deadline }));
  }

  function revokeIgnore(id: string) {
    const timerId = timersRef.current.get(id);
    if (timerId !== undefined) {
      cancelDismiss(timerId);
      timersRef.current.delete(id);
    }
    setIgnoring(prev => {
      const next = { ...prev };
      delete next[id];
      return next;
    });
  }

  const sidebarItems: Array<{ key: Section; group: string }> = [
    { key: 'dashboard', group: 'Home' },
    { key: 'study', group: 'Workspace' },
    { key: 'vault', group: 'Workspace' },
    { key: 'chat', group: 'Workspace' },
    { key: 'analytics', group: 'Workspace' },
    { key: 'history', group: 'Workspace' },
    { key: 'settings', group: 'System' },
  ];

  const groups = ['Home', 'Workspace', 'System'] as const;

  return (
    <div className="flex min-h-screen flex-col md:flex-row">
      {mobileOpen && (
        <div
          className="no-print fixed inset-0 z-30 bg-slate-950/60 backdrop-blur-sm md:hidden"
          aria-hidden="true"
          onClick={() => setMobileOpen(false)}
        />
      )}

      {/* Single Collapsible Left Sidebar */}
      <aside
        id="workspace-nav"
        aria-label="Workspace navigation"
        className={`glass-sidebar no-print fixed inset-y-0 left-0 z-40 flex flex-col transition-all duration-200 md:sticky md:top-0 md:h-screen md:shrink-0 ${
          mobileOpen ? 'translate-x-0 w-[252px]' : '-translate-x-full md:translate-x-0'
        } ${collapsed ? 'md:w-[72px]' : 'md:w-[252px]'}`}
      >
        {/* Sidebar Brand Header + Collapse/Expand Pill */}
        <div className={`flex h-16 items-center border-b border-white/10 px-3.5 ${collapsed ? 'justify-center md:px-2' : 'justify-between'}`}>
          <a href="#dashboard" className="group flex min-w-0 items-center gap-2.5 font-semibold tracking-tight" onClick={() => setMobileOpen(false)}>
            <span className="brand-mark transition-transform duration-200 group-hover:scale-105">C</span>
            <div className={`min-w-0 ${collapsed ? 'md:hidden' : ''}`}>
              <span className="block truncate text-sm font-bold text-white">ContextVault AI</span>
              <span className="block truncate text-[10px] font-medium uppercase tracking-wider text-teal-200">Study &amp; Prep Engine</span>
            </div>
          </a>

          <button
            type="button"
            aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            onClick={() => setCollapsed(prev => !prev)}
            className="hidden h-7 w-7 items-center justify-center rounded-full border border-white/15 bg-white/[0.06] text-slate-200 transition hover:border-teal-300/40 hover:bg-teal-400/15 md:inline-flex"
          >
            <Icon
              size={14}
              path={collapsed ? 'M13 17l5-5-5-5M6 17l5-5-5-5' : 'M11 17l-5-5 5-5M18 17l-5-5 5-5'}
            />
          </button>

          <button
            type="button"
            aria-label="Close navigation drawer"
            onClick={() => setMobileOpen(false)}
            className="nav-button py-1.5 text-xs md:hidden"
          >
            Close
          </button>
        </div>

        {/* Grouped Navigation Links */}
        <div className="flex-1 space-y-5 overflow-y-auto px-2.5 py-4">
          {groups.map(groupName => {
            const items = sidebarItems.filter(item => item.group === groupName);
            return (
              <div key={groupName} className="space-y-1">
                <p className={`px-3 text-[10px] font-semibold uppercase tracking-widest text-slate-400 ${collapsed ? 'md:sr-only' : ''}`}>
                  {groupName}
                </p>
                {items.map(({ key }) => (
                  <a
                    key={key}
                    href={`#${key}`}
                    aria-current={tab === key ? 'page' : undefined}
                    onClick={() => setMobileOpen(false)}
                    className={`side-link group ${collapsed ? 'md:justify-center md:px-2' : ''}`}
                  >
                    <Icon path={sections[key].icon} />
                    <span className={`truncate ${collapsed ? 'md:hidden' : ''}`}>{sections[key].label}</span>
                    {collapsed && (
                      <span className="glass-pop pointer-events-none fixed left-[78px] hidden whitespace-nowrap px-2.5 py-1 text-xs font-medium text-white opacity-0 shadow-xl transition-opacity group-hover:opacity-100 md:block">
                        {sections[key].label}
                      </span>
                    )}
                  </a>
                ))}

                {groupName === 'Workspace' && onOpenCreateDeck && (
                  <button
                    type="button"
                    onClick={() => {
                      setMobileOpen(false);
                      onOpenCreateDeck();
                    }}
                    className={`side-link group w-full text-left ${collapsed ? 'md:justify-center md:px-2' : 'justify-between'}`}
                  >
                    <span className="flex min-w-0 items-center gap-3">
                      <Icon path="M12 5v14M5 12h14" />
                      <span className={`truncate ${collapsed ? 'md:hidden' : ''}`}>Subject Decks</span>
                    </span>
                    {!collapsed && studyDecks.length > 0 && (
                      <span className="rounded-full border border-violet-300/35 bg-violet-400/15 px-1.5 py-0.5 text-[10px] font-semibold text-violet-200">
                        {studyDecks.length}
                      </span>
                    )}
                    {collapsed && (
                      <span className="glass-pop pointer-events-none fixed left-[78px] hidden whitespace-nowrap px-2.5 py-1 text-xs font-medium text-white opacity-0 shadow-xl transition-opacity group-hover:opacity-100 md:block">
                        Subject Decks ({studyDecks.length})
                      </span>
                    )}
                  </button>
                )}

                {groupName === 'System' && isAdmin && onOpenAdminKey && (
                  <button
                    type="button"
                    onClick={() => {
                      setMobileOpen(false);
                      onOpenAdminKey();
                    }}
                    className={`side-link group w-full text-left ${collapsed ? 'md:justify-center md:px-2' : ''}`}
                  >
                    <Icon path="M21 2l-2 2m-7.61 7.61a5.5 5.5 0 1 1-7.778 7.778 5.5 5.5 0 0 1 7.777-7.777Zm0 0L15.5 7.5m0 0 3 3L22 7l-3-3m-3.5 3.5L19 4" />
                    <span className={`truncate ${collapsed ? 'md:hidden' : ''}`}>Admin API Key</span>
                    {collapsed && (
                      <span className="glass-pop pointer-events-none fixed left-[78px] hidden whitespace-nowrap px-2.5 py-1 text-xs font-medium text-white opacity-0 shadow-xl transition-opacity group-hover:opacity-100 md:block">
                        Admin API Key Manager
                      </span>
                    )}
                  </button>
                )}
              </div>
            );
          })}
        </div>

        {/* User Profile, Quota Meter & Logout Footer */}
        <div className="border-t border-white/10 p-3 space-y-2">
          {!isAdmin && usageQuota && !usageQuota.unlimited && usageQuota.limit > 0 && !collapsed && (
            <div className="rounded-xl border border-white/10 bg-white/[0.04] px-2.5 py-2 text-[11px]">
              <div className="flex items-center justify-between font-medium text-slate-200">
                <span>Daily runs</span>
                <span>{usageQuota.used ?? 0}/{usageQuota.limit}</span>
              </div>
              {usageQuota.next_free && (
                <p className="mt-0.5 text-[10px] text-slate-400">Next frees at {usageQuota.next_free}</p>
              )}
            </div>
          )}
          <div className={`flex items-center gap-2.5 ${collapsed ? 'md:flex-col' : ''}`}>
            <span className="grid h-8 w-8 shrink-0 place-items-center rounded-full border border-teal-300/30 bg-gradient-to-br from-amber-400/30 to-teal-400/25 text-xs font-bold uppercase text-white">
              {displayName[0]}
            </span>
            <div className={`min-w-0 flex-1 ${collapsed ? 'md:hidden' : ''}`}>
              <p className="truncate text-xs font-semibold text-white">{displayName}</p>
              <p className="text-[10px] font-semibold uppercase tracking-wider text-amber-200">{roleLabel}</p>
            </div>
            {profile && (
              <button
                type="button"
                title="Sign out"
                aria-label="Sign out"
                onClick={signOut}
                className="nav-button p-2 text-xs text-rose-200 hover:border-rose-300/40"
              >
                <Icon size={15} path="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4M16 17l5-5-5-5M21 12H9" />
              </button>
            )}
          </div>
        </div>
      </aside>

      {/* Main Content Column + Sticky Utility Top Header (no duplicate navbar) */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="glass-bar no-print sticky top-0 z-20">
          <div className="mx-auto flex max-w-screen-xl items-center gap-3 px-4 py-3">
            <button
              type="button"
              className="nav-button md:hidden"
              aria-label="Open navigation menu"
              aria-expanded={mobileOpen}
              aria-controls="workspace-nav"
              onClick={() => setMobileOpen(true)}
            >
              <Icon path="M4 7h16M4 12h16M4 17h16" />
            </button>

            <div className="flex min-w-0 items-center gap-2">
              <span className="text-sm font-semibold text-white truncate">{sections[tab].label}</span>
              {demo && (
                <span className="status-badge" data-status="PROCESSING" title="Offline browser demo storage active">
                  Demo mode
                </span>
              )}
            </div>

            <div className="ml-auto flex items-center gap-2">
              {onOpenSearch && (
                <button
                  type="button"
                  onClick={onOpenSearch}
                  aria-label="Quick command search (Ctrl+K)"
                  title="Search documents, decks & pages (Ctrl+K)"
                  className="nav-button py-1.5 text-xs text-slate-300"
                >
                  <Icon size={14} path="M11 18a7 7 0 1 0 0-14 7 7 0 0 0 0 14ZM20 20l-3.5-3.5" />
                  <span className="hidden md:inline">Search</span>
                  <span className="hidden rounded border border-white/15 bg-white/[0.06] px-1.5 py-0.5 text-[10px] font-mono lg:inline">Ctrl+K</span>
                </button>
              )}

              <button
                type="button"
                aria-pressed={soundOn}
                title={soundOn ? 'Completion chime enabled' : 'Completion chime muted'}
                onClick={() => {
                  const next = !soundOn;
                  completionChime.setEnabled(next);
                  setSoundOn(next);
                  if (next) completionChime.play();
                }}
                className="nav-button py-1.5 text-xs"
              >
                <Icon
                  size={14}
                  path={
                    soundOn
                      ? 'M11 5 6 9H2v6h4l5 4V5Zm4.5 3.5a5 5 0 0 1 0 7m3-9.5a9 9 0 0 1 0 12'
                      : 'M11 5 6 9H2v6h4l5 4V5Zm11 4-6 6m0-6 6 6'
                  }
                />
                <span className="sr-only">{soundOn ? 'Mute chime' : 'Unmute chime'}</span>
              </button>

              {aiConfig && (
                <a
                  href="#settings"
                  className="hidden items-center gap-1.5 rounded-full border border-teal-300/25 bg-teal-400/10 px-3 py-1.5 text-xs font-medium text-teal-100 transition-colors hover:border-teal-300/45 hover:bg-teal-400/20 sm:inline-flex"
                  title={`${aiConfig.active_engine === 'cloud' ? aiConfig.cloud_engine_label : aiConfig.local_engine_label} · ${aiConfig.retrieval_label}`}
                >
                  <span
                    className={`h-2 w-2 rounded-full ${
                      aiConfig.active_engine === 'cloud'
                        ? 'bg-cyan-300 shadow-[0_0_8px_#67e8f9]'
                        : 'bg-amber-300 shadow-[0_0_8px_#fcd34d]'
                    }`}
                  />
                  {aiConfig.active_engine === 'cloud' ? '⚡ Turbo Cloud' : '🔒 Local Vault'}
                </a>
              )}

              {isAdmin && onOpenAdminKey && (
                <button
                  type="button"
                  onClick={onOpenAdminKey}
                  className="nav-button hidden py-1.5 text-xs sm:inline-flex"
                  title="Manage Cloud AI API Key"
                >
                  <Icon size={14} path="M21 2l-2 2m-7.61 7.61a5.5 5.5 0 1 1-7.778 7.778 5.5 5.5 0 0 1 7.777-7.777Zm0 0L15.5 7.5m0 0 3 3L22 7l-3-3m-3.5 3.5L19 4" />
                  <span>API Key</span>
                </button>
              )}

              {/* Sunrise / Sunset Theme Switcher */}
              <button
                type="button"
                aria-label={theme === 'sunrise' ? 'Switch to Sunset dark mode' : 'Switch to Sunrise light mode'}
                title={theme === 'sunrise' ? 'Sunrise Mode (Light) — Click for Sunset Dark' : 'Sunset Mode (Dark) — Click for Sunrise Light'}
                onClick={() => setTheme(prev => (prev === 'sunrise' ? 'sunset' : 'sunrise'))}
                className="nav-button py-1.5 text-xs font-semibold"
              >
                {theme === 'sunrise' ? (
                  <>
                    <Icon size={15} path="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41M12 17a5 5 0 1 0 0-10 5 5 0 0 0 0 10Z" />
                    <span className="hidden sm:inline">Sunrise</span>
                  </>
                ) : (
                  <>
                    <Icon size={15} path="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79Z" />
                    <span className="hidden sm:inline">Sunset</span>
                  </>
                )}
              </button>

              {/* Notifications Bell with 5-Second Ignore -> Revoke Timer */}
              <details className="relative">
                <summary aria-label="Notifications" className="nav-button relative cursor-pointer list-none py-1.5">
                  <Icon size={16} path="M4 17c2-2 2-4 2-7a6 6 0 0 1 12 0c0 3 0 5 2 7H4ZM10 20a2 2 0 0 0 4 0" />
                  {notifications.length > 0 && (
                    <span className="absolute -right-1 -top-1 grid h-4 min-w-4 place-items-center rounded-full bg-amber-400 px-1 text-[10px] font-bold text-slate-950">
                      {notifications.length}
                    </span>
                  )}
                </summary>
                <section className="glass-pop absolute right-0 z-30 mt-3 w-80 space-y-2.5 p-4">
                  <div className="flex items-center justify-between">
                    <h2 className="text-sm font-semibold text-white">Notifications</h2>
                    {notifications.length > 0 && (
                      <span className="text-[11px] text-slate-400">{notifications.length} active</span>
                    )}
                  </div>

                  {!notifications.length ? (
                    <p className="py-2 text-xs text-slate-300">All caught up — upload updates, study kits, and system alerts appear here.</p>
                  ) : (
                    <div className="max-h-80 space-y-2 overflow-y-auto pr-0.5">
                      {notifications.map(item => {
                        const deadline = ignoring[item.id];
                        const isIgnoring = typeof deadline === 'number';
                        const secondsLeft = isIgnoring ? Math.max(1, Math.ceil((deadline - nowMs) / 1000)) : 0;

                        return (
                          <div
                            key={item.id}
                            className={`relative overflow-hidden rounded-xl border p-2.5 transition ${
                              isIgnoring
                                ? 'border-amber-300/35 bg-amber-400/10 opacity-85'
                                : 'border-white/10 bg-white/[0.04]'
                            }`}
                          >
                            <div className="flex items-start justify-between gap-2">
                              <a
                                href={item.href}
                                onClick={event => event.currentTarget.closest('details')?.removeAttribute('open')}
                                className="min-w-0 flex-1"
                              >
                                <p className="truncate text-xs font-semibold text-white">{item.title}</p>
                                <p className="mt-0.5 text-[11px] text-slate-300">{item.detail}</p>
                              </a>

                              {isIgnoring ? (
                                <button
                                  type="button"
                                  onClick={() => revokeIgnore(item.id)}
                                  className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-amber-300/45 bg-amber-400/20 px-2 py-1 text-[11px] font-semibold text-amber-100 hover:bg-amber-400/30"
                                >
                                  <Icon size={12} path="M3 7v6h6M21 17a9 9 0 0 0-9-9 9 9 0 0 0-6 2.3L3 13" />
                                  Revoke
                                </button>
                              ) : (
                                <button
                                  type="button"
                                  onClick={() => startIgnore(item.id)}
                                  className="shrink-0 rounded-lg border border-white/15 bg-white/[0.05] px-2 py-1 text-[11px] font-medium text-slate-300 hover:border-white/30 hover:text-white"
                                >
                                  Ignore
                                </button>
                              )}
                            </div>

                            <div className="mt-1.5 flex items-center justify-between text-[10px]">
                              {isIgnoring ? (
                                <span className="font-semibold text-amber-200">Ignored · {secondsLeft}s</span>
                              ) : (
                                <span className="text-slate-400">{item.badge ?? 'Update'}</span>
                              )}
                            </div>

                            {isIgnoring && (
                              <div className="mt-1.5 h-1 w-full overflow-hidden rounded-full bg-white/10">
                                <div className="notif-countdown-bar h-full bg-gradient-to-r from-amber-300 to-teal-300" />
                              </div>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  )}
                </section>
              </details>
            </div>
          </div>
        </header>

        <main className="mx-auto w-full max-w-screen-xl flex-1 space-y-5 px-4 py-6">{children}</main>
        <footer className="no-print py-6 text-center text-xs text-slate-400">
          ContextVault AI · grounded intelligence across your documents &amp; media
        </footer>
      </div>
    </div>
  );
}
