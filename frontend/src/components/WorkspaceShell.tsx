import { useState } from 'react';
import type { ReactNode } from 'react';
import type { AiConfig, Profile, UploadJob } from '../api/client';

export const sections = {
  dashboard: { label: 'Dashboard', icon: 'M4 13h6V4H4v9Zm0 7h6v-5H4v5Zm10 0h6V11h-6v9Zm0-16v5h6V4h-6Z' },
  study: { label: 'Study Studio', icon: 'M12 6.253v13m0-13C10.832 5.477 9.246 5 7.5 5S4.168 5.477 3 6.253v13C4.168 18.477 5.754 18 7.5 18s3.332.477 4.5 1.253m0-13C13.168 5.477 14.754 5 16.5 5c1.747 0 3.332.477 4.5 1.253v13C19.832 18.477 18.247 18 16.5 18c-1.746 0-3.332.477-4.5 1.253' },
  vault: { label: 'Documents & uploads', icon: 'M7 3h7l5 5v13H7V3Zm7 0v5h5M10 13h6M10 17h6' },
  chat: { label: 'AI Tutor Chat', icon: 'M4 5h16v11H9l-5 4V5Z' },
  history: { label: 'History', icon: 'M12 7v5l3 2M4 12a8 8 0 1 0 2.5-5.8M4 4v4h4' },
  settings: { label: 'Settings', icon: 'M12 15a3 3 0 1 0 0-6 3 3 0 0 0 0 6Zm7-3-2-.7a5.9 5.9 0 0 0-.5-1.2l1-1.9-1.4-1.4-1.9 1a5.9 5.9 0 0 0-1.2-.5L12 5h-2l-.7 2.3c-.4.1-.8.3-1.2.5l-1.9-1L4.8 8.2l1 1.9c-.2.4-.4.8-.5 1.2L3 12v2l2.3.7c.1.4.3.8.5 1.2l-1 1.9 1.4 1.4 1.9-1c.4.2.8.4 1.2.5L10 21h2l.7-2.3c.4-.1.8-.3 1.2-.5l1.9 1 1.4-1.4-1-1.9c.2-.4.4-.8.5-1.2L19 14v-2Z' },
} as const;
export type Section = keyof typeof sections;

function Icon({ path }: { path: string }) {
  return <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={path} /></svg>;
}

export function WorkspaceShell({ tab, profile, jobs, aiConfig, demo, signOut, children }: {
  tab: Section; profile: Profile | null; jobs: UploadJob[]; aiConfig?: AiConfig | null; demo: boolean; signOut: () => void; children: ReactNode;
}) {
  const [expanded, setExpanded] = useState(() => window.innerWidth >= 768);
  const activeJobs = jobs.filter(job => ['UPLOADING', 'UPLOADED', 'PROCESSING'].includes(job.status));
  const recent = jobs.filter(job => job.status === 'READY' || job.status === 'FAILED').slice(0, 5);
  const name = profile?.email ?? 'Demo profile';

  return <div className="flex min-h-screen flex-col">
    <header className="glass-bar no-print sticky top-0 z-20">
      <div className="mx-auto flex max-w-screen-xl items-center gap-3 px-4 py-3">
        <button className="nav-button" aria-label="Toggle workspace navigation" aria-expanded={expanded} aria-controls="workspace-nav" onClick={() => setExpanded(!expanded)}>
          <Icon path="M4 7h16M4 12h16M4 17h16" />
        </button>
        <a href="#dashboard" className="group flex items-center gap-2.5 font-semibold tracking-tight">
          <span className="brand-mark transition-transform duration-200 group-hover:scale-105">C</span>
          <span className="hidden bg-gradient-to-r from-white to-teal-200 bg-clip-text text-transparent sm:inline">ContextVault</span>
        </a>
        <nav aria-label="Primary" className="ml-4 hidden items-center gap-1 lg:flex">
          {(['dashboard', 'study', 'vault', 'chat'] as const).map(key => (
            <a key={key} href={`#${key}`} className="top-link" aria-current={tab === key ? 'page' : undefined}>
              {sections[key].label}
            </a>
          ))}
        </nav>
        <div className="ml-auto flex items-center gap-2">
          {aiConfig && (
            <a href="#settings" className="hidden items-center gap-1.5 rounded-full border border-teal-300/25 bg-teal-400/10 px-3 py-1 text-xs font-medium text-teal-100 transition-colors hover:border-teal-300/45 hover:bg-teal-400/20 sm:inline-flex"
               title={`LLM: ${aiConfig.active_llm_provider === 'gemini' ? aiConfig.gemini_model : aiConfig.ollama_llm_model} · Embed: ${aiConfig.embed_model}`}>
              <span className={`h-2 w-2 rounded-full ${aiConfig.active_llm_provider === 'gemini' ? 'bg-cyan-300 shadow-[0_0_8px_#67e8f9]' : 'bg-emerald-300 shadow-[0_0_8px_#6ee7b7]'}`} />
              {aiConfig.active_llm_provider === 'gemini' ? '⚡ Gemini Cloud' : '🔒 Local Ollama'}
            </a>
          )}
          {demo && <span className="status-badge" data-status="PROCESSING" title="Not connected to the backend. Set VITE_USE_MOCK_API=false.">Demo mode</span>}
          <details className="relative">
            <summary aria-label="Upload notifications" className="nav-button relative cursor-pointer list-none">
              <Icon path="M4 17c2-2 2-4 2-7a6 6 0 0 1 12 0c0 3 0 5 2 7H4ZM10 20a2 2 0 0 0 4 0" />
              {(activeJobs.length > 0 || recent.length > 0) && (
                <span className={`absolute -right-1 -top-1 grid h-4 min-w-4 place-items-center rounded-full px-1 text-[10px] font-bold text-slate-950 ${activeJobs.length > 0 ? 'animate-pulse bg-teal-300' : 'bg-violet-400'}`}>
                  {activeJobs.length > 0 ? activeJobs.length : recent.length}
                </span>
              )}
            </summary>
            <section className="glass-pop absolute right-0 mt-3 w-72 space-y-2 p-4">
              <h2 className="font-semibold">Upload activity</h2>
              {activeJobs.length > 0 && (
                <div className="space-y-1.5 border-b border-white/10 pb-2">
                  {activeJobs.slice(0, 3).map(job => (
                    <a key={job.id} href="#vault" className="block rounded-lg bg-teal-500/10 px-2.5 py-1.5 text-xs text-teal-100 hover:bg-teal-500/20"
                       onClick={event => event.currentTarget.closest('details')?.removeAttribute('open')}>
                      <div className="flex justify-between gap-2">
                        <span className="truncate font-medium">{job.name}</span>
                        <span>{job.progress_pct ?? 0}%</span>
                      </div>
                      {job.detail && <p className="mt-0.5 truncate text-teal-200/80">{job.detail}</p>}
                    </a>
                  ))}
                </div>
              )}
              {recent.length ? recent.map(job => (
                <a key={job.id} href="#vault" className="block break-words rounded-lg px-2 py-1 text-sm hover:bg-white/10 hover:text-teal-200"
                   onClick={event => event.currentTarget.closest('details')?.removeAttribute('open')}>
                  {job.name} · <span className="text-xs opacity-80">{job.status.toLowerCase()}</span>
                </a>
              )) : !activeJobs.length && <p className="text-sm text-slate-300">Completed and failed uploads appear here.</p>}
            </section>
          </details>
          <details className="relative">
            <summary aria-label="Account menu" className="nav-button flex cursor-pointer list-none items-center gap-2">
              <span className="grid h-6 w-6 place-items-center rounded-full bg-gradient-to-br from-violet-400/40 to-teal-400/30 text-xs font-bold uppercase">{name[0]}</span>
              <span className="hidden max-w-40 truncate sm:inline">{name}</span>
            </summary>
            <section className="glass-pop absolute right-0 mt-3 w-56 space-y-1 p-2">
              <p className="truncate px-3 py-2 text-xs text-slate-300">{profile ? (profile.is_admin ? 'Administrator' : 'User') : 'Demo workspace'}</p>
              <a href="#settings" className="side-link" onClick={event => event.currentTarget.closest('details')?.removeAttribute('open')}>Settings</a>
              {profile && <button className="side-link w-full text-left text-rose-200 hover:text-rose-100" onClick={signOut}>Sign out</button>}
            </section>
          </details>
        </div>
      </div>
    </header>
    <div className="mx-auto flex w-full max-w-screen-xl flex-1 flex-col gap-5 px-4 py-6 md:flex-row md:items-start">
      <nav hidden={!expanded} id="workspace-nav" aria-label="Workspace" className="card no-print shrink-0 space-y-1 md:sticky md:top-20 md:w-56">
        {(Object.keys(sections) as Section[]).map(key => (
          <a key={key} href={`#${key}`} aria-current={tab === key ? 'page' : undefined} className="side-link"
             onClick={() => { if (window.innerWidth < 768) setExpanded(false); }}>
            <Icon path={sections[key].icon} />{sections[key].label}
          </a>
        ))}
      </nav>
      <main className="min-w-0 flex-1 space-y-5">{children}</main>
    </div>
    <footer className="no-print py-6 text-center text-xs text-slate-400">ContextVault AI · grounded intelligence across your documents &amp; media</footer>
  </div>;
}
