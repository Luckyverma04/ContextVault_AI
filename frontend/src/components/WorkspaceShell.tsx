import { useState } from 'react';
import type { ReactNode } from 'react';
import type { Profile, UploadJob } from '../api/client';

const sections = { dashboard: 'Dashboard', vault: 'Documents & uploads', chat: 'Chat', history: 'History', settings: 'Settings' };

export function WorkspaceShell({ tab, profile, jobs, children }: {
  tab: keyof typeof sections; profile: Profile | null; jobs: UploadJob[]; children: ReactNode;
}) {
  const [expanded, setExpanded] = useState(() => window.innerWidth >= 768);
  const recent = jobs.filter(job => job.status === 'READY' || job.status === 'FAILED').slice(0, 5);
  return <>
    <header className="sticky top-0 z-20 border-b border-white/10 bg-slate-950/80 backdrop-blur-lg">
      <div className="mx-auto flex max-w-screen-xl items-center gap-3 px-4 py-3">
        <button className="nav-button" aria-label="Toggle workspace navigation" aria-expanded={expanded} aria-controls="workspace-nav" onClick={() => setExpanded(!expanded)}>☰</button>
        <a href="#dashboard" className="flex items-center gap-2 font-semibold"><span className="brand-mark">C</span>ContextVault</a>
        <div className="ml-auto flex items-center gap-2">
          <details className="relative">
            <summary aria-label="Upload notifications" className="nav-button cursor-pointer list-none">
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" aria-hidden="true"><path d="M4 17c2-2 2-4 2-7a6 6 0 0 1 12 0c0 3 0 5 2 7H4ZM10 20a2 2 0 0 0 4 0"/></svg>
            </summary>
            <section className="absolute right-0 mt-3 w-60 space-y-2 rounded-xl border border-white/10 bg-slate-900 p-4 shadow-xl">
              <h2 className="font-semibold">Upload notifications</h2>
              {recent.length ? recent.map(job => <a key={job.id} href="#vault" className="block break-words text-sm" onClick={event => event.currentTarget.closest('details')?.removeAttribute('open')}>{job.name} · {job.status.toLowerCase()}</a>) : <p className="text-sm text-slate-300">Completed and failed uploads appear here.</p>}
            </section>
          </details>
          <a className="nav-button max-w-32 truncate sm:max-w-xs" href="#settings">{profile?.email ?? 'Demo profile'}</a>
        </div>
      </div>
    </header>
    <div className="mx-auto flex max-w-screen-xl flex-col gap-5 px-4 py-6 md:flex-row md:items-start">
      <nav hidden={!expanded} id="workspace-nav" aria-label="Workspace" className="card shrink-0 md:sticky md:top-20 md:w-52">
        {Object.entries(sections).map(([key,label]) => <a key={key} href={`#${key}`} aria-current={tab === key ? 'page' : undefined}
          className="block rounded-lg px-3 py-2 text-sm text-slate-300 hover:bg-white/10 aria-[current=page]:bg-teal-300/10 aria-[current=page]:text-teal-200"
          onClick={() => { if (window.innerWidth < 768) setExpanded(false); }}>{label}</a>)}
      </nav>
      <main className="min-w-0 flex-1 space-y-5">{children}</main>
    </div>
  </>;
}
