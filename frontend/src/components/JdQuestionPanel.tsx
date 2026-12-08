import { memo, useRef, useState } from 'react';
import type { AskInsideResponse, JdQuestionsResponse, Source } from '../api/client';
import { CitationMessage } from './CitationPreview';
import { AskInsideDrawer } from './AskInsideDrawer';

export const JdQuestionPanel = memo(function JdQuestionPanel({
  docId,
  docName,
  onGenerateJd,
  onAskInside,
  onOpenCitation,
}: {
  docId: string;
  docName: string;
  onGenerateJd: (payload: { jd_text: string; difficulty: 'Easy' | 'Medium' | 'Hard' }) => Promise<JdQuestionsResponse>;
  onAskInside: (payload: {
    docId: string;
    context_type: string;
    question_text: string;
    user_follow_up: string;
    model_answer?: string;
  }) => Promise<AskInsideResponse>;
  onOpenCitation: (source: Source) => void;
}) {
  const [jdText, setJdText] = useState('');
  const [difficulty, setDifficulty] = useState<'Easy' | 'Medium' | 'Hard'>('Medium');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState<JdQuestionsResponse | null>(null);
  const [openAnswers, setOpenAnswers] = useState<Record<string, boolean>>({});
  const jdPickerRef = useRef<HTMLInputElement>(null);

  async function handleJdFileUpload(file: File | null) {
    if (!file) return;
    setError('');
    if (file.size > 512 * 1024) {
      setError('JD file is too large (max 512 KB for direct JD paste).');
      return;
    }
    const text = await file.text().catch(() => '');
    if (!text.trim() || text.includes('\u0000')) {
      setError('Please upload a text-based JD (.txt, .md, .csv, .json) or paste the JD text directly.');
      return;
    }
    setJdText(text.slice(0, 20000));
  }

  async function handleGenerate() {
    if (jdText.trim().length < 20) {
      setError('Paste at least a few lines of the Job Description (20+ characters).');
      return;
    }
    setLoading(true);
    setError('');
    try {
      const res = await onGenerateJd({ jd_text: jdText.trim(), difficulty });
      setResult(res);
      setOpenAnswers({});
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Unable to generate JD questions.');
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="space-y-4">
      <section className="card space-y-3">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <p className="text-xs font-semibold uppercase tracking-wider text-amber-200">Target Role Fit &amp; Prep</p>
            <h2 className="text-lg font-semibold text-white">JD (Job Description) Question Engine</h2>
            <p className="text-xs text-slate-300 mt-0.5">
              Compares your pasted or uploaded JD against <strong>{docName}</strong> to highlight matches, surface skill gaps, and build targeted interview questions.
            </p>
          </div>
          <div>
            <input
              ref={jdPickerRef}
              type="file"
              accept=".txt,.md,.csv,.json"
              hidden
              onChange={e => { void handleJdFileUpload(e.target.files?.[0] ?? null); e.target.value = ''; }}
            />
            <button type="button" className="nav-button text-xs py-1.5" onClick={() => jdPickerRef.current?.click()}>
              Upload JD File (.txt/.md)
            </button>
          </div>
        </div>

        <textarea
          rows={5}
          className="field w-full text-sm"
          placeholder="Paste the Job Description (responsibilities, required languages, frameworks, system requirements)…"
          value={jdText}
          onChange={e => setJdText(e.target.value)}
        />

        <div className="flex flex-wrap items-center justify-between gap-3">
          <label className="flex items-center gap-2 text-xs text-slate-300">
            Difficulty
            <select className="field py-1.5 text-xs" value={difficulty} onChange={e => setDifficulty(e.target.value as 'Easy' | 'Medium' | 'Hard')}>
              <option value="Easy">Easy</option>
              <option value="Medium">Medium</option>
              <option value="Hard">Hard</option>
            </select>
          </label>
          <button type="button" className="primary text-sm" disabled={loading || jdText.trim().length < 20} onClick={() => void handleGenerate()}>
            {loading ? 'Mapping JD to Document…' : 'Generate JD Interview Questions'}
          </button>
        </div>

        {error && <p role="alert" className="text-xs text-rose-200">{error}</p>}
      </section>

      {result && (
        <div className="space-y-4">
          <section className="card space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-base font-semibold text-white">{result.role_title}</h3>
              <span className="pill-soft">{result.questions.length} tailored questions</span>
            </div>
            <p className="text-sm text-slate-200">{result.summary}</p>
            <div className="grid gap-3 sm:grid-cols-2">
              <div className="rounded-xl border border-emerald-400/25 bg-emerald-500/10 p-3">
                <p className="text-xs font-semibold uppercase tracking-wider text-emerald-200 mb-1.5">Matched Requirements</p>
                <div className="flex flex-wrap gap-1.5">
                  {result.matched_skills.map((s, i) => (
                    <span key={i} className="rounded-full border border-emerald-300/30 bg-emerald-400/15 px-2.5 py-0.5 text-xs text-emerald-100">{s}</span>
                  ))}
                </div>
              </div>
              <div className="rounded-xl border border-amber-400/25 bg-amber-500/10 p-3">
                <p className="text-xs font-semibold uppercase tracking-wider text-amber-200 mb-1.5">Skill Gaps to Prepare</p>
                <div className="flex flex-wrap gap-1.5">
                  {result.skill_gaps.length ? result.skill_gaps.map((g, i) => (
                    <span key={i} className="rounded-full border border-amber-300/30 bg-amber-400/15 px-2.5 py-0.5 text-xs text-amber-100">{g}</span>
                  )) : <span className="text-xs text-slate-300">Strong alignment across JD criteria.</span>}
                </div>
              </div>
            </div>
          </section>

          <div className="space-y-3">
            {result.questions.map((item, idx) => {
              const showAns = Boolean(openAnswers[item.id]);
              return (
                <article key={item.id} className="card space-y-2.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="tag">Q{idx + 1}</span>
                      <span className="pill-soft">{item.requirement_matched}</span>
                      <span className={`text-[11px] font-semibold px-2 py-0.5 rounded-full border ${
                        item.match_status === 'matched'
                          ? 'border-emerald-300/40 bg-emerald-400/15 text-emerald-200'
                          : item.match_status === 'gap'
                            ? 'border-amber-300/40 bg-amber-400/15 text-amber-200'
                            : 'border-sky-300/40 bg-sky-400/15 text-sky-200'
                      }`}>
                        {item.match_status === 'matched' ? 'Matched' : item.match_status === 'gap' ? 'Gap Probe' : 'Stretch'}
                      </span>
                    </div>
                    <span className="text-xs text-slate-400">{item.difficulty}</span>
                  </div>

                  <p className="text-base font-medium text-white">{item.question}</p>

                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      className="nav-button py-1 px-3 text-xs"
                      onClick={() => setOpenAnswers(prev => ({ ...prev, [item.id]: !prev[item.id] }))}
                    >
                      {showAns ? 'Hide Reference Answer' : 'Show Reference Answer'}
                    </button>
                    {item.citation && (
                      <button type="button" className="cite" onClick={() => onOpenCitation(item.citation!)}>
                        [1] {item.citation.locator_label ?? item.citation.title}
                      </button>
                    )}
                  </div>

                  {showAns && (
                    <div className="rounded-xl border border-white/10 bg-white/[0.04] p-3 text-sm text-slate-200">
                      <CitationMessage
                        content={item.model_answer}
                        sources={item.citation ? [{ ...item.citation, ref: 1 }] : []}
                        open={onOpenCitation}
                      />
                    </div>
                  )}

                  <AskInsideDrawer
                    docId={docId}
                    contextType="JD interview question"
                    questionText={item.question}
                    modelAnswer={item.model_answer}
                    onAskInside={onAskInside}
                    onOpenCitation={onOpenCitation}
                  />
                </article>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
});
