import { memo, useState } from 'react';
import type { FormEvent } from 'react';
import type { AskInsideResponse, Source } from '../api/client';
import { CitationMessage } from './CitationPreview';

type ThreadEntry = {
  followUp: string;
  answer: string;
  citations: Source[];
};

export const AskInsideDrawer = memo(function AskInsideDrawer({
  docId,
  contextType,
  questionText,
  modelAnswer = '',
  userAnswer = '',
  onAskInside,
  onOpenCitation,
}: {
  docId: string;
  contextType: string;
  questionText: string;
  modelAnswer?: string;
  userAnswer?: string;
  onAskInside: (payload: {
    docId: string;
    context_type: string;
    question_text: string;
    user_follow_up: string;
    model_answer?: string;
    user_answer?: string;
  }) => Promise<AskInsideResponse>;
  onOpenCitation: (source: Source) => void;
}) {
  const [open, setOpen] = useState(false);
  const [input, setInput] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [thread, setThread] = useState<ThreadEntry[]>([]);
  const [suggestions, setSuggestions] = useState<string[]>([
    'Explain this simpler',
    'Give a concrete example',
    'Ask a harder follow-up',
  ]);

  async function submitPrompt(text: string) {
    const clean = text.trim();
    if (!clean || busy) return;
    setOpen(true);
    setBusy(true);
    setError('');
    try {
      const res = await onAskInside({
        docId,
        context_type: contextType,
        question_text: questionText,
        user_follow_up: clean,
        model_answer: modelAnswer,
        user_answer: userAnswer,
      });
      setThread(prev => [...prev, { followUp: clean, answer: res.answer, citations: res.citations ?? [] }]);
      if (res.suggested_follow_ups?.length) setSuggestions(res.suggested_follow_ups);
      setInput('');
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Unable to answer cross-question right now.');
    } finally {
      setBusy(false);
    }
  }

  function onSubmit(e: FormEvent) {
    e.preventDefault();
    void submitPrompt(input);
  }

  return (
    <div className="mt-2.5 border-t border-white/10 pt-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <button
          type="button"
          className="nav-button py-1 px-2.5 text-xs"
          onClick={() => setOpen(prev => !prev)}
        >
          {open ? 'Hide Ask Inside' : `Ask Inside Question${thread.length ? ` (${thread.length})` : ''}`}
        </button>
        {open && (
          <div className="flex flex-wrap gap-1.5">
            {suggestions.slice(0, 3).map(chip => (
              <button
                key={chip}
                type="button"
                disabled={busy}
                onClick={() => void submitPrompt(chip)}
                className="rounded-lg border border-teal-300/25 bg-teal-400/10 px-2 py-0.5 text-[11px] text-teal-100 hover:bg-teal-400/20 disabled:opacity-50"
              >
                {chip}
              </button>
            ))}
          </div>
        )}
      </div>

      {open && (
        <div className="mt-2.5 space-y-2 rounded-xl border border-white/10 bg-black/20 p-3">
          {thread.map((item, idx) => (
            <div key={idx} className="space-y-1 border-b border-white/10 pb-2 last:border-b-0 last:pb-0 text-xs">
              <p className="font-medium text-teal-200">You: {item.followUp}</p>
              <div className="text-slate-100 leading-relaxed">
                <CitationMessage content={item.answer} sources={item.citations} open={onOpenCitation} />
              </div>
            </div>
          ))}

          {error && (
            <p role="alert" className="text-xs text-rose-200">{error}</p>
          )}

          <form className="flex flex-wrap gap-2" onSubmit={onSubmit}>
            <input
              className="field min-w-0 flex-1 py-1.5 text-xs"
              placeholder="Ask a cross-question about this card (why, simpler, code/architecture example)…"
              value={input}
              disabled={busy}
              onChange={e => setInput(e.target.value)}
            />
            <button type="submit" className="primary py-1.5 px-3 text-xs" disabled={busy || !input.trim()}>
              {busy ? 'Thinking…' : 'Ask'}
            </button>
          </form>
        </div>
      )}
    </div>
  );
});
