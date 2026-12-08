import { memo, useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import type {
  AskInsideResponse,
  AudioInterviewStartResponse,
  AudioInterviewTurnResponse,
  DocumentTechProfile,
  Source,
  StudyLanguage,
} from '../api/client';
import { CitationMessage } from './CitationPreview';
import { AskInsideDrawer } from './AskInsideDrawer';

type InterviewTurnRecord = {
  question: string;
  focus_tag: string;
  answer: string;
  evaluation: AudioInterviewTurnResponse;
};

type SpeechRecognitionCtor = new () => {
  lang: string;
  interimResults: boolean;
  continuous: boolean;
  onresult: ((ev: { results: ArrayLike<ArrayLike<{ transcript: string }>> }) => void) | null;
  onerror: ((ev: { error?: string }) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
};

export const AudioInterviewPanel = memo(function AudioInterviewPanel({
  docId,
  language,
  onLoadTechProfile,
  onStartInterview,
  onSubmitTurn,
  onTranscribeAudio,
  onAskInside,
  onOpenCitation,
}: {
  docId: string;
  language: StudyLanguage;
  onLoadTechProfile: (docId: string) => Promise<DocumentTechProfile>;
  onStartInterview: (payload: {
    tech_tags: string[];
    role_focus?: string;
    difficulty: 'Easy' | 'Medium' | 'Hard';
  }) => Promise<AudioInterviewStartResponse>;
  onSubmitTurn: (payload: {
    question: string;
    expected_points: string[];
    user_answer: string;
    tech_tags: string[];
    history: Array<{ question: string; answer: string }>;
    difficulty: 'Easy' | 'Medium' | 'Hard';
  }) => Promise<AudioInterviewTurnResponse>;
  onTranscribeAudio?: (blob: Blob) => Promise<{ text: string; engine: string }>;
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
  const [profile, setProfile] = useState<DocumentTechProfile | null>(null);
  const [selectedTags, setSelectedTags] = useState<string[]>([]);
  const [customTag, setCustomTag] = useState('');
  const [roleFocus, setRoleFocus] = useState('');
  const [difficulty, setDifficulty] = useState<'Easy' | 'Medium' | 'Hard'>('Medium');

  const [sessionQuestion, setSessionQuestion] = useState<string | null>(null);
  const [focusTag, setFocusTag] = useState('');
  const [expectedPoints, setExpectedPoints] = useState<string[]>([]);
  const [interviewerNote, setInterviewerNote] = useState('');
  const [activeCitation, setActiveCitation] = useState<Source | null>(null);
  const [turns, setTurns] = useState<InterviewTurnRecord[]>([]);
  const [answerDraft, setAnswerDraft] = useState('');

  const [starting, setStarting] = useState(false);
  const [grading, setGrading] = useState(false);
  const [listening, setListening] = useState(false);
  const [recordingBlob, setRecordingBlob] = useState(false);
  const [ttsMuted, setTtsMuted] = useState(false);
  const [ttsRate, setTtsRate] = useState(1.0);
  const [voices, setVoices] = useState<SpeechSynthesisVoice[]>([]);
  const [selectedVoiceURI, setSelectedVoiceURI] = useState('');
  const [error, setError] = useState('');

  const recognitionRef = useRef<InstanceType<SpeechRecognitionCtor> | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);

  useEffect(() => {
    let active = true;
    setProfile(null);
    setSessionQuestion(null);
    setTurns([]);
    setError('');
    onLoadTechProfile(docId)
      .then(res => {
        if (!active) return;
        setProfile(res);
        setSelectedTags(res.suggested_tags.length ? res.suggested_tags : ['Architecture', 'Problem Solving']);
      })
      .catch(() => undefined);
    return () => { active = false; };
  }, [docId, onLoadTechProfile]);

  useEffect(() => {
    if (typeof window === 'undefined' || !('speechSynthesis' in window)) return;
    const loadVoices = () => {
      const list = window.speechSynthesis.getVoices();
      setVoices(list);
      if (list.length && !selectedVoiceURI) {
        const preferred = list.find(v => /en|hi/i.test(v.lang)) ?? list[0];
        if (preferred) setSelectedVoiceURI(preferred.voiceURI);
      }
    };
    loadVoices();
    window.speechSynthesis.addEventListener?.('voiceschanged', loadVoices);
    return () => {
      window.speechSynthesis.cancel();
      window.speechSynthesis.removeEventListener?.('voiceschanged', loadVoices);
    };
  }, [selectedVoiceURI]);

  function speakText(text: string) {
    if (ttsMuted || typeof window === 'undefined' || !('speechSynthesis' in window) || !text.trim()) return;
    try {
      window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(text);
      utter.rate = ttsRate;
      const match = voices.find(v => v.voiceURI === selectedVoiceURI);
      if (match) utter.voice = match;
      utter.lang = language === 'hindi' ? 'hi-IN' : 'en-US';
      window.speechSynthesis.speak(utter);
    } catch {
      // Ignore browser TTS unavailability.
    }
  }

  function stopSpeaking() {
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      window.speechSynthesis.cancel();
    }
  }

  function toggleTag(tag: string) {
    setSelectedTags(prev => prev.includes(tag) ? prev.filter(t => t !== tag) : [...prev, tag]);
  }

  function addCustomTag(e: FormEvent) {
    e.preventDefault();
    const clean = customTag.trim();
    if (!clean) return;
    if (!selectedTags.includes(clean)) setSelectedTags(prev => [...prev, clean]);
    setCustomTag('');
  }

  async function handleStart() {
    setStarting(true);
    setError('');
    setTurns([]);
    setAnswerDraft('');
    try {
      const res = await onStartInterview({
        tech_tags: selectedTags,
        role_focus: roleFocus.trim() || undefined,
        difficulty,
      });
      setSessionQuestion(res.question);
      setFocusTag(res.focus_tag);
      setExpectedPoints(res.expected_points ?? []);
      setInterviewerNote(res.interviewer_note);
      setActiveCitation(res.citation ?? null);
      speakText(res.question);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Unable to start AI Audio Interview.');
    } finally {
      setStarting(false);
    }
  }

  function startBrowserVoiceCapture() {
    const win = window as unknown as {
      SpeechRecognition?: SpeechRecognitionCtor;
      webkitSpeechRecognition?: SpeechRecognitionCtor;
    };
    const Ctor = win.SpeechRecognition || win.webkitSpeechRecognition;
    if (!Ctor) {
      void toggleAudioRecorder();
      return;
    }
    if (listening && recognitionRef.current) {
      recognitionRef.current.stop();
      setListening(false);
      return;
    }
    try {
      const rec = new Ctor();
      rec.lang = language === 'hindi' ? 'hi-IN' : 'en-US';
      rec.interimResults = false;
      rec.continuous = true;
      rec.onresult = ev => {
        let spoken = '';
        for (let i = 0; i < ev.results.length; i += 1) {
          spoken += `${ev.results[i][0]?.transcript ?? ''} `;
        }
        if (spoken.trim()) setAnswerDraft(spoken.trim());
      };
      rec.onerror = () => setListening(false);
      rec.onend = () => setListening(false);
      recognitionRef.current = rec;
      rec.start();
      setListening(true);
      setError('');
    } catch {
      void toggleAudioRecorder();
    }
  }

  async function toggleAudioRecorder() {
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
      setError('Microphone capture is not supported in this browser; type your answer below.');
      return;
    }
    if (recordingBlob && mediaRecorderRef.current) {
      mediaRecorderRef.current.stop();
      setRecordingBlob(false);
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = new MediaRecorder(stream);
      chunksRef.current = [];
      recorder.ondataavailable = e => {
        if (e.data.size > 0) chunksRef.current.push(e.data);
      };
      recorder.onstop = async () => {
        stream.getTracks().forEach(t => t.stop());
        const blob = new Blob(chunksRef.current, { type: 'audio/webm' });
        if (blob.size > 0 && onTranscribeAudio) {
          try {
            const tr = await onTranscribeAudio(blob);
            if (tr.text) setAnswerDraft(prev => (prev ? `${prev} ${tr.text}` : tr.text));
          } catch (cause) {
            setError(cause instanceof Error ? cause.message : 'Server audio transcription unavailable; type your answer below.');
          }
        }
      };
      mediaRecorderRef.current = recorder;
      recorder.start();
      setRecordingBlob(true);
    } catch {
      setError('Microphone permission denied; type your answer directly.');
    }
  }

  async function handleSubmitAnswer() {
    if (!sessionQuestion || !answerDraft.trim() || grading) return;
    if (listening && recognitionRef.current) {
      recognitionRef.current.stop();
      setListening(false);
    }
    setGrading(true);
    setError('');
    const currentAnswer = answerDraft.trim();
    try {
      const evalRes = await onSubmitTurn({
        question: sessionQuestion,
        expected_points: expectedPoints,
        user_answer: currentAnswer,
        tech_tags: selectedTags,
        history: turns.map(t => ({ question: t.question, answer: t.answer })),
        difficulty,
      });
      setTurns(prev => [...prev, { question: sessionQuestion, focus_tag: focusTag, answer: currentAnswer, evaluation: evalRes }]);
      setSessionQuestion(evalRes.next_question);
      setFocusTag(evalRes.next_focus_tag);
      setExpectedPoints(evalRes.next_expected_points ?? []);
      setActiveCitation(evalRes.next_citation ?? null);
      setAnswerDraft('');
      speakText(evalRes.next_question);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Could not evaluate audio interview response.');
    } finally {
      setGrading(false);
    }
  }

  const allSuggestedTags = Array.from(new Set([...(profile?.suggested_tags ?? []), ...selectedTags]));

  return (
    <div className="space-y-4">
      <section className="card space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <p className="text-xs font-semibold uppercase tracking-wider text-teal-200">Voice &amp; Stack Interview Studio</p>
            <h2 className="text-lg font-semibold text-white">AI Audio Interviewer (Resume &amp; Tech Languages)</h2>
            <p className="text-xs text-slate-300 mt-0.5">
              Auto-detects your programming languages &amp; frameworks from the active resume/document, reads questions aloud, and scores your voice or typed answers live.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <label className="flex items-center gap-1.5 text-slate-300">
              Speed
              <select className="field py-1 px-2 text-xs" value={ttsRate} onChange={e => setTtsRate(Number(e.target.value))}>
                <option value={0.85}>0.85x</option>
                <option value={1}>1.0x</option>
                <option value={1.15}>1.15x</option>
                <option value={1.25}>1.25x</option>
              </select>
            </label>
            {voices.length > 0 && (
              <select
                aria-label="Speech voice"
                className="field max-w-[11rem] py-1 px-2 text-xs"
                value={selectedVoiceURI}
                onChange={e => setSelectedVoiceURI(e.target.value)}
              >
                {voices.slice(0, 10).map(v => (
                  <option key={v.voiceURI} value={v.voiceURI}>{v.name} ({v.lang})</option>
                ))}
              </select>
            )}
            <button type="button" className="nav-button py-1 px-2.5 text-xs" onClick={() => { if (!ttsMuted) stopSpeaking(); setTtsMuted(m => !m); }}>
              {ttsMuted ? '🔇 Voice Muted' : '🔊 Voice On'}
            </button>
          </div>
        </div>

        <div className="space-y-2">
          <p className="text-xs font-medium text-slate-200">
            Detected &amp; Target Tech Languages / Stack ({selectedTags.length} selected)
          </p>
          <div className="flex flex-wrap gap-1.5">
            {allSuggestedTags.map(tag => {
              const active = selectedTags.includes(tag);
              return (
                <button
                  key={tag}
                  type="button"
                  onClick={() => toggleTag(tag)}
                  className={`rounded-full border px-2.5 py-1 text-xs font-medium transition ${
                    active
                      ? 'border-teal-300/60 bg-teal-400/20 text-teal-100'
                      : 'border-white/10 bg-white/[0.03] text-slate-300 hover:bg-white/[0.07]'
                  }`}
                >
                  {active ? '✓ ' : '+ '}{tag}
                </button>
              );
            })}
          </div>
          <form className="flex flex-wrap gap-2 pt-1" onSubmit={addCustomTag}>
            <input
              className="field min-w-[12rem] flex-1 py-1.5 text-xs"
              placeholder="Add another tech language or topic (e.g. Go, Kafka, System Design)…"
              value={customTag}
              onChange={e => setCustomTag(e.target.value)}
            />
            <button type="submit" className="nav-button py-1.5 text-xs" disabled={!customTag.trim()}>+ Add Tag</button>
          </form>
        </div>

        <div className="grid gap-3 sm:grid-cols-[1fr_auto_auto] items-end">
          <label className="block text-xs text-slate-300">
            Optional Role / Interview Focus
            <input
              className="field mt-1 w-full py-1.5 text-xs"
              placeholder="e.g. Backend Engineer, Frontend Architect, ML Intern…"
              value={roleFocus}
              onChange={e => setRoleFocus(e.target.value)}
            />
          </label>
          <label className="block text-xs text-slate-300">
            Difficulty
            <select className="field mt-1 py-1.5 text-xs" value={difficulty} onChange={e => setDifficulty(e.target.value as 'Easy' | 'Medium' | 'Hard')}>
              <option value="Easy">Easy</option>
              <option value="Medium">Medium</option>
              <option value="Hard">Hard</option>
            </select>
          </label>
          <button type="button" className="primary py-2 text-sm" disabled={starting} onClick={() => void handleStart()}>
            {starting ? 'Preparing Question…' : sessionQuestion ? 'Restart Audio Interview' : 'Start Audio Interview'}
          </button>
        </div>

        {error && <p role="alert" className="text-xs text-rose-200">{error}</p>}
      </section>

      {sessionQuestion && (
        <section className="card space-y-3 border-teal-300/30">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2">
              <span className="pill-soft">Turn {turns.length + 1}</span>
              <span className="tag">{focusTag}</span>
            </div>
            <div className="flex gap-2">
              <button type="button" className="nav-button py-1 px-2.5 text-xs" onClick={() => speakText(sessionQuestion)}>
                ▶ Speak Question
              </button>
              <button type="button" className="nav-button py-1 px-2.5 text-xs" onClick={stopSpeaking}>
                ⏹ Stop
              </button>
            </div>
          </div>

          <p className="text-base font-semibold text-white leading-relaxed">{sessionQuestion}</p>
          {interviewerNote && <p className="text-xs text-slate-300">{interviewerNote}</p>}
          {activeCitation && (
            <button type="button" className="cite" onClick={() => onOpenCitation(activeCitation)}>
              [{activeCitation.ref || 1}] {activeCitation.locator_label ?? activeCitation.title}
            </button>
          )}

          <div className="space-y-2 pt-1">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-medium text-slate-200">Your Answer (Speak via Mic or Type)</span>
              <div className="flex gap-2">
                <button
                  type="button"
                  className={`nav-button py-1 px-3 text-xs ${(listening || recordingBlob) ? 'border-rose-300/60 bg-rose-500/20 text-rose-100' : ''}`}
                  onClick={startBrowserVoiceCapture}
                >
                  {listening || recordingBlob ? '⏹ Stop Mic' : '🎙 Speak Answer'}
                </button>
              </div>
            </div>
            <textarea
              rows={4}
              className="field w-full text-sm"
              placeholder="Click Speak Answer or type your explanation here…"
              value={answerDraft}
              onChange={e => setAnswerDraft(e.target.value)}
            />
            <div className="flex justify-end">
              <button type="button" className="primary text-sm" disabled={grading || !answerDraft.trim()} onClick={() => void handleSubmitAnswer()}>
                {grading ? 'Grading & Generating Follow-Up…' : 'Submit Answer & Next Question'}
              </button>
            </div>
          </div>

          <AskInsideDrawer
            docId={docId}
            contextType="audio interview question"
            questionText={sessionQuestion}
            userAnswer={answerDraft}
            onAskInside={onAskInside}
            onOpenCitation={onOpenCitation}
          />
        </section>
      )}

      {turns.length > 0 && (
        <div className="space-y-3">
          <h3 className="text-sm font-semibold text-slate-200">Completed Interview Turns ({turns.length})</h3>
          {[...turns].reverse().map((turn, idx) => (
            <article key={idx} className="card space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="tag">{turn.focus_tag}</span>
                <span className="pill-soft">
                  Score: {turn.evaluation.score}/10 · {turn.evaluation.verdict}
                </span>
              </div>
              <p className="text-sm font-medium text-white">{turn.question}</p>
              <p className="text-xs text-slate-300"><strong>Your response:</strong> {turn.answer}</p>
              {turn.evaluation.strengths.length > 0 && (
                <ul className="space-y-0.5 text-xs text-emerald-200">
                  {turn.evaluation.strengths.map((s, i) => <li key={i}>• {s}</li>)}
                </ul>
              )}
              {turn.evaluation.missed_points.length > 0 && (
                <ul className="space-y-0.5 text-xs text-amber-200">
                  {turn.evaluation.missed_points.map((m, i) => <li key={i}>• {m}</li>)}
                </ul>
              )}
              <div className="rounded-lg border border-white/10 bg-white/[0.03] p-2.5 text-xs text-slate-200">
                <strong className="text-teal-200">Improved Answer: </strong>
                <CitationMessage content={turn.evaluation.improved_answer} sources={turn.evaluation.citations} open={onOpenCitation} />
              </div>
              <AskInsideDrawer
                docId={docId}
                contextType="audio interview evaluation"
                questionText={turn.question}
                modelAnswer={turn.evaluation.improved_answer}
                userAnswer={turn.answer}
                onAskInside={onAskInside}
                onOpenCitation={onOpenCitation}
              />
            </article>
          ))}
        </div>
      )}
    </div>
  );
});
