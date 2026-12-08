import { memo, useCallback, useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import type {
  AskInsideResponse,
  AudioInterviewPrefetchResponse,
  AudioInterviewStartResponse,
  AudioInterviewTurnResponse,
  DocumentTechProfile,
  Source,
  StudyLanguage,
} from '../api/client';
import { CitationMessage } from './CitationPreview';
import { AskInsideDrawer } from './AskInsideDrawer';

type InterviewTurnRecord = {
  id: string;
  question: string;
  focus_tag: string;
  answer: string;
  grading: boolean;
  evaluation: AudioInterviewTurnResponse | null;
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
  onPrefetchNext,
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
    jd_text?: string;
    difficulty: 'Easy' | 'Medium' | 'Hard';
  }) => Promise<AudioInterviewStartResponse>;
  onPrefetchNext?: (payload: {
    current_question: string;
    last_user_answer?: string;
    last_verdict?: string;
    tech_tags: string[];
    jd_text?: string;
    history: Array<{ question: string; answer: string }>;
    difficulty: 'Easy' | 'Medium' | 'Hard';
  }) => Promise<AudioInterviewPrefetchResponse>;
  onSubmitTurn: (payload: {
    question: string;
    expected_points: string[];
    user_answer: string;
    tech_tags: string[];
    jd_text?: string;
    history: Array<{ question: string; answer: string }>;
    difficulty: 'Easy' | 'Medium' | 'Hard';
    eval_only?: boolean;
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
  const [jdSnippet, setJdSnippet] = useState('');
  const [difficulty, setDifficulty] = useState<'Easy' | 'Medium' | 'Hard'>('Medium');

  const [sessionQuestion, setSessionQuestion] = useState<string | null>(null);
  const [focusTag, setFocusTag] = useState('');
  const [expectedPoints, setExpectedPoints] = useState<string[]>([]);
  const [interviewerNote, setInterviewerNote] = useState('');
  const [connectionRationale, setConnectionRationale] = useState('');
  const [activeCitation, setActiveCitation] = useState<Source | null>(null);
  const [turns, setTurns] = useState<InterviewTurnRecord[]>([]);
  const [answerDraft, setAnswerDraft] = useState('');

  // Zero-Wait Prefetch & Continuous Auto-Flow controls
  const [prefetchedNext, setPrefetchedNext] = useState<AudioInterviewPrefetchResponse | null>(null);
  const [prefetching, setPrefetching] = useState(false);
  const [autoContinue, setAutoContinue] = useState(true);
  const [autoOpenMic, setAutoOpenMic] = useState(false);
  const [breathDelayMs, setBreathDelayMs] = useState(1200);
  const [flowPaused, setFlowPaused] = useState(false);
  const [transitionCountdown, setTransitionCountdown] = useState(false);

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
  const prefetchGenRef = useRef(0);
  const breathTimerRef = useRef<number | null>(null);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      if (breathTimerRef.current !== null) window.clearTimeout(breathTimerRef.current);
      if (recognitionRef.current) try { recognitionRef.current.stop(); } catch { /* ignore */ }
    };
  }, []);

  useEffect(() => {
    let active = true;
    setProfile(null);
    setSessionQuestion(null);
    setPrefetchedNext(null);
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

  const stopSpeaking = useCallback(() => {
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      window.speechSynthesis.cancel();
    }
  }, []);

  const triggerPrefetch = useCallback((
    currentQ: string,
    opts?: { lastAnswer?: string; lastVerdict?: string; priorHistory?: Array<{ question: string; answer: string }> },
  ) => {
    if (!onPrefetchNext || !currentQ.trim()) return;
    const gen = ++prefetchGenRef.current;
    setPrefetchedNext(null);
    setPrefetching(true);
    onPrefetchNext({
      current_question: currentQ,
      last_user_answer: opts?.lastAnswer ?? '',
      last_verdict: opts?.lastVerdict ?? '',
      tech_tags: selectedTags,
      jd_text: jdSnippet.trim() || undefined,
      history: opts?.priorHistory ?? [],
      difficulty,
    })
      .then(res => {
        if (mountedRef.current && prefetchGenRef.current === gen) {
          setPrefetchedNext(res);
        }
      })
      .catch(() => undefined)
      .finally(() => {
        if (mountedRef.current && prefetchGenRef.current === gen) {
          setPrefetching(false);
        }
      });
  }, [onPrefetchNext, selectedTags, jdSnippet, difficulty]);

  const startBrowserVoiceCapture = useCallback(() => {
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
  }, [language, listening]);

  const speakText = useCallback((text: string, onSpoken?: () => void) => {
    if (ttsMuted || flowPaused || typeof window === 'undefined' || !('speechSynthesis' in window) || !text.trim()) {
      onSpoken?.();
      return;
    }
    try {
      window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(text);
      utter.rate = ttsRate;
      const match = voices.find(v => v.voiceURI === selectedVoiceURI);
      if (match) utter.voice = match;
      utter.lang = language === 'hindi' ? 'hi-IN' : 'en-US';
      utter.onend = () => onSpoken?.();
      utter.onerror = () => onSpoken?.();
      window.speechSynthesis.speak(utter);
    } catch {
      onSpoken?.();
    }
  }, [ttsMuted, flowPaused, ttsRate, voices, selectedVoiceURI, language]);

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

  function activateQuestion(
    next: {
      question: string;
      focus_tag: string;
      expected_points: string[];
      interviewer_note?: string;
      connection_rationale?: string;
      citation?: Source | null;
    },
    prefetchOpts?: { lastAnswer?: string; lastVerdict?: string; priorHistory?: Array<{ question: string; answer: string }> },
  ) {
    setSessionQuestion(next.question);
    setFocusTag(next.focus_tag);
    setExpectedPoints(next.expected_points ?? []);
    setInterviewerNote(next.interviewer_note ?? '');
    setConnectionRationale(next.connection_rationale ?? '');
    setActiveCitation(next.citation ?? null);
    speakText(next.question, () => {
      if (mountedRef.current && autoContinue && autoOpenMic && !flowPaused && !listening) {
        startBrowserVoiceCapture();
      }
    });
    triggerPrefetch(next.question, prefetchOpts);
  }

  async function handleStart() {
    if (breathTimerRef.current !== null) window.clearTimeout(breathTimerRef.current);
    setStarting(true);
    setFlowPaused(false);
    setTransitionCountdown(false);
    setError('');
    setTurns([]);
    setAnswerDraft('');
    try {
      const res = await onStartInterview({
        tech_tags: selectedTags,
        role_focus: roleFocus.trim() || undefined,
        jd_text: jdSnippet.trim() || undefined,
        difficulty,
      });
      activateQuestion(res, { priorHistory: [] });
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Unable to start AI Audio Interview.');
    } finally {
      setStarting(false);
    }
  }

  function handleStopSession() {
    if (breathTimerRef.current !== null) {
      window.clearTimeout(breathTimerRef.current);
      breathTimerRef.current = null;
    }
    prefetchGenRef.current += 1;
    stopSpeaking();
    if (listening && recognitionRef.current) {
      try { recognitionRef.current.stop(); } catch { /* ignore */ }
      setListening(false);
    }
    setTransitionCountdown(false);
    setFlowPaused(false);
    setPrefetchedNext(null);
    setSessionQuestion(null);
    setAnswerDraft('');
  }

  function handlePauseToggle() {
    const nextPaused = !flowPaused;
    setFlowPaused(nextPaused);
    if (nextPaused) {
      if (breathTimerRef.current !== null) {
        window.clearTimeout(breathTimerRef.current);
        breathTimerRef.current = null;
      }
      setTransitionCountdown(false);
      stopSpeaking();
      if (listening && recognitionRef.current) {
        try { recognitionRef.current.stop(); } catch { /* ignore */ }
        setListening(false);
      }
    } else if (sessionQuestion) {
      speakText(sessionQuestion);
    }
  }

  async function handleSubmitAnswer() {
    if (!sessionQuestion || !answerDraft.trim() || grading || transitionCountdown) return;
    if (listening && recognitionRef.current) {
      recognitionRef.current.stop();
      setListening(false);
    }
    stopSpeaking();
    setError('');

    const currentQ = sessionQuestion;
    const currentTag = focusTag;
    const currentExpected = expectedPoints;
    const currentAnswer = answerDraft.trim();
    const priorHistory = turns.map(t => ({ question: t.question, answer: t.answer }));
    const nextHistory = [...priorHistory, { question: currentQ, answer: currentAnswer }];
    const turnId = `${Date.now()}-${turns.length + 1}`;
    const readyPrefetch = autoContinue && !flowPaused ? prefetchedNext : null;

    if (readyPrefetch) {
      // Zero-wait continuous path: show turn immediately, advance after breath delay, grade asynchronously!
      setTurns(prev => [...prev, { id: turnId, question: currentQ, focus_tag: currentTag, answer: currentAnswer, grading: true, evaluation: null }]);
      setAnswerDraft('');
      setPrefetchedNext(null);
      setTransitionCountdown(true);

      // Grade the submitted answer asynchronously without blocking next question transition.
      onSubmitTurn({
        question: currentQ,
        expected_points: currentExpected,
        user_answer: currentAnswer,
        tech_tags: selectedTags,
        jd_text: jdSnippet.trim() || undefined,
        history: priorHistory,
        difficulty,
        eval_only: true,
      })
        .then(evalRes => {
          if (!mountedRef.current) return;
          setTurns(prev => prev.map(t => (t.id === turnId ? { ...t, grading: false, evaluation: evalRes } : t)));
        })
        .catch(() => {
          if (!mountedRef.current) return;
          setTurns(prev => prev.map(t => (t.id === turnId ? { ...t, grading: false } : t)));
        });

      breathTimerRef.current = window.setTimeout(() => {
        breathTimerRef.current = null;
        if (!mountedRef.current) return;
        setTransitionCountdown(false);
        activateQuestion(readyPrefetch, {
          lastAnswer: currentAnswer,
          priorHistory: nextHistory,
        });
      }, breathDelayMs);
      return;
    }

    // Standard synchronous evaluation + connected next question
    setGrading(true);
    try {
      const evalRes = await onSubmitTurn({
        question: currentQ,
        expected_points: currentExpected,
        user_answer: currentAnswer,
        tech_tags: selectedTags,
        jd_text: jdSnippet.trim() || undefined,
        history: priorHistory,
        difficulty,
      });
      setTurns(prev => [...prev, { id: turnId, question: currentQ, focus_tag: currentTag, answer: currentAnswer, grading: false, evaluation: evalRes }]);
      setAnswerDraft('');
      const promoteNext = () => {
        if (!mountedRef.current) return;
        setTransitionCountdown(false);
        activateQuestion({
          question: evalRes.next_question,
          focus_tag: evalRes.next_focus_tag,
          expected_points: evalRes.next_expected_points ?? [],
          connection_rationale: evalRes.connection_rationale,
          citation: evalRes.next_citation ?? null,
        }, {
          lastAnswer: currentAnswer,
          lastVerdict: evalRes.verdict,
          priorHistory: nextHistory,
        });
      };

      if (autoContinue && !flowPaused && breathDelayMs > 0) {
        setTransitionCountdown(true);
        breathTimerRef.current = window.setTimeout(() => {
          breathTimerRef.current = null;
          promoteNext();
        }, breathDelayMs);
      } else {
        promoteNext();
      }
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
            <p className="text-xs font-semibold uppercase tracking-wider text-teal-200">Continuous Automated Interview Bot</p>
            <h2 className="text-lg font-semibold text-white">AI Audio Interviewer (Resume, Tech Stack &amp; Connected Follow-Ups)</h2>
            <p className="text-xs text-slate-300 mt-0.5">
              Zero-wait background prefetching, connected previous → next chaining, live voice TTS/STT, and instant cross-questioning.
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

        <div className="grid gap-2 sm:grid-cols-3 surface-row">
          <label className="flex items-center gap-2 text-xs text-slate-200 cursor-pointer">
            <input type="checkbox" checked={autoContinue} onChange={e => setAutoContinue(e.target.checked)} />
            <span>
              <strong className="block text-white">Auto-Continue Flow</strong>
              <span className="text-slate-400">Zero-wait next question chaining</span>
            </span>
          </label>
          <label className="flex items-center gap-2 text-xs text-slate-200 cursor-pointer">
            <input type="checkbox" checked={autoOpenMic} onChange={e => setAutoOpenMic(e.target.checked)} />
            <span>
              <strong className="block text-white">Auto-Open Mic</strong>
              <span className="text-slate-400">Listen automatically after TTS</span>
            </span>
          </label>
          <label className="flex items-center justify-between gap-2 text-xs text-slate-200">
            <span>Transition Delay</span>
            <select className="field py-1 px-2 text-xs" value={breathDelayMs} onChange={e => setBreathDelayMs(Number(e.target.value))}>
              <option value={600}>0.6s (Instant)</option>
              <option value={1200}>1.2s (Balanced)</option>
              <option value={2500}>2.5s (Relaxed)</option>
            </select>
          </label>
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

        <div className="grid gap-3 sm:grid-cols-2">
          <label className="block text-xs text-slate-300">
            Optional Role / Interview Focus
            <input
              className="field mt-1 w-full py-1.5 text-xs"
              placeholder="e.g. Backend Engineer, Frontend Architect…"
              value={roleFocus}
              onChange={e => setRoleFocus(e.target.value)}
            />
          </label>
          <label className="block text-xs text-slate-300">
            Optional Target JD Context
            <input
              className="field mt-1 w-full py-1.5 text-xs"
              placeholder="Paste key JD requirements to weave into interview turns…"
              value={jdSnippet}
              onChange={e => setJdSnippet(e.target.value)}
            />
          </label>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3">
          <label className="flex items-center gap-2 text-xs text-slate-300">
            Difficulty
            <select className="field py-1.5 text-xs" value={difficulty} onChange={e => setDifficulty(e.target.value as 'Easy' | 'Medium' | 'Hard')}>
              <option value="Easy">Easy</option>
              <option value="Medium">Medium</option>
              <option value="Hard">Hard</option>
            </select>
          </label>
          <div className="flex flex-wrap gap-2">
            {sessionQuestion && (
              <>
                <button type="button" className="nav-button py-2 text-xs" onClick={handlePauseToggle}>
                  {flowPaused ? '▶ Resume Flow' : '⏸ Pause Flow'}
                </button>
                <button type="button" className="danger-button py-2 text-xs" onClick={handleStopSession}>
                  ⏹ Stop Session
                </button>
              </>
            )}
            <button type="button" className="primary py-2 text-sm" disabled={starting} onClick={() => void handleStart()}>
              {starting ? 'Preparing Question…' : sessionQuestion ? 'Restart Interview' : 'Start Automated Interview'}
            </button>
          </div>
        </div>

        {error && <p role="alert" className="text-xs text-rose-200">{error}</p>}
      </section>

      {sessionQuestion && (
        <section className="card space-y-3 border-teal-300/30">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2">
              <span className="pill-soft">Turn {turns.length + 1}</span>
              <span className="tag">{focusTag}</span>
              {prefetchedNext && (
                <span className="rounded-full border border-emerald-300/35 bg-emerald-400/15 px-2.5 py-0.5 text-[11px] font-medium text-emerald-100">
                  ⚡ Next Question Ready (Zero-Wait)
                </span>
              )}
              {prefetching && !prefetchedNext && (
                <span className="rounded-full border border-sky-300/30 bg-sky-400/10 px-2.5 py-0.5 text-[11px] text-sky-200">
                  Prefetching next follow-up…
                </span>
              )}
              {flowPaused && (
                <span className="rounded-full border border-amber-300/40 bg-amber-400/15 px-2.5 py-0.5 text-[11px] font-semibold text-amber-100">
                  Paused
                </span>
              )}
            </div>
            <div className="flex gap-2">
              <button type="button" className="nav-button py-1 px-2.5 text-xs" onClick={() => speakText(sessionQuestion)}>
                🔊 Replay Question
              </button>
              <button type="button" className="nav-button py-1 px-2.5 text-xs" onClick={stopSpeaking}>
                ⏹ Mute Audio
              </button>
            </div>
          </div>

          {connectionRationale && (
            <p className="text-xs font-medium text-cyan-200/90">🔗 {connectionRationale}</p>
          )}
          <p className="text-base font-semibold text-white leading-relaxed">{sessionQuestion}</p>
          {interviewerNote && <p className="text-xs text-slate-300">{interviewerNote}</p>}
          {activeCitation && (
            <button type="button" className="cite" onClick={() => onOpenCitation(activeCitation)}>
              [{activeCitation.ref || 1}] {activeCitation.locator_label ?? activeCitation.title}
            </button>
          )}

          {transitionCountdown && (
            <div role="status" className="rounded-xl border border-teal-300/30 bg-teal-400/10 px-3 py-2 text-xs text-teal-100">
              Transitioning smoothly to connected next question…
            </div>
          )}

          <div className="space-y-2 pt-1">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-medium text-slate-200">Your Answer (Speak via Mic or Type)</span>
              <button
                type="button"
                className={`nav-button py-1 px-3 text-xs ${(listening || recordingBlob) ? 'border-rose-300/60 bg-rose-500/20 text-rose-100' : ''}`}
                onClick={startBrowserVoiceCapture}
              >
                {listening || recordingBlob ? '⏹ Stop Mic' : '🎙 Speak Answer'}
              </button>
            </div>
            <textarea
              rows={4}
              className="field w-full text-sm"
              placeholder="Click Speak Answer or type your explanation here…"
              value={answerDraft}
              onChange={e => setAnswerDraft(e.target.value)}
            />
            <div className="flex justify-end">
              <button type="button" className="primary text-sm" disabled={grading || transitionCountdown || !answerDraft.trim()} onClick={() => void handleSubmitAnswer()}>
                {grading ? 'Grading & Generating Follow-Up…' : prefetchedNext && autoContinue ? '⚡ Submit & Continue Instantly' : 'Submit Answer & Next Question'}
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
          {[...turns].reverse().map((turn) => (
            <article key={turn.id} className="card space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="tag">{turn.focus_tag}</span>
                {turn.grading || !turn.evaluation ? (
                  <span className="pill-soft">Grading in background…</span>
                ) : (
                  <span className="pill-soft">
                    Score: {turn.evaluation.score}/10 · {turn.evaluation.verdict}
                  </span>
                )}
              </div>
              <p className="text-sm font-medium text-white">{turn.question}</p>
              <p className="text-xs text-slate-300"><strong>Your response:</strong> {turn.answer}</p>
              {turn.evaluation && (
                <>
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
                </>
              )}
            </article>
          ))}
        </div>
      )}
    </div>
  );
});
