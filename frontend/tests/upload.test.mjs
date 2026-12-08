import assert from 'node:assert/strict';
import test from 'node:test';
import { applyTheme, cancelDismiss, clearDismissTimers, scheduleDismiss } from '../src/utils/workspaceState.ts';

test('theme updates the root and persists both themes', () => {
  const root = { dataset: {} };
  const saved = new Map();
  for (const theme of ['sunrise', 'sunset']) {
    applyTheme(theme, root, { setItem: (k,v) => saved.set(k,v) });
    assert.equal(root.dataset.theme, theme);
    assert.equal(saved.get('contextvault.theme'), theme);
  }
});

test('notification dismissal is scheduled at exactly five seconds', () => {
  let pending;
  let dismissed = false;
  scheduleDismiss(() => { dismissed = true; }, (callback, delay) => {
    assert.equal(delay, 5000); pending = callback; return 1;
  });
  assert.equal(dismissed, false);
  pending();
  assert.equal(dismissed, true);
});

test('revoke cancels the pending five-second dismissal and keeps it visible', () => {
  const pending = new Map();
  const cleared = [];
  const id = scheduleDismiss(() => pending.delete(7), (callback) => { pending.set(7, callback); return 7; });
  cancelDismiss(id, timerId => cleared.push(timerId));
  assert.deepEqual(cleared, [7]);
  assert.equal(pending.has(7), true);
});

test('unmount clears every active dismissal timer without invoking callbacks', () => {
  const timers = new Map([['a', 11], ['b', 12]]);
  const cleared = [];
  clearDismissTimers(timers, id => cleared.push(id));
  assert.deepEqual(cleared, [11, 12]);
  assert.equal(timers.size, 0);
});
import { assertResumeFile, fingerprintFile, partSize } from '../src/api/upload.ts';
import { mockApi } from '../src/api/mock.ts';
import { buildAnkiCsv, buildStudyKitMarkdown } from '../src/utils/exportUtils.ts';

const storage = new Map();
test('CSV formulas are neutralized while multiline Unicode is preserved', () => {
  for (const prefix of ['=', '+', '-', '@']) {
    const csv = buildAnkiCsv('notes', { flashcards: [{ front: prefix + 'नमस्ते,"x"', back: 'line1\r\nline2', tag: 'concept' }] });
    assert.ok(csv.includes(`"'${prefix}नमस्ते,""x"""`));
    assert.ok(csv.includes('"line1\nline2"'));
  }
});
Object.defineProperty(globalThis, 'localStorage', {
  value: {
    getItem: key => (storage.has(key) ? storage.get(key) : null),
    setItem: (key, value) => storage.set(key, String(value)),
    removeItem: key => storage.delete(key),
  },
});

test('resume verifies the original bytes and starts at the acknowledged offset', async () => {
  const bytes = new Uint8Array(partSize + 4);
  const file = new File([bytes], 'test.txt');
  const signal = new AbortController().signal;
  const fingerprint = await fingerprintFile(file, signal);
  const job = await mockApi.start(file, fingerprint);
  await mockApi.chunk(job, file.slice(0, partSize), signal, () => {});
  const resumed = await mockApi.status(job.id);
  assert.equal(resumed.bytes_received, partSize);
  assert.equal(resumed.next_part, 2);
  assert.doesNotThrow(() => assertResumeFile(resumed, file.size, fingerprint));
  bytes[partSize] = 1;
  const changed = await fingerprintFile(new Blob([bytes]), signal);
  assert.throws(() => assertResumeFile(resumed, file.size, changed), /Select the original/);
  const last = await mockApi.chunk(resumed, file.slice(resumed.bytes_received), signal, () => {});
  assert.equal(last.bytes_received, file.size);
  assert.equal((await mockApi.complete(job.id)).status, 'UPLOADED');
});

test('a paused chunk does not advance the mock checkpoint', async () => {
  const file = new File(['example'], 'pause.txt');
  const controller = new AbortController();
  const job = await mockApi.start(file, await fingerprintFile(file, controller.signal));
  const request = mockApi.chunk(job, file, controller.signal, () => {});
  controller.abort();
  await assert.rejects(request, { name: 'AbortError' });
  assert.equal((await mockApi.status(job.id)).bytes_received, 0);
});

test('a legacy partial upload cannot append unverified bytes', () => {
  assert.throws(() => assertResumeFile({ size_bytes: 30, bytes_received: 10 }, 30, 'hash'), /predates/);
});

test('mock chat emits answer text and retains the conversation', async () => {
  const chat = await mockApi.createConversation('Question');
  const deltas = [];
  const answer = await mockApi.ask(chat.id, 'What is indexed?', text => deltas.push(text), new AbortController().signal);
  assert.equal(deltas.join(''), answer.answer);
  assert.deepEqual((await mockApi.messages(chat.id)).map(item => item.role), ['user', 'assistant']);
});

test('mock viva evaluator grades answer and persists score in study progress', async () => {
  const file = new File(['binary search sorted array log n'], 'viva.txt');
  const signal = new AbortController().signal;
  const job = await mockApi.start(file, await fingerprintFile(file, signal));
  await mockApi.chunk(job, file, signal, () => {});
  await mockApi.complete(job.id);
  const res = await mockApi.evaluateViva(job.id, {
    question: 'Why must input be sorted?',
    model_answer: 'Binary search discards half the sorted array each step.',
    user_answer: 'Because binary search discards half of a sorted array.',
    question_id: 'viva-1',
  });
  assert.ok(res.score >= 1 && res.score <= 10);
  assert.ok(['Strong', 'Partial', 'Needs Work'].includes(res.verdict));
  assert.equal(res.progress.viva_scores['viva-1'].score, res.score);
});

test('mock weak-spot drill handles empty state and generates targeted drill when weak items exist', async () => {
  const file = new File(['paxos quorum consensus safety'], 'consensus.txt');
  const signal = new AbortController().signal;
  const job = await mockApi.start(file, await fingerprintFile(file, signal));
  await mockApi.chunk(job, file, signal, () => {});
  await mockApi.complete(job.id);

  const emptyDrill = await mockApi.generateWeakSpotDrill(job.id);
  assert.equal(emptyDrill.has_weak_spots, false);
  assert.deepEqual(emptyDrill.mcqs, []);

  await mockApi.saveStudyProgress(job.id, {
    missed_mcqs: ['mcq-1'],
    needs_review_cards: ['card-2'],
    viva_scores: { 'viva-1': { score: 4, verdict: 'Needs Work' } },
  });

  const drill = await mockApi.generateWeakSpotDrill(job.id);
  assert.equal(drill.has_weak_spots, true);
  assert.ok(drill.weak_topics.length >= 2);
  assert.ok(drill.mcqs.length >= 6);
  assert.ok(drill.flashcards.length >= 1);
  assert.ok(drill.citations.length >= 1);
});

test('mock subject study decks combine multiple docs, load study kit, and delete cleanly without removing docs', async () => {
  const signal = new AbortController().signal;
  const f1 = new File(['graph traversal bfs dfs'], 'graphs.txt');
  const f2 = new File(['dynamic programming memoization'], 'dp.txt');
  const j1 = await mockApi.start(f1, await fingerprintFile(f1, signal));
  await mockApi.chunk(j1, f1, signal, () => {});
  await mockApi.complete(j1.id);
  const j2 = await mockApi.start(f2, await fingerprintFile(f2, signal));
  await mockApi.chunk(j2, f2, signal, () => {});
  await mockApi.complete(j2.id);

  await assert.rejects(
    () => mockApi.createStudyDeck({ title: 'Too Few', file_ids: [j1.id], mode: 'cloud' }),
    /between 2 and 5/,
  );

  const deck = await mockApi.createStudyDeck({ title: 'Algorithms Final', file_ids: [j1.id, j2.id], mode: 'cloud' });
  assert.ok(deck.id.startsWith('deck-'));
  assert.equal(deck.source_documents.length, 2);

  const kitResp = await mockApi.studyKit(deck.id);
  assert.equal(kitResp.status, 'ready');
  assert.ok(kitResp.study_kit.mcqs.length >= 1);
  assert.ok(kitResp.study_kit.mcqs.some(q => q.citation?.title === 'graphs.txt' || q.citation?.title === 'dp.txt'));

  await mockApi.deleteStudyDeck(deck.id);
  const decksAfter = await mockApi.listStudyDecks();
  assert.equal(decksAfter.some(d => d.id === deck.id), false);
  const jobsAfter = await mockApi.jobs();
  assert.ok(jobsAfter.some(d => d.id === j1.id) && jobsAfter.some(d => d.id === j2.id));
});

test('export helpers produce complete Markdown and RFC-4180 escaped Anki CSV', () => {
  const sampleKit = {
    summary: {
      overview: 'Unified overview text.',
      key_takeaways: ['First point [1]'],
      highlights: ['Deadlock prevention via ordering'],
      definitions: [{ term: 'Mutex', definition: 'Mutual exclusion lock', citation: { id: 'c2', file_id: 'f1', title: 'notes.pdf', start: 0, locator_label: 'p. 5' } }],
    },
    mcqs: [
      { id: 'q1', question: 'What is a mutex?', options: ['Lock', 'Queue', 'Tree', 'Hash'], correct_index: 0, explanation: 'Ensures single-thread entry.', difficulty: 'Medium', citation: { id: 'c2', file_id: 'f1', title: 'notes.pdf', start: 0, locator_label: 'p. 5' } },
    ],
    flashcards: [
      { id: 'fc1', front: 'Define "Deadlock", briefly', back: 'Cycle of waiting\nacross threads', tag: 'Concurrency', citation: { ref: 1, id: 'c3', file_id: 'f1', title: 'notes.pdf', start: 0, locator_label: 'p. 7' } },
    ],
    viva_questions: [
      { id: 'v1', question: 'Explain Coffman conditions', model_answer: 'Mutual exclusion, hold & wait, no preemption, circular wait.', difficulty: 'Medium', category: 'Concept', citation: { id: 'c3', file_id: 'f1', title: 'notes.pdf', start: 0, locator_label: 'p. 7' } },
    ],
    suggested_questions: [],
  };

  const md = buildStudyKitMarkdown('OS Review', sampleKit);
  assert.match(md, /^# OS Review — Study & Interview Prep Guide/m);
  assert.match(md, /## Concept Summary/);
  assert.match(md, /## Key Takeaways/);
  assert.match(md, /### Answer Key & Explanations/);
  assert.match(md, /## Viva & Interview Questions/);

  const csv = buildAnkiCsv('OS Review', sampleKit);
  assert.ok(csv.startsWith('\uFEFFFront,Back,Tags\n'));
  assert.match(csv, /"Define ""Deadlock"", briefly"/);
  assert.match(csv, /"Cycle of waiting\nacross threads\n\nSource: \[1\] \(notes\.pdf · p\. 7\)"/);
  assert.match(csv, /,os_review concurrency$/m);
});

test('mock ai config is white-labeled and admin key manager updates masked key state', async () => {
  const sysCfg = await mockApi.aiConfig();
  assert.equal(sysCfg.cloud_engine_label, 'ContextVault Neural v2');
  assert.equal(sysCfg.local_engine_label, 'Local Vault v2');
  assert.equal(/gemini|ollama/i.test(JSON.stringify(sysCfg)), false);

  const updated = await mockApi.updateAdminAiConfig({ cloud_api_key: 'sk-test-cloud-4321', test_connection: true });
  assert.equal(updated.cloud_configured, true);
  assert.equal(updated.masked_key, 'Configured ••••4321');
  assert.equal(updated.connection_test?.ok, true);

  const cleared = await mockApi.updateAdminAiConfig({ clear_key: true });
  assert.equal(cleared.cloud_configured, false);
  assert.equal(cleared.masked_key, 'Not Configured');
});

test('pre-paint theme script, per-user storage isolation, shares, notifications, analytics, and zero vendor strings', async () => {
  const fs = await import('node:fs');
  const html = fs.readFileSync(new URL('../index.html', import.meta.url), 'utf8');
  assert.match(html, /contextvault\.theme/);
  assert.match(html, /dataset\.theme\s*=/);
  assert.match(html, /document\.documentElement/);

  const { userStorageKey, clearUserBrowserState } = await import('../src/utils/chime.ts');
  const k1 = userStorageKey('contextvault.recent', 'Alice@Example.com');
  const k2 = userStorageKey('contextvault.recent', 'Bob@Example.com');
  assert.notEqual(k1, k2);
  localStorage.setItem(k1, '["doc-1"]');
  clearUserBrowserState('Alice@Example.com');
  assert.equal(localStorage.getItem(k1), null);

  // Sharing RBAC mock API
  await mockApi.upsertShare('doc-share-1', 'Peer@Example.com', 'editor');
  await mockApi.setLinkAccess('doc-share-1', 'viewer');
  const shares = await mockApi.listShares('doc-share-1');
  assert.equal(shares.link_access, 'viewer');
  assert.equal(shares.shares.some(s => s.email === 'peer@example.com' && s.role === 'editor'), true);

  // Notifications, analytics summary/CSV, and model wake
  const feed = await mockApi.notifications();
  assert.ok(typeof feed.usage.limit === 'number');
  const summary = await mockApi.analyticsSummary(14);
  assert.ok(summary.overview.p50_latency_ms > 0);
  assert.equal(/gemini|ollama/i.test(JSON.stringify(summary)), false);
  const csvBlob = await mockApi.analyticsCsv(14);
  const csvHead = await csvBlob.text();
  assert.match(csvHead, /^Timestamp,Step,Engine,Status/);

  const woke = await mockApi.wakeModels();
  assert.equal(typeof woke.woken, 'number');
  assert.equal(/gemini|ollama/i.test(JSON.stringify(woke)), false);
});

test('Phase 11: multi-provider key vault, file-first upload gate, Audio Interviewer, JD Engine & Ask Inside', async () => {
  const { ApiError } = await import('../src/api/client.ts');

  // 1. Multi-provider encrypted vault admin config (100% white-labeled)
  const adminCfg = await mockApi.updateAdminAiConfig({
    auto_failover: false,
    allow_video_default: false,
    provider_updates: {
      fast_edge: { add_key: 'sk-edge-test-5678', add_key_label: 'Fast Edge #1' },
      deep_neural: { add_key: 'sk-deep-test-9012', add_key_label: 'Deep Neural #1' },
    },
  });
  assert.equal(adminCfg.auto_failover, false);
  assert.equal(adminCfg.allow_video_default, false);
  assert.ok((adminCfg.provider_slots ?? []).length >= 5);
  assert.equal(/gemini|groq|openrouter|deepseek|ollama/i.test(JSON.stringify(adminCfg)), false);

  // 2. File-first upload blocks video by default; permits when allow_video_upload is ON
  const videoFile = new File([new Uint8Array(64)], 'lecture.mp4', { type: 'video/mp4' });
  const fp = await fingerprintFile(videoFile, new AbortController().signal);
  await assert.rejects(
    () => mockApi.start(videoFile, fp, { allow_video_upload: false }),
    /Video & media uploads are disabled by default/,
  );
  const allowedVideoJob = await mockApi.start(videoFile, fp, { allow_video_upload: true, language: 'hinglish' });
  assert.equal(allowedVideoJob.name, 'lecture.mp4');

  // 3. Extractable doc passes default upload gate
  const docFile = new File([new Uint8Array(32)], 'resume.pdf', { type: 'application/pdf' });
  const docJob = await mockApi.start(docFile, await fingerprintFile(docFile, new AbortController().signal));
  assert.equal(docJob.name, 'resume.pdf');

  // 4. Audio Interviewer + JD Engine + Ask Inside
  const profile = await mockApi.techProfile(docJob.id);
  assert.ok(profile.languages.includes('Python'));

  const started = await mockApi.startAudioInterview(docJob.id, { tech_tags: ['Python', 'FastAPI'], language: 'hinglish' });
  assert.match(started.question, /\[Hinglish\]/);

  const turn = await mockApi.audioInterviewTurn(docJob.id, {
    question: started.question,
    user_answer: 'We used connection pooling and permission-gated failover so rate limits never trigger blind retries.',
    tech_tags: ['Python', 'FastAPI'],
  });
  assert.ok(turn.score >= 0 && turn.score <= 10);
  assert.ok(turn.next_question.length > 0);

  const jd = await mockApi.generateJdQuestions(docJob.id, {
    jd_text: 'Senior Engineer requiring FastAPI, TypeScript, PostgreSQL, and Distributed Caching.',
    difficulty: 'Hard',
  });
  assert.ok(jd.matched_skills.length > 0);
  assert.ok(jd.questions.length >= 1);

  const inside = await mockApi.askInsideQuestion(docJob.id, {
    user_follow_up: 'Explain simpler',
    question_text: jd.questions[0].question,
    language: 'english',
  });
  assert.ok(inside.answer.length > 0);
  assert.ok(inside.suggested_follow_ups.length > 0);

  // 5. ApiError preserves permission-based failover metadata cleanly
  const permErr = new ApiError(429, 'Limit reached', {
    code: 'LIMIT_REACHED_PERMISSION_REQUIRED',
    cooldown_seconds: 45,
    available_backup_slot: 'fast_edge:0',
    backup_label: 'Fast Edge Engine #1',
  });
  assert.equal(permErr.code, 'LIMIT_REACHED_PERMISSION_REQUIRED');
  assert.equal(permErr.cooldown_seconds, 45);
  assert.equal(permErr.backup_label, 'Fast Edge Engine #1');
});

test('Phase 12: persistent vault status survives session clear and audio prefetch chains connected follow-ups', async () => {
  const { clearUserBrowserState } = await import('../src/utils/chime.ts');
  await mockApi.updateAdminAiConfig({ cloud_api_key: 'sk-persistent-vault-7788' });
  const beforeClear = await mockApi.aiConfig();
  assert.equal(beforeClear.vault_persisted, true);
  assert.match(beforeClear.vault_status_label ?? '', /Survives Restarts/);

  clearUserBrowserState('member@example.com');
  const afterClear = await mockApi.adminAiConfig();
  assert.equal(afterClear.cloud_configured, true);
  assert.equal(afterClear.vault_persisted, true);

  const prefetched = await mockApi.prefetchAudioInterview('doc-1', {
    current_question: 'How does connection pooling work?',
    last_user_answer: 'We bound pool_size and release sessions before streaming.',
    last_verdict: 'Strong',
    tech_tags: ['Python', 'PostgreSQL'],
  });
  assert.ok(prefetched.question.length > 0);
  assert.match(prefetched.connection_rationale, /We bound pool_size/);
});

test('Phase 12 Part B: Pro 3-tier defaults, role badges, local backup optional key & zero vendor strings', async () => {
  localStorage.removeItem('contextvault.mock.dashboard');
  const cfg = await mockApi.adminAiConfig();
  assert.equal(cfg.auto_failover, true);
  const slots = cfg.provider_slots ?? [];
  const primary = slots.find(s => s.id === 'cloud_primary');
  const fastEdge = slots.find(s => s.id === 'fast_edge');
  const localVault = slots.find(s => s.id === 'local_vault');
  assert.equal(primary?.role_badge, 'Upload & Ingestion Only (Protected Quota)');
  assert.equal(fastEdge?.role_badge, 'Primary Live Interview, Audio & Q&A Engine');
  assert.equal(localVault?.role_badge, 'Automatic Zero-Downtime Backup Engine (Local / Cloud Key)');
  assert.equal(localVault?.keyless_local_ready, true);
  assert.equal(/gemini|groq|openrouter|deepseek|ollama/i.test(JSON.stringify(cfg)), false);

  const withLocalCloudKey = await mockApi.updateAdminAiConfig({
    provider_updates: {
      local_vault: { add_key: 'sk-backup-cloud-9999', add_key_label: 'Backup Cloud Key' },
    },
  });
  const updatedLocal = (withLocalCloudKey.provider_slots ?? []).find(s => s.id === 'local_vault');
  assert.equal(updatedLocal?.keys.length, 1);
  assert.equal(updatedLocal?.keyless_local_ready, false);
});
