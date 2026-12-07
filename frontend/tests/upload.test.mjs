import assert from 'node:assert/strict';
import test from 'node:test';
import { assertResumeFile, fingerprintFile, partSize } from '../src/api/upload.ts';
import { mockApi } from '../src/api/mock.ts';

const storage = new Map();
Object.defineProperty(globalThis, 'localStorage', {
  value: { getItem: key => storage.get(key), setItem: (key, value) => storage.set(key, value) },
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
