import test from 'node:test';
import assert from 'node:assert/strict';
import { GenerationSession } from '../.test-build/generation.js';

function fakeStream() {
  let resolveId;
  const id = new Promise((r) => (resolveId = r));
  const s = {
    id,
    aborted: 0,
    abort() {
      s.aborted++;
    },
    resolveId,
  };
  return s;
}
const flush = () => new Promise((r) => setTimeout(r, 0));

test('stop before the request id is known aborts at once and cancels when the id arrives', async () => {
  const cancelled = [];
  const g = new GenerationSession(async (id) => {
    cancelled.push(id);
  });
  const s = fakeStream();
  g.begin(s);
  g.stop();
  assert.equal(s.aborted, 1, 'the request is aborted without waiting for an id');
  assert.equal(g.state, 'cancelling');
  assert.deepEqual(cancelled, []);
  s.resolveId('chatcmpl-1');
  await flush();
  assert.deepEqual(cancelled, ['chatcmpl-1'], 'the late id is cancelled on the server');
});

test('stop with a known id cancels on the server immediately', async () => {
  const cancelled = [];
  const g = new GenerationSession(async (id) => {
    cancelled.push(id);
  });
  const s = fakeStream();
  g.begin(s);
  s.resolveId('chatcmpl-2');
  await flush();
  g.stop();
  assert.equal(s.aborted, 1);
  assert.deepEqual(cancelled, ['chatcmpl-2']);
});

test('a request that never gets an id (null) is only aborted', async () => {
  const cancelled = [];
  const g = new GenerationSession(async (id) => {
    cancelled.push(id);
  });
  const s = fakeStream();
  g.begin(s);
  g.stop();
  s.resolveId(null);
  await flush();
  assert.equal(s.aborted, 1);
  assert.deepEqual(cancelled, []);
});

test('stop twice, or when idle, does nothing extra', async () => {
  const cancelled = [];
  const g = new GenerationSession(async (id) => {
    cancelled.push(id);
  });
  g.stop();
  assert.equal(g.state, 'idle');
  const s = fakeStream();
  g.begin(s);
  s.resolveId('a');
  await flush();
  g.stop();
  g.stop();
  assert.equal(s.aborted, 1);
  assert.deepEqual(cancelled, ['a']);
});

test('end returns to idle and a late id of the old stream is ignored', async () => {
  const cancelled = [];
  const g = new GenerationSession(async (id) => {
    cancelled.push(id);
  });
  const old = fakeStream();
  g.begin(old);
  g.stop();
  g.end();
  assert.equal(g.state, 'idle');
  const next = fakeStream();
  g.begin(next);
  old.resolveId('old-id');
  await flush();
  assert.deepEqual(cancelled, [], 'the old stream must not cancel the new one');
  assert.equal(g.state, 'running');
  g.stop(); // the new stream has no id yet: only its own id may ever be cancelled
  assert.deepEqual(cancelled, [], "the old stream's id is not used for the new stream");
  next.resolveId('new-id');
  await flush();
  assert.deepEqual(cancelled, ['new-id']);
});
