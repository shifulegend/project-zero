// The downloads started from the Models panel. They live here, not in the panel, so closing the
// drawer does not stop the polling and the top-bar button can show that something is running.
// The server runs one download at a time; this keeps the list of what was started in this page
// (newest first) and polls the active one every second.
import { get, writable } from 'svelte/store';
import { announce, isActive, newSpeed, updateSpeed } from './catalog';
import type { SpeedState } from './catalog';
import { cancelPull, fetchPull, startPull } from './api';
import { errorText } from './errors';
import type { PullStatus } from './types';

/** A started download as the panel shows it. */
export interface Download extends PullStatus {
  /** What `startPull` was given, so Retry can send it again. */
  request: string;
  speed?: SpeedState;
}

const POLL_MS = 1000;
const KEEP = 6;

export const downloads = writable<Download[]>([]);
/** The sentence for the polite live region: set only when a phase changes. */
export const announcement = writable('');
/** Set when a download reached "ready": the catalogue should be read again (installed flags). */
export const finishedTick = writable(0);
/** A refusal to start (not a job): shown in the panel. */
export const startError = writable('');

let timer: ReturnType<typeof setInterval> | undefined;

function stamp(prev: Download | undefined, next: PullStatus, request: string): Download {
  let speed = prev?.speed ?? newSpeed(next.bytes_done, Date.now());
  if (prev) speed = updateSpeed(speed, next.bytes_done, Date.now());
  return { ...next, request, speed };
}

function put(next: PullStatus, request: string): void {
  let said = '';
  downloads.update((list) => {
    const i = list.findIndex((d) => d.job === next.job);
    const prev = i >= 0 ? list[i] : undefined;
    said = announce(prev?.phase, next);
    const d = stamp(prev, next, prev?.request ?? request);
    if (prev && !isActive(prev.phase) && prev.phase === next.phase) return list;
    const rest = list.filter((x) => x.job !== next.job);
    return [d, ...rest].slice(0, KEEP);
  });
  if (said) announcement.set(said);
  if (next.phase === 'ready') finishedTick.update((n) => n + 1);
}

function lost(job: string): void {
  downloads.update((list) =>
    list.map((d) =>
      d.job === job
        ? { ...d, phase: 'failed', error: 'The server no longer knows this download. Press Retry.' }
        : d
    )
  );
}

async function pollOnce(): Promise<void> {
  const active = get(downloads).filter((d) => isActive(d.phase));
  if (active.length === 0) {
    stopPolling();
    return;
  }
  for (const d of active) {
    try {
      const s = await fetchPull(d.job);
      if (s) put(s, d.request);
      else lost(d.job);
    } catch {
      // A missed poll (the server is busy or restarting): the next one tries again.
    }
  }
}

function startPolling(): void {
  if (timer === undefined) timer = setInterval(() => void pollOnce(), POLL_MS);
}

function stopPolling(): void {
  if (timer !== undefined) clearInterval(timer);
  timer = undefined;
}

/** Starts (or retries) a download of `model`: a catalogue id[:QUANT] or owner/repo[:quant]. */
export async function beginDownload(model: string): Promise<void> {
  startError.set('');
  let r;
  try {
    r = await startPull(model);
  } catch (e) {
    startError.set(errorText(e));
    return;
  }
  if ('error' in r) {
    startError.set(r.error);
    return;
  }
  const job = 'job' in r ? r.job : r.busy;
  if ('busy' in r) startError.set('Another download is already running; it is shown below.');
  const s = await fetchPull(job).catch(() => null);
  if (s) put(s, model);
  startPolling();
}

export async function cancelDownload(job: string): Promise<void> {
  const s = await cancelPull(job).catch(() => null);
  if (s) put(s, '');
}

/** Removes a finished download from the list. */
export function dismissDownload(job: string): void {
  downloads.update((list) => list.filter((d) => d.job !== job || isActive(d.phase)));
}

/** How many downloads are running (the top-bar badge). */
export function activeCount(list: Download[]): number {
  return list.filter((d) => isActive(d.phase)).length;
}
