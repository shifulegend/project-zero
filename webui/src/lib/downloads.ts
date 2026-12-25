// The downloads the server knows. They live here, not in the panel, so closing the drawer does
// not stop the polling and the Models button can show that something is running. Every download
// runs at once; this keeps the list (newest first), polls while any is running, and reads the
// whole list back on page load (restoreDownloads).
import { get, writable } from 'svelte/store';
import { announce, isActive, newSpeed, percent, updateSpeed } from './catalog';
import type { SpeedState } from './catalog';
import { cancelPull, fetchPull, listPulls, startPull } from './api';
import { errorText } from './errors';
import type { PullStatus } from './types';

/** A started download as the panel shows it. */
export interface Download extends PullStatus {
  /** What `startPull` was given, so Retry can send it again. */
  request: string;
  speed?: SpeedState;
}

const POLL_MS = 1000;
const KEEP = 64;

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

/** Reads every download the server knows (after a reload, the rows show the same states). */
export async function restoreDownloads(): Promise<void> {
  const list = await listPulls().catch(() => []);
  for (const s of [...list].reverse()) put(s, s.ref);
  if (get(downloads).some((d) => isActive(d.phase))) startPolling();
}

/** Starts, resumes or retries the download of a catalogue file (`pull` is id:QUANT). A full
 * disk gives the server's own sentence in startError. */
export async function beginDownload(pull: string): Promise<void> {
  startError.set('');
  let r;
  try {
    r = await startPull(pull);
  } catch (e) {
    startError.set(errorText(e));
    return;
  }
  if ('error' in r) {
    startError.set(r.error);
    return;
  }
  const s = await fetchPull(r.job).catch(() => null);
  if (s) put(s, pull);
  startPolling();
}

/** Stops a running download (its partial file stays for Resume). */
export async function cancelDownload(job: string): Promise<void> {
  const s = await cancelPull(job).catch(() => null);
  if (s) put(s, '');
}

/** The running downloads for the Models button: "34%" (of all of them together) and the sentence
 * that describes it. */
export function runningSummary(list: Download[]): { short: string; text: string } | null {
  const active = list.filter((x) => isActive(x.phase));
  if (active.length === 0) return null;
  const known = active.every((x) => x.bytes_total > 0);
  const sum = (f: (x: Download) => number) => active.reduce((n, x) => n + f(x), 0);
  const p = percent({
    phase: 'downloading',
    bytes_done: sum((x) => x.bytes_done),
    bytes_total: known ? sum((x) => x.bytes_total) : 0,
  });
  const short = p === null ? '…' : `${p}%`;
  const what = active.length === 1 ? active[0]!.model : `${active.length} models`;
  return { short, text: `Downloading ${what}${p === null ? '' : `, ${p}%`}` };
}
