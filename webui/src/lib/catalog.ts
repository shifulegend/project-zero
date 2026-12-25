// Pure logic of the Models panel: grouping and filtering the catalogue, the sentences about fit,
// progress and phases, and checks on what the person types. No DOM, no fetch:
// tests/catalog.test.mjs runs it under node. Sizes are decimal (1 GB = 10^9 bytes), as the hub
// and `pz catalog` show them.
import type {
  CatalogFamily,
  CatalogModel,
  CatalogVariant,
  PullPhase,
  PullStatus,
  SupportLevel,
} from './types';

const GB = 1e9;
const MB = 1e6;

/** "4.9 GB", "145 MB", "980 KB"; "unknown" for a missing or negative number. */
export function formatBytes(n: number | null | undefined): string {
  if (typeof n !== 'number' || !Number.isFinite(n) || n < 0) return 'unknown';
  if (n >= GB) return `${(n / GB).toFixed(1)} GB`;
  if (n >= MB) return `${Math.round(n / MB)} MB`;
  return `${Math.max(0, Math.round(n / 1e3))} KB`;
}

/** A whole number of GB (at least 1) for a "needs about" figure, or MB under 1 GB. */
function roughBytes(n: number): string {
  if (n >= GB) return `${Math.max(1, Math.round(n / GB))} GB`;
  return `${Math.max(1, Math.round(n / MB))} MB`;
}

/** "1.7B", "135M", "?" */
export function formatParams(n: number | null | undefined): string {
  if (typeof n !== 'number' || !(n > 0)) return '?';
  if (n >= 1e9) return `${+(n / 1e9).toFixed(1)}B`;
  return `${Math.round(n / 1e6)}M`;
}

/** The fit of one file as a sentence with the numbers: never colour alone. */
export function fitText(v: CatalogVariant): string {
  const need = roughBytes(v.fit.need_bytes);
  const free = v.fit.free_bytes;
  if (v.fit.state === 'unknown' || free === null || free <= 0)
    return `needs about ${need} (free memory could not be read)`;
  if (v.fit.state === 'fits') return `fits (needs about ${need} of ${roughBytes(free)} free)`;
  if (v.fit.state === 'tight') return `tight (needs about ${need} of ${roughBytes(free)} free)`;
  return `too large (needs about ${need}, only ${roughBytes(free)} free)`;
}

/** Extra words when the file would not fit on the disk (empty when it fits or it is not known). */
export function diskText(v: CatalogVariant): string {
  return v.fit.disk_ok === false ? 'not enough free disk space' : '';
}

/** The variant a model recommends for this machine, or the first one. */
export function recommendedVariant(m: CatalogModel): CatalogVariant | undefined {
  return m.variants.find((v) => v.recommended) ?? m.variants[0];
}

/** The model's other files, smallest first. */
export function otherVariants(m: CatalogModel): CatalogVariant[] {
  const rec = recommendedVariant(m);
  return m.variants.filter((v) => v !== rec).sort((a, b) => a.bytes - b.bytes);
}

/** "Recommended for your RAM: Q4_K_M · 4.9 GB · fits (needs about 6 GB of 15 GB free)" */
export function recommendedLine(m: CatalogModel): string {
  const v = recommendedVariant(m);
  if (!v) return 'No files listed';
  return `Recommended for your RAM: ${v.quant} · ${formatBytes(v.bytes)} · ${fitText(v)}`;
}

const SUPPORT_TEXT: Record<SupportLevel, string> = {
  tested: 'Tested with pz',
  expected: 'Expected to work',
  unknown: 'Not tested',
};

/** The support badge as text (the badge is never colour only). */
export function supportText(s: SupportLevel | string): string {
  return SUPPORT_TEXT[s as SupportLevel] ?? SUPPORT_TEXT.unknown;
}

/** Families narrowed to what `query` finds: a family matches by name, id or vendor (all its models
 * stay), else only its matching models stay. Empty families are dropped. Case-insensitive; every
 * word of the query must match somewhere in the model's or family's text. */
export function filterFamilies(families: CatalogFamily[], query: string): CatalogFamily[] {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  if (words.length === 0) return families;
  const hit = (text: string): boolean => words.every((w) => text.includes(w));
  const out: CatalogFamily[] = [];
  for (const f of families) {
    const famText = `${f.id} ${f.name} ${f.vendor} ${f.arch}`.toLowerCase();
    const models = hit(famText)
      ? f.models
      : f.models.filter((m) =>
          hit(
            [famText, m.id, m.name, m.repo, m.tags.join(' '), formatParams(m.params)]
              .join(' ')
              .toLowerCase()
          )
        );
    if (models.length > 0) out.push({ ...f, models });
  }
  return out;
}

/** Every downloaded file with the model it belongs to. */
export function installedFiles(
  families: CatalogFamily[]
): { model: CatalogModel; variant: CatalogVariant }[] {
  const out: { model: CatalogModel; variant: CatalogVariant }[] = [];
  for (const f of families)
    for (const m of f.models)
      for (const v of m.variants) if (v.installed) out.push({ model: m, variant: v });
  return out;
}

const REF_SEG = '[A-Za-z0-9_][A-Za-z0-9._-]{0,95}';
const REF_RE = new RegExp(`^${REF_SEG}/${REF_SEG}(:[A-Za-z0-9._-]{1,40})?$`);

/** True for `owner/repo` or `owner/repo:quant` (what pz pull takes; the server checks it again). */
export function looksLikeRef(text: string): boolean {
  return REF_RE.test(text.trim());
}

/** The copyable command that downloads `ref`; only for a reference that passed looksLikeRef. */
export function pullCommand(ref: string): string {
  return `pz pull ${ref.trim()}`;
}

/** A path as one shell word: single-quoted when it has anything but safe characters. */
export function shellWord(path: string): string {
  if (/^[A-Za-z0-9_./:@%+=,-]+$/.test(path)) return path;
  return `'${path.replace(/'/g, `'\\''`)}'`;
}

/** The command that serves a downloaded file. */
export function runCommand(path: string): string {
  return `pz --server --model ${shellWord(path)}`;
}

export function isActive(phase: PullPhase): boolean {
  return phase === 'resolving' || phase === 'downloading' || phase === 'verifying';
}

const PHASE_TEXT: Record<PullPhase, string> = {
  resolving: 'Looking up the file…',
  downloading: 'Downloading',
  verifying: 'Checking the file',
  ready: 'Ready',
  failed: 'Failed',
  cancelled: 'Cancelled',
};

export function phaseText(phase: PullPhase): string {
  return PHASE_TEXT[phase] ?? phase;
}

/** 0..100 when the total size is known, else null (an indeterminate bar). */
export function percent(
  j: Pick<PullStatus, 'bytes_done' | 'bytes_total' | 'phase'>
): number | null {
  if (j.phase === 'ready') return 100;
  if (!(j.bytes_total > 0)) return null;
  return Math.min(100, Math.max(0, Math.floor((j.bytes_done / j.bytes_total) * 100)));
}

/** "42%, 2.1 of 4.9 GB" (aria-valuetext of the progress bar), or "2.1 GB so far" with no total. */
export function progressText(j: Pick<PullStatus, 'bytes_done' | 'bytes_total' | 'phase'>): string {
  const p = percent(j);
  if (p === null) return `${formatBytes(j.bytes_done)} so far`;
  return `${p}%, ${formatBytes(j.bytes_done)} of ${formatBytes(j.bytes_total)}`;
}

/** Smoothed download speed: feed it (bytes, time) samples. */
export interface SpeedState {
  bytes: number;
  at: number;
  rate: number; // bytes per second, 0 = not known yet
}

export function newSpeed(bytes: number, at: number): SpeedState {
  return { bytes, at, rate: 0 };
}

/** The state after a new sample: an exponential average (a download's speed jumps around). */
export function updateSpeed(s: SpeedState, bytes: number, at: number): SpeedState {
  const dt = (at - s.at) / 1000;
  if (dt < 0.2) return s;
  if (bytes < s.bytes) return { bytes, at, rate: 0 }; // a restart: begin again
  const inst = (bytes - s.bytes) / dt;
  return { bytes, at, rate: s.rate > 0 ? 0.7 * s.rate + 0.3 * inst : inst };
}

/** "12 MB/s, about 3 min left" ("about 40 s left", "about 1 h 5 min left"), or ''. */
export function speedText(s: SpeedState | undefined, done: number, total: number): string {
  if (!s || !(s.rate > 0)) return '';
  const rate = `${formatBytes(s.rate)}/s`;
  if (!(total > done)) return rate;
  const secs = Math.ceil((total - done) / s.rate);
  return `${rate}, about ${durationText(secs)} left`;
}

export function durationText(secs: number): string {
  if (secs < 90) return `${Math.max(1, Math.round(secs))} s`;
  const min = Math.round(secs / 60);
  if (min < 90) return `${min} min`;
  return `${Math.floor(min / 60)} h ${min % 60} min`;
}

/** What a screen reader hears when a download changes phase; '' when nothing should be said. */
export function announce(
  prev: PullPhase | undefined,
  j: Pick<PullStatus, 'phase' | 'model'>
): string {
  if (prev === j.phase) return '';
  switch (j.phase) {
    case 'downloading':
      return prev === undefined || prev === 'resolving' ? `Downloading ${j.model}` : '';
    case 'verifying':
      return `Checking ${j.model}`;
    case 'ready':
      return `${j.model} is ready`;
    case 'failed':
      return `Download of ${j.model} failed`;
    case 'cancelled':
      return `Download of ${j.model} cancelled`;
    default:
      return '';
  }
}

/** The sentence under a failed download: the server's own wording (it names the fix). */
export function failureText(j: Pick<PullStatus, 'error'>): string {
  return j.error && j.error.trim() ? j.error : 'The download stopped. Press Retry to continue.';
}

/** The query string of a cancel/status call: the id is only ever [A-Za-z0-9._-]. */
export function jobQuery(id: string): string {
  return `job=${encodeURIComponent(id)}`;
}
