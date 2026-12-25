// Pure logic of one row of the Models panel: which file the row acts on, what its one action
// button says and does, the line under the name, and which rows sit in the Hidden group. No DOM,
// no fetch: tests/catalog_row.test.mjs runs it under node. The button is one element in every
// state, so focus never moves when a download starts, stops or ends.
import { failureText, fitText, formatBytes, isActive, progressText } from './catalog.js';
import type { CatalogFamily, CatalogModel, CatalogVariant, PullStatus } from './types.js';

/** What pressing the row's button does. */
export type SlotAction = 'download' | 'cancel' | 'stop' | 'resume' | 'retry' | 'copy';

export interface Slot {
  action: SlotAction;
  /** The visible words ("Download 1.2 GB", "Stop"). */
  label: string;
  /** The accessible name: always the model and, for a download, the size. */
  name: string;
  /** Why the button does nothing here (it stays focusable with aria-disabled); '' when it works. */
  blocked: string;
}

/** The download of one model that the row shows: the newest job for any of its files. */
export type RowJob = Pick<
  PullStatus,
  'job' | 'ref' | 'phase' | 'position' | 'bytes_done' | 'bytes_total' | 'error'
>;

/** The file the row acts on: the one picked in its radio group, else the recommended one. */
export function chosenVariant(m: CatalogModel, quant: string | null): CatalogVariant | undefined {
  return (
    m.variants.find((v) => v.quant === quant) ??
    m.variants.find((v) => v.recommended) ??
    m.variants[0]
  );
}

/** True when the file cannot be used here: too large for the free memory or not run by this
 * processor. Such files stay reachable with "Download anyway". */
export function wontFit(v: CatalogVariant): boolean {
  return v.fit.state === 'too large' || v.cpu === 'no';
}

/** "1st", "2nd", "3rd", "4th", "11th". */
export function ordinal(n: number): string {
  const teen = n % 100 >= 11 && n % 100 <= 13;
  const end = teen ? 'th' : (['th', 'st', 'nd', 'rd'][n % 10] ?? 'th');
  return `${n}${end}`;
}

const OFF = 'Downloads are turned off on this server.';

/** The row's one button, from the chosen file and the row's download (if any). */
export function rowSlot(
  m: CatalogModel,
  v: CatalogVariant,
  job: RowJob | undefined,
  canDownload: boolean
): Slot {
  const size = formatBytes(v.bytes);
  const blocked = canDownload ? '' : OFF;
  if (job && job.ref === v.pull) {
    if (job.phase === 'queued')
      return { action: 'cancel', label: 'Cancel', name: `Cancel download of ${m.name}`, blocked };
    if (isActive(job.phase))
      return { action: 'stop', label: 'Stop', name: `Stop download of ${m.name}`, blocked };
    if (job.phase === 'cancelled')
      return { action: 'resume', label: 'Resume', name: `Resume ${m.name}, ${size}`, blocked };
    if (job.phase === 'failed')
      return { action: 'retry', label: 'Retry', name: `Retry ${m.name}, ${size}`, blocked };
  }
  if (v.installed)
    return {
      action: 'copy',
      label: 'Copy run command',
      name: `Copy the command that runs ${m.name} ${v.quant}`,
      blocked: '',
    };
  const word = wontFit(v) ? 'Download anyway' : 'Download';
  const other = v.recommended ? '' : ` ${v.quant},`;
  return {
    action: 'download',
    label: `${word}${other} ${size}`,
    name: `${word} ${m.name}${other ? ` ${v.quant}` : ''}, ${size}`,
    blocked,
  };
}

/** The sentence under the name: the download's state when there is one, else what the file is. */
export function rowLine(m: CatalogModel, v: CatalogVariant, job: RowJob | undefined): string {
  if (job && job.ref === v.pull) {
    if (job.phase === 'queued')
      return job.position ? `Queued, ${ordinal(job.position)}.` : 'Queued.';
    if (job.phase === 'resolving') return 'Starting the download…';
    if (job.phase === 'downloading') return progressText(job);
    if (job.phase === 'verifying') return 'Checking the file…';
    if (job.phase === 'cancelled')
      return `Stopped. ${formatBytes(job.bytes_done)} of ${formatBytes(v.bytes)} kept.`;
    if (job.phase === 'failed') return `Failed: ${failureText(job)}`;
  }
  if (v.installed) return `Downloaded and verified. Run: ${runLine(v)}`;
  const memory = fitText(v);
  const cpu = v.cpu_note ? ` ${capital(v.cpu_note)}.` : '';
  return `${v.quant}, ${formatBytes(v.bytes)}. Memory: ${memory}.${cpu}`;
}

/** The command that serves a downloaded file. */
export function runLine(v: CatalogVariant): string {
  return `pz run ${v.ref} --server`;
}

function capital(s: string): string {
  return s.charAt(0).toUpperCase() + s.slice(1);
}

/** The newest download of any of the model's files, from the page's list (newest first). */
export function jobFor<T extends RowJob>(m: CatalogModel, list: T[]): T | undefined {
  const refs = new Set(m.variants.map((v) => v.pull));
  return list.find((d) => refs.has(d.ref));
}

/** A row goes in the Hidden group when its recommended file cannot be used here and nothing of
 * it is downloaded or downloading. */
export function isHidden(m: CatalogModel, job: RowJob | undefined): boolean {
  if (job || m.variants.some((v) => v.installed)) return false;
  const rec = chosenVariant(m, null);
  return rec !== undefined && wontFit(rec);
}

export interface HiddenCounts {
  tooLarge: number;
  cpu: number;
}

/** How many rows are hidden and why (a row the processor cannot run counts as cpu). */
export function hiddenCounts(models: CatalogModel[]): HiddenCounts {
  let tooLarge = 0;
  let cpu = 0;
  for (const m of models) {
    const rec = chosenVariant(m, null);
    if (rec?.cpu === 'no') cpu++;
    else tooLarge++;
  }
  return { tooLarge, cpu };
}

/** "Hidden: 2 too large, 1 needs AVX2" ('' when nothing is hidden). */
export function hiddenText(c: HiddenCounts): string {
  const parts: string[] = [];
  if (c.tooLarge > 0) parts.push(`${c.tooLarge} too large`);
  if (c.cpu > 0) parts.push(`${c.cpu} ${c.cpu === 1 ? 'needs' : 'need'} AVX2`);
  return parts.length ? `Hidden: ${parts.join(', ')}` : '';
}

/** Every model of the families, in their order. */
export function allModels(families: CatalogFamily[]): CatalogModel[] {
  return families.flatMap((f) => f.models);
}

/** The one-line machine summary at the top of the panel. */
export function machineLine(doc: {
  machine: { free_ram_bytes: number | null; avx2?: boolean | null };
}): string {
  const ram = doc.machine.free_ram_bytes;
  const mem = ram ? `${formatBytes(ram)} memory free` : 'free memory unknown';
  const avx = doc.machine.avx2;
  const cpu = avx === true ? ', AVX2' : avx === false ? ', no AVX2' : '';
  return `This computer: ${mem}${cpu}.`;
}
