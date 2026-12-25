<script lang="ts">
  // The Models drawer (issue #150, section 3.6): one line about this computer, a search box that
  // asks the server (the same search as `pz catalog TERM`), a Downloaded toggle, the count, the
  // catalogue by family with one two-line row per model, and the rows that cannot be used here in
  // a Hidden group at the end. Downloads run on the server and queue there (see downloads.ts).
  import { onDestroy, onMount } from 'svelte';
  import { fetchCatalog } from './api';
  import { errorText } from './errors';
  import {
    allModels,
    hiddenCounts,
    hiddenText,
    isHidden,
    jobFor,
    machineLine,
  } from './catalogRow';
  import type { RowJob, Slot } from './catalogRow';
  import {
    downloads,
    beginDownload,
    cancelDownload,
    restoreDownloads,
    startError,
    finishedTick,
  } from './downloads';
  import ModelRow from './ModelRow.svelte';
  import type { CatalogDoc, CatalogFamily, CatalogModel, ModelState } from './types';

  export let canDownload: boolean;
  /** Set on a server started without --model: its rows then offer Use. */
  export let server: ModelState | undefined = undefined;
  export let onUse: (ref: string) => void = () => {};

  const SEARCH_DELAY_MS = 250;
  let full: CatalogDoc | null = null;
  let doc: CatalogDoc | null = null;
  let error = '';
  let query = '';
  let onlyDownloaded = false;
  let loading = true;
  let timer: ReturnType<typeof setTimeout> | undefined;
  let asked = '';

  async function load(q: string): Promise<void> {
    try {
      const d = await fetchCatalog(q);
      if (q !== query.trim()) return; // an older answer arriving late
      doc = d;
      if (q === '') full = d;
      error = '';
    } catch (e) {
      error = errorText(e);
    }
    loading = false;
  }

  onMount(() => {
    void load('');
    void restoreDownloads();
  });
  onDestroy(() => clearTimeout(timer));

  $: {
    const q = query.trim();
    if (q !== asked) {
      asked = q;
      clearTimeout(timer);
      timer = setTimeout(() => void load(q), SEARCH_DELAY_MS);
    }
  }
  // A finished download changes which files are downloaded.
  let lastTick = $finishedTick;
  $: if ($finishedTick !== lastTick) {
    lastTick = $finishedTick;
    void load(query.trim());
  }

  function downloaded(m: CatalogModel): boolean {
    return m.variants.some((v) => v.installed);
  }

  type Shown = { family: CatalogFamily; models: CatalogModel[] };
  function visible(d: CatalogDoc, only: boolean, list: RowJob[]): Shown[] {
    return d.families
      .map((family) => ({
        family,
        models: family.models.filter(
          (m) => !isHidden(m, jobFor(m, list)) && (!only || downloaded(m))
        ),
      }))
      .filter((s) => s.models.length > 0);
  }

  $: shown = doc ? visible(doc, onlyDownloaded, $downloads) : [];
  $: hidden = doc
    ? allModels(doc.families).filter(
        (m) => isHidden(m, jobFor(m, $downloads)) && (!onlyDownloaded || downloaded(m))
      )
    : [];
  $: shownCount = shown.reduce((n, s) => n + s.models.length, 0);
  $: total = full ? allModels(full.families).length : 0;
  $: downloadedCount = full ? allModels(full.families).filter(downloaded).length : 0;
  const SOURCES: Record<string, string> = {
    snapshot: 'built into this pz',
  };
  $: source = SOURCES[doc?.source ?? ''] ?? 'a custom list';
  $: made = doc?.generated_at ? doc.generated_at.slice(0, 10) : '';

  function act(slot: Slot, pull: string, job: RowJob | undefined): void {
    if (slot.action === 'stop') {
      if (job) void cancelDownload(job.job);
      return;
    }
    if (slot.action === 'use') onUse(pull);
    else void beginDownload(pull);
  }
</script>

<div class="models">
  {#if doc}<p class="machine">{machineLine(doc)}</p>{/if}
  <label class="search">
    <span>Search name, family or type (ternary, MoE)</span>
    <input type="search" bind:value={query} autocomplete="off" spellcheck="false" />
  </label>
  <div class="bar">
    <button
      type="button"
      class="toggle"
      aria-pressed={onlyDownloaded}
      on:click={() => (onlyDownloaded = !onlyDownloaded)}
      >Downloaded <span aria-hidden="true">{downloadedCount}</span></button
    >
    {#if doc}
      <span class="dim small-text">{shownCount} of {total} models shown</span>
    {/if}
  </div>

  {#if !canDownload}
    <p class="note">
      Downloads are turned off on this server (--no-config-write). You can still browse and copy
      commands.
    </p>
  {/if}
  {#if $startError}<p class="err" role="alert">{$startError}</p>{/if}

  {#if loading}
    <p class="dim">Loading the model list…</p>
  {:else if error}
    <p class="err" role="alert">
      Could not load the model list ({error}). Check that the server is running, then reopen this
      panel.
    </p>
  {:else if doc}
    {#if shown.length === 0 && hidden.length === 0}
      <p>
        No model matches “{query.trim()}”. Try a shorter word. A model that is not in this list
        downloads on the command line: <code>pz pull owner/repo</code>.
      </p>
    {/if}
    {#each shown as s (s.family.id)}
      <section class="family" aria-labelledby="fam-{s.family.id}">
        <h3 id="fam-{s.family.id}">{s.family.name}, {s.family.vendor}</h3>
        {#each s.models as m (m.id)}
          <ModelRow model={m} job={jobFor(m, $downloads)} {canDownload} {server} onAction={act} />
        {/each}
      </section>
    {/each}
    {#if hidden.length > 0}
      <details class="hidden-group">
        <summary>{hiddenText(hiddenCounts(hidden))}</summary>
        {#each hidden as m (m.id)}
          <ModelRow model={m} job={jobFor(m, $downloads)} {canDownload} {server} onAction={act} />
        {/each}
      </details>
    {/if}
    <p class="dim small-text footer">
      Catalogue: {source}{#if made}, made {made}{/if}. A model that is not in this list downloads
      on the command line with <code>pz pull owner/repo</code>.
    </p>
  {/if}
</div>

<style>
  .models {
    padding: 1rem 1.25rem 2rem;
    display: flex;
    flex-direction: column;
    gap: 0.75rem;
  }
  .machine {
    margin: 0;
    font-size: 0.85rem;
  }
  .search {
    display: flex;
    flex-direction: column;
    gap: 0.25rem;
    font-size: 0.8rem;
  }
  input[type='search'] {
    box-sizing: border-box;
    width: 100%;
    min-height: 44px;
    padding: 0.5rem 0.7rem;
    border: 1px solid var(--border);
    border-radius: 6px;
    background: var(--bg);
    color: var(--text);
    font-size: 0.9rem;
  }
  .bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.4rem;
  }
  .toggle {
    background: transparent;
    border: 1px solid var(--border);
    color: var(--text);
    border-radius: 6px;
    padding: 0.3rem 0.7rem;
    font-size: 0.8rem;
    cursor: pointer;
  }
  .toggle[aria-pressed='true'] {
    background: var(--accent);
    color: var(--accent-contrast);
    border-color: var(--accent);
  }
  h3 {
    margin: 0.4rem 0 0.2rem;
    font-size: 0.9rem;
  }
  p {
    margin: 0;
  }
  .dim {
    color: var(--text-dim);
  }
  .small-text {
    font-size: 0.8rem;
  }
  .err {
    color: #e5484d;
    font-size: 0.85rem;
  }
  .note {
    font-size: 0.8rem;
    padding: 0.5rem 0.7rem;
    border: 1px solid var(--border);
    border-radius: 6px;
  }
  .hidden-group > summary {
    cursor: pointer;
    min-height: 24px;
    font-size: 0.85rem;
    padding: 0.3rem 0;
  }
  code {
    font-size: 0.78rem;
  }
  @media (prefers-reduced-motion: reduce) {
    * {
      transition: none !important;
      animation: none !important;
      scroll-behavior: auto !important;
    }
  }
</style>
