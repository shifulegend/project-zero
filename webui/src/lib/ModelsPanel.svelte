<script lang="ts">
  // The Models drawer: search or paste a name, what is downloaded, the catalogue by family, and a
  // custom owner/repo[:quant] to download. Downloads run on the server (see downloads.ts).
  import { onMount } from 'svelte';
  import { fetchCatalog } from './api';
  import { errorText } from './errors';
  import {
    filterFamilies,
    formatBytes,
    installedFiles,
    looksLikeRef,
    pullCommand,
  } from './catalog';
  import { downloads, beginDownload, startError, finishedTick } from './downloads';
  import { isActive } from './catalog';
  import ModelRow from './ModelRow.svelte';
  import DownloadList from './DownloadList.svelte';
  import CopyLine from './CopyLine.svelte';
  import type { CatalogDoc } from './types';

  export let canDownload: boolean;

  let doc: CatalogDoc | null = null;
  let error = '';
  let query = '';
  let custom = '';
  let loading = true;

  async function load(): Promise<void> {
    try {
      doc = await fetchCatalog();
      error = '';
    } catch (e) {
      error = errorText(e);
    }
    loading = false;
  }

  onMount(load);
  // A finished download changes which files are installed.
  let lastTick = $finishedTick;
  $: if ($finishedTick !== lastTick) {
    lastTick = $finishedTick;
    void load();
  }

  $: if (looksLikeRef(query)) custom = query.trim();
  $: shown = doc ? filterFamilies(doc.families, query) : [];
  $: installed = doc ? installedFiles(doc.families) : [];
  $: busy = $downloads.some((d) => isActive(d.phase));
  $: customOk = looksLikeRef(custom);
  const SOURCES: Record<string, string> = {
    snapshot: 'the list built into this pz',
    cache: 'the updated list',
  };
  $: source = SOURCES[doc?.source ?? ''] ?? 'a custom list';

  function start(ref: string): void {
    void beginDownload(ref);
  }
</script>

<div class="models">
  <label class="search">
    <span>Search models</span>
    <input
      type="search"
      bind:value={query}
      placeholder="search, or paste owner/repo[:quant]"
      autocomplete="off"
      spellcheck="false"
    />
  </label>

  {#if !canDownload}
    <p class="note">
      Downloads are turned off on this server (--no-config-write). You can still browse and copy
      commands.
    </p>
  {/if}
  {#if $startError}<p class="err" role="alert">{$startError}</p>{/if}

  <DownloadList />

  {#if loading}
    <p class="dim">Loading the model list…</p>
  {:else if error}
    <p class="err" role="alert">
      Could not load the model list ({error}). Check that the server is running, then reopen this
      panel.
    </p>
  {:else if doc}
    {#if installed.length > 0}
      <section aria-labelledby="inst-title">
        <h3 id="inst-title">Installed</h3>
        <ul class="plain">
          {#each installed as i (i.variant.ref)}
            <li>
              <strong>{i.model.name}</strong> {i.variant.quant} · {formatBytes(i.variant.bytes)}
              <CopyLine
                text="pz run {i.variant.ref} --server"
                label="Command that serves {i.model.name}"
              />
            </li>
          {/each}
        </ul>
      </section>
    {/if}

    <section aria-labelledby="cat-title">
      <h3 id="cat-title">Catalogue</h3>
      <p class="dim small-text">
        From {source}{#if doc.machine.free_ram_bytes}; your free memory is
          {formatBytes(doc.machine.free_ram_bytes)}{/if}{#if doc.machine.free_disk_bytes}, free disk
          {formatBytes(doc.machine.free_disk_bytes)}{/if}.
      </p>
      {#if shown.length === 0}
        <p>
          No model matches “{query}”.
          {#if looksLikeRef(query)}It looks like a Hugging Face name: use Custom below.{:else}Try a
            shorter word, or paste owner/repo.{/if}
        </p>
      {/if}
      {#each shown as f (f.id)}
        <details class="family" open={query.trim() !== ''}>
          <summary>
            <span class="fam-name">{f.name}</span>
            <span class="fam-vendor">{f.vendor}</span>
            <span class="fam-blurb">{f.blurb}</span>
          </summary>
          {#each f.models as m (m.id)}
            <ModelRow model={m} {canDownload} {busy} onDownload={start} />
          {/each}
        </details>
      {/each}
    </section>
  {/if}

  <section aria-labelledby="custom-title">
    <h3 id="custom-title">Custom</h3>
    <p class="dim small-text">
      Any GGUF repository on Hugging Face, as owner/repo or owner/repo:quant.
    </p>
    <div class="custom-row">
      <label>
        <span class="sr-only">Repository, owner/repo[:quant]</span>
        <input
          type="text"
          bind:value={custom}
          placeholder="owner/repo:Q4_K_M"
          autocomplete="off"
          spellcheck="false"
        />
      </label>
      <button
        type="button"
        disabled={!canDownload || busy || !customOk}
        on:click={() => start(custom.trim())}
      >
        Download
      </button>
    </div>
    {#if custom.trim() !== '' && !customOk}
      <p class="small-text">
        Use the form owner/repo or owner/repo:quant, for example
        bartowski/SmolLM2-135M-Instruct-GGUF:Q8_0.
      </p>
    {/if}
    {#if customOk}
      <p class="small-text">Or on the command line:</p>
      <CopyLine text={pullCommand(custom)} label="Command that downloads {custom.trim()}" />
      <p class="small-text">Then serve it with:</p>
      <CopyLine
        text="pz run {custom.trim()} --server"
        label="Command that serves {custom.trim()}"
      />
    {/if}
  </section>
</div>

<style>
  .models {
    padding: 1rem 1.25rem 2rem;
    display: flex;
    flex-direction: column;
    gap: 1rem;
  }
  .search {
    display: flex;
    flex-direction: column;
    gap: 0.25rem;
    font-size: 0.8rem;
  }
  input[type='search'],
  input[type='text'] {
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
  h3 {
    margin: 0 0 0.4rem;
    font-size: 0.95rem;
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
  .plain {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 0.6rem;
    font-size: 0.85rem;
  }
  .family {
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0 0.75rem;
    margin-bottom: 0.6rem;
  }
  .family > summary {
    cursor: pointer;
    min-height: 44px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.1rem 0.7rem;
    padding: 0.4rem 0;
  }
  .fam-name {
    font-weight: 600;
  }
  .fam-vendor {
    font-size: 0.8rem;
    color: var(--text-dim);
  }
  .fam-blurb {
    flex-basis: 100%;
    font-size: 0.8rem;
    color: var(--text-dim);
  }
  .custom-row {
    display: flex;
    gap: 0.5rem;
    align-items: stretch;
  }
  .custom-row label {
    flex: 1;
  }
  .custom-row button {
    background: var(--accent);
    color: var(--accent-contrast);
    border: 1px solid var(--accent);
    border-radius: 6px;
    padding: 0.45rem 0.9rem;
    font-size: 0.85rem;
    cursor: pointer;
  }
  .sr-only {
    position: absolute;
    width: 1px;
    height: 1px;
    overflow: hidden;
    clip: rect(0 0 0 0);
    white-space: nowrap;
  }
  @media (prefers-reduced-motion: reduce) {
    * {
      transition: none !important;
      animation: none !important;
      scroll-behavior: auto !important;
    }
  }
</style>
