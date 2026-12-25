<script lang="ts">
  // One catalogue model: facts as words (size, support, licence), the file recommended for this
  // machine with a Download button, and every other file in a real table.
  import {
    diskText,
    fitText,
    formatBytes,
    formatParams,
    otherVariants,
    recommendedVariant,
    supportText,
  } from './catalog';
  import { safeHttpsUrl } from './safeUrl';
  import type { CatalogModel, CatalogVariant } from './types';

  export let model: CatalogModel;
  export let canDownload: boolean;
  export let busy: boolean;
  export let onDownload: (ref: string) => void;

  $: rec = recommendedVariant(model);
  $: others = otherVariants(model);
  $: licenseUrl = safeHttpsUrl(model.license.url);
  $: installedAny = model.variants.some((v) => v.installed);

  function why(v: CatalogVariant): string {
    return [fitText(v), diskText(v)].filter(Boolean).join('; ');
  }
</script>

<article class="model" aria-labelledby="m-{model.id}">
  <div class="head">
    <h4 id="m-{model.id}">{model.name}</h4>
    <span class="facts">
      {formatParams(model.params)} parameters
      {#if model.context_length}· {model.context_length} tokens of context{/if}
    </span>
  </div>
  <div class="meta small-text">
    <span class="badge">{supportText(model.support)}</span>
    {#each model.tags as t}<span class="tag">{t}</span>{/each}
    <span>
      Licence:
      {#if licenseUrl}
        <a href={licenseUrl} target="_blank" rel="noopener noreferrer"
          >{model.license.spdx || 'see source'}</a
        >
      {:else}
        {model.license.spdx || 'not stated'}
      {/if}
    </span>
    {#if model.gated}<span>Gated: the server needs HF_TOKEN to download it.</span>{/if}
  </div>
  {#if rec}
    <p class="rec">
      Recommended for your RAM: <strong>{rec.quant}</strong>
      · {formatBytes(rec.bytes)} · {fitText(rec)}
      {#if diskText(rec)}· {diskText(rec)}{/if}
    </p>
    {#if rec.installed}
      <p class="small-text">
        <strong>Downloaded.</strong> Use it with <code>pz run {rec.ref} --server</code>
      </p>
    {:else}
      <button
        type="button"
        class="dl-btn"
        disabled={!canDownload || busy}
        title={canDownload ? '' : 'Downloads are turned off on this server'}
        on:click={() => onDownload(rec.ref)}
      >
        Download {rec.quant} ({formatBytes(rec.bytes)})
      </button>
    {/if}
  {/if}
  {#if others.length > 0}
    <details class="others">
      <summary>Other quants ({others.length})</summary>
      <table>
        <caption class="sr-only">Other files of {model.name}</caption>
        <thead>
          <tr>
            <th scope="col">Quant</th>
            <th scope="col">Size</th>
            <th scope="col">Fit on this machine</th>
            <th scope="col">Download</th>
          </tr>
        </thead>
        <tbody>
          {#each others as v (v.quant)}
            <tr>
              <th scope="row">{v.quant}</th>
              <td>{formatBytes(v.bytes)}</td>
              <td>{why(v)}</td>
              <td>
                {#if v.installed}
                  Downloaded
                {:else}
                  <button
                    type="button"
                    class="small"
                    disabled={!canDownload || busy}
                    aria-label="Download {model.name} {v.quant}"
                    on:click={() => onDownload(v.ref)}>Download</button
                  >
                {/if}
              </td>
            </tr>
          {/each}
        </tbody>
      </table>
    </details>
  {/if}
  {#if installedAny && !rec?.installed}
    <p class="small-text">Another file of this model is already downloaded.</p>
  {/if}
</article>

<style>
  .model {
    padding: 0.7rem 0;
    border-top: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 0.4rem;
  }
  .head {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    gap: 0.2rem 0.75rem;
  }
  h4 {
    margin: 0;
    font-size: 0.95rem;
  }
  .facts,
  .small-text {
    font-size: 0.8rem;
    color: var(--text-dim);
  }
  .meta {
    display: flex;
    flex-wrap: wrap;
    gap: 0.3rem 0.7rem;
    align-items: center;
  }
  .badge,
  .tag {
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 0 0.35rem;
    font-size: 0.75rem;
    color: var(--text);
  }
  .rec {
    margin: 0;
    font-size: 0.85rem;
  }
  p {
    margin: 0;
  }
  .dl-btn {
    align-self: flex-start;
    background: var(--accent);
    color: var(--accent-contrast);
    border: 1px solid var(--accent);
    border-radius: 6px;
    padding: 0.45rem 0.9rem;
    font-size: 0.85rem;
    cursor: pointer;
  }
  .small {
    background: transparent;
    border: 1px solid var(--border);
    color: var(--text);
    border-radius: 6px;
    padding: 0.3rem 0.6rem;
    font-size: 0.8rem;
    cursor: pointer;
  }
  summary {
    cursor: pointer;
    font-size: 0.85rem;
    min-height: 44px;
    display: flex;
    align-items: center;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.8rem;
    display: block;
    overflow-x: auto;
  }
  th,
  td {
    text-align: left;
    padding: 0.35rem 0.5rem;
    border-bottom: 1px solid var(--border);
    vertical-align: middle;
  }
  .sr-only {
    position: absolute;
    width: 1px;
    height: 1px;
    overflow: hidden;
    clip: rect(0 0 0 0);
    white-space: nowrap;
  }
  code {
    font-size: 0.78rem;
  }
</style>
