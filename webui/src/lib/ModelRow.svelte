<script lang="ts">
  // One catalogue model in two lines: the name (a Details button inside an <h4>) with the one
  // action button, and one sentence from the row's state. The button is the same element in every
  // state (Download, Cancel, Stop, Resume, Retry, Copy run command), so focus never moves. Details
  // holds the facts, the file choice (a radio group when there is more than one file) and the
  // equivalent command. Issue #150, section 3.6.
  import { diskText, fitText, formatBytes, formatParams, percent, progressText } from './catalog';
  import { pullCommand, supportText } from './catalog';
  import { chosenVariant, rowLine, rowSlot, runLine } from './catalogRow';
  import type { RowJob, Slot } from './catalogRow';
  import CopyLine from './CopyLine.svelte';
  import { safeHttpsUrl } from './safeUrl';
  import type { CatalogModel, ModelState } from './types';

  export let model: CatalogModel;
  export let job: RowJob | undefined;
  export let canDownload: boolean;
  export let server: ModelState | undefined = undefined;
  export let onAction: (slot: Slot, pull: string, job: RowJob | undefined) => void;

  let open = false;
  let quant: string | null = null;
  let copied = false;

  $: v = chosenVariant(model, quant, !!server);
  $: slot = v ? rowSlot(model, v, job, canDownload, server) : null;
  $: line = v ? rowLine(model, v, job, server) : 'No files listed.';
  $: showBar = !!job && !!v && job.ref === v.pull && job.phase === 'downloading';
  $: pct = job ? percent(job) : null;
  $: licenseUrl = safeHttpsUrl(model.license.url);
  $: key = model.id.replace(/[^A-Za-z0-9_-]/g, '_');

  async function press(): Promise<void> {
    if (!slot || !v || slot.blocked) return;
    if (slot.action === 'copy') {
      try {
        await navigator.clipboard.writeText(runLine(v));
        copied = true;
        setTimeout(() => (copied = false), 2500);
      } catch {
        open = true; // the command stays readable in Details
      }
      return;
    }
    onAction(slot, v.pull, job);
  }
</script>

<article class="model" aria-labelledby="m-{key}">
  <div class="line1">
    <h4 id="m-{key}">
      <button
        type="button"
        class="name"
        aria-expanded={open}
        aria-controls="d-{key}"
        on:click={() => (open = !open)}
        ><span class="chev" aria-hidden="true">{open ? '▾' : '▸'}</span> {model.name}</button
      >
    </h4>
    {#if slot}
      <button
        type="button"
        class="slot"
        class:primary={slot.action === 'download' || (slot.action === 'use' && !slot.blocked)}
        aria-label={slot.name}
        aria-disabled={slot.blocked ? 'true' : undefined}
        aria-describedby={slot.blocked ? `b-${key}` : undefined}
        title={slot.blocked}
        on:click={press}>{copied ? 'Copied' : slot.label}</button
      >
      {#if slot.blocked}<span id="b-{key}" class="sr-only">{slot.blocked}</span>{/if}
    {/if}
  </div>
  {#if showBar}
    <progress
      max="100"
      value={pct === null ? undefined : pct}
      aria-label="Download of {model.name}"
      aria-valuetext={job ? progressText(job) : ''}
    ></progress>
  {/if}
  <p class="line2">{line}</p>

  <div id="d-{key}" class="details" hidden={!open}>
    <ul class="facts">
      <li>
        {formatParams(model.params)} parameters{#if model.context_length}, {model.context_length}
          tokens of context{/if}.
      </li>
      {#if v}
        <li>Memory: {fitText(v)}{#if diskText(v)}; {diskText(v)}{/if}.</li>
        <li>Processor: {v.cpu_note ?? 'runs at full speed here'}.</li>
      {/if}
      {#if model.tags.length}<li>Type: {model.tags.join(', ')}.</li>{/if}
      <li>
        Licence:
        {#if licenseUrl}
          <a href={licenseUrl} target="_blank" rel="noopener noreferrer"
            >{model.license.spdx || 'see source'}</a
          >.
        {:else}
          {model.license.spdx || 'not stated'}.
        {/if}
      </li>
      <li>Status: {supportText(model.support)}.</li>
      <li>Source: {model.repo}, at a pinned revision, checked against its SHA-256.</li>
    </ul>
    {#if model.variants.length > 1}
      <fieldset>
        <legend>File</legend>
        {#each model.variants as f (f.quant)}
          <label>
            <input
              type="radio"
              name="f-{key}"
              value={f.quant}
              checked={v?.quant === f.quant}
              on:change={() => (quant = f.quant)}
            />
            {f.quant}, {formatBytes(f.bytes)}{#if f.recommended}, recommended here{/if}
            {#if f.installed}(downloaded){/if}
          </label>
        {/each}
      </fieldset>
    {/if}
    {#if v}
      <p class="small-text">Same as:</p>
      <CopyLine
        text={v.installed ? runLine(v) : pullCommand(v.pull)}
        label="Command for {model.name} {v.quant}"
      />
    {/if}
  </div>
</article>

<style>
  .model {
    padding: 0.5rem 0;
    border-top: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 0.25rem;
  }
  .line1 {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
  }
  h4 {
    margin: 0;
    font-size: 0.95rem;
    min-width: 0;
  }
  .name {
    background: transparent;
    border: 0;
    color: var(--text);
    font: inherit;
    font-weight: 600;
    text-align: left;
    padding: 0.25rem 0;
    cursor: pointer;
    overflow-wrap: anywhere;
  }
  .chev {
    display: inline-block;
    width: 1em;
  }
  .slot {
    flex: 0 0 auto;
    background: transparent;
    border: 1px solid var(--border);
    color: var(--text);
    border-radius: 6px;
    padding: 0.3rem 0.7rem;
    font-size: 0.8rem;
    cursor: pointer;
    white-space: nowrap;
  }
  .slot.primary {
    background: var(--accent);
    color: var(--accent-contrast);
    border-color: var(--accent);
  }
  .slot[aria-disabled='true'] {
    opacity: 0.6;
    cursor: not-allowed;
  }
  .line2,
  .small-text,
  .facts {
    margin: 0;
    font-size: 0.8rem;
    color: var(--text-dim);
    overflow-wrap: anywhere;
  }
  progress {
    width: 100%;
  }
  .details {
    display: flex;
    flex-direction: column;
    gap: 0.4rem;
    padding: 0.2rem 0 0.3rem 1em;
  }
  .details[hidden] {
    display: none;
  }
  .facts {
    padding-left: 1rem;
  }
  fieldset {
    border: 1px solid var(--border);
    border-radius: 6px;
    margin: 0;
    padding: 0.3rem 0.6rem;
    font-size: 0.8rem;
    display: flex;
    flex-direction: column;
    gap: 0.2rem;
  }
  label {
    display: flex;
    gap: 0.4rem;
    align-items: center;
    min-height: 24px;
  }
  .sr-only {
    position: absolute;
    width: 1px;
    height: 1px;
    overflow: hidden;
    clip: rect(0 0 0 0);
    white-space: nowrap;
  }
</style>
