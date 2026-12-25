<script lang="ts">
  // The downloads started from this page: name, phase in words, a native progress bar, speed and
  // time left, and what to do next (Cancel, Retry, or how to use the finished file).
  import { downloads, cancelDownload, beginDownload, dismissDownload } from './downloads';
  import {
    failureText,
    isActive,
    percent,
    phaseText,
    progressText,
    runCommand,
    speedText,
  } from './catalog';
  import CopyLine from './CopyLine.svelte';
</script>

{#if $downloads.length > 0}
  <section class="downloads" aria-labelledby="dl-title">
    <h3 id="dl-title">Downloads</h3>
    <ul>
      {#each $downloads as d (d.job)}
        <li class="dl">
          <div class="dl-head">
            <strong>{d.model}</strong>
            <span class="phase">{phaseText(d.phase)}</span>
          </div>
          {#if isActive(d.phase)}
            {@const pct = percent(d)}
            <progress
              max="100"
              value={pct === null ? undefined : pct}
              aria-label="Download of {d.model}"
              aria-valuetext={progressText(d)}
            ></progress>
            <div class="dim small-text">
              {progressText(d)}{#if speedText(d.speed, d.bytes_done, d.bytes_total)}
                · {speedText(d.speed, d.bytes_done, d.bytes_total)}{/if}
            </div>
            <button
              type="button"
              class="small"
              on:click={() => cancelDownload(d.job)}
            >
              Cancel
            </button>
          {:else if d.phase === 'ready'}
            <p class="small-text">
              Downloaded.
              {#if d.path}
                This server cannot switch models while it runs. Restart pz with:
              {:else}
                This server cannot switch models while it runs. Restart pz with
                <code>--model</code> and the file's path (see <code>pz list</code>).
              {/if}
            </p>
            {#if d.path}
              <CopyLine text={runCommand(d.path)} label="Command that serves {d.model}" />
            {/if}
            <button
              type="button"
              class="small"
              on:click={() => dismissDownload(d.job)}
            >
              Dismiss
            </button>
          {:else}
            {#if d.phase === 'failed'}
              <p class="err small-text">{failureText(d)}</p>
            {:else}
              <p class="small-text">
                Stopped at {progressText(d)}. Retry continues from where it stopped.
              </p>
            {/if}
            <div class="actions">
              {#if d.request}
                <button
                  type="button"
                  class="small"
                  on:click={() => beginDownload(d.request)}
                >
                  Retry
                </button>
              {/if}
              <button
              type="button"
              class="small"
              on:click={() => dismissDownload(d.job)}
            >
              Dismiss
            </button>
            </div>
          {/if}
        </li>
      {/each}
    </ul>
  </section>
{/if}

<style>
  .downloads {
    margin-bottom: 1rem;
    padding: 0.75rem;
    border: 1px solid var(--border);
    border-radius: 8px;
  }
  h3 {
    margin: 0 0 0.5rem;
    font-size: 0.9rem;
  }
  ul {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 0.75rem;
  }
  .dl {
    display: flex;
    flex-direction: column;
    gap: 0.35rem;
  }
  .dl-head {
    display: flex;
    justify-content: space-between;
    gap: 0.5rem;
    flex-wrap: wrap;
  }
  .phase {
    font-size: 0.8rem;
    color: var(--text-dim);
  }
  progress {
    width: 100%;
    height: 0.8rem;
    accent-color: var(--accent);
  }
  p {
    margin: 0;
  }
  .small-text {
    font-size: 0.8rem;
  }
  .dim {
    color: var(--text-dim);
  }
  .err {
    color: #e5484d;
  }
  .actions {
    display: flex;
    gap: 0.4rem;
  }
  button.small {
    align-self: flex-start;
    background: transparent;
    border: 1px solid var(--border);
    color: var(--text);
    border-radius: 6px;
    padding: 0.3rem 0.7rem;
    font-size: 0.8rem;
    cursor: pointer;
  }
  code {
    font-size: 0.78rem;
  }
</style>
