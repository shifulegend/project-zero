<script lang="ts">
  import type { ModelInfo, ModelState, Runtime } from './types';

  export let modelInfo: ModelInfo | null = null;
  export let modelState: ModelState | undefined = undefined;
  export let runtime: Runtime | null = null; // GET /v1/config "runtime"
  /** Opens the Models drawer; null hides the button (no catalogue on this server). */
  export let onModels: (() => void) | null = null;
  export let modelsOpen = false;
  /** The running download: "34%" shown beside the name and the sentence that describes it. */
  export let progress: { short: string; text: string } | null = null;
  export let modelsBtn: HTMLButtonElement | undefined = undefined;
</script>

<div class="model-info">
  <span class="dot" class:online={modelInfo}></span>
  {#if modelInfo}
    <span>{modelInfo.id}</span>
    {#if modelInfo.context_length}
      <span class="dim mono">{modelInfo.n_layers}L · d{modelInfo.dim} · ctx {modelInfo.context_length}</span>
    {/if}
    <span class="dim">served by {modelInfo.owned_by}</span>
    {#if runtime}
      <span class="dim mono" title="SIMD backend · threads · attention kernel">{runtime.simd} · {runtime.threads}T · attn {runtime.attention_kernel}</span>
    {/if}
    {#if runtime?.kv_type && runtime.kv_type !== 'f32'}<span class="tag mono" title="Quantized KV cache (--kv-type {runtime.kv_type}): less memory per token, slightly lower accuracy">KV {runtime.kv_type}</span>{/if}
    {#if runtime?.kv_offload}<span class="tag" title="KV cache is disk-backed (--kv-offload): hot pages in RAM, the rest on SSD">KV on disk</span>{/if}
    {#if runtime?.distributed?.length}
      <span class="tag mono" title={runtime.distributed.map((n) => `layers ${n.layers} → ${n.host}:${n.port}`).join('\n')}>
        dist {runtime.distributed.length + 1} nodes
      </span>
    {/if}
    {#if modelInfo.vision}<span class="tag">vision</span>{/if}
    {#if modelInfo.moe}<span class="tag">MoE</span>{/if}
    {#if modelInfo.recurrent}<span class="tag" title="Recurrent state: prompt caching is not used">SSM / recurrent</span>{/if}
    {#if modelInfo.chat_format && modelInfo.chat_format !== 'embedded'}<span class="tag" title="Prompt format (no embedded chat template)">{modelInfo.chat_format} format</span>{/if}
  {:else if modelState?.phase === 'loading'}
    <span role="status">Loading {modelState.name}…</span>
  {:else if modelState?.phase === 'none'}
    <span>No model loaded</span>
  {:else}
    <span class="dim">connecting to server…</span>
  {/if}
  {#if onModels}
    <!-- The one entry point to the catalogue (issue #150, 3.6): its name stays "Models"; a running
         download adds a percentage that is described, not part of the name. -->
    <button
      type="button"
      class="models-btn"
      bind:this={modelsBtn}
      class:active={modelsOpen}
      aria-expanded={modelsOpen}
      aria-describedby={progress ? 'models-progress' : undefined}
      on:click={onModels}
      >Models{#if progress}<span class="pct" aria-hidden="true">{progress.short}</span>{/if}</button
    >
    {#if progress}<span id="models-progress" class="sr-only">{progress.text}</span>{/if}
  {/if}
</div>

<style>
  .model-info {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.35rem 1rem;
    padding: 0.5rem 1.25rem;
    font-size: 0.8rem;
    border-bottom: 1px solid var(--border);
    background: var(--bg);
  }
  .dot {
    width: 0.5rem;
    height: 0.5rem;
    border-radius: 50%;
    background: var(--text-dim);
  }
  .dot.online {
    background: var(--accent);
  }
  .dim {
    color: var(--text-dim);
  }
  .mono {
    font-family: ui-monospace, Menlo, Consolas, monospace;
  }
  .models-btn {
    margin-left: auto;
    background: transparent;
    border: 1px solid var(--border);
    color: var(--text);
    border-radius: 6px;
    padding: 0.2rem 0.7rem;
    font-size: 0.8rem;
    cursor: pointer;
  }
  .models-btn.active {
    border-color: var(--accent);
  }
  .pct {
    margin-left: 0.4rem;
    color: var(--text-dim);
  }
  .sr-only {
    position: absolute;
    width: 1px;
    height: 1px;
    overflow: hidden;
    clip: rect(0 0 0 0);
    white-space: nowrap;
  }
  .tag {
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 0 0.3rem;
    font-size: 0.7rem;
    color: var(--text-dim);
  }
</style>
