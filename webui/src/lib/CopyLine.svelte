<script lang="ts">
  // A command the person can read, select and copy. The button says what happened in words.
  export let text: string;
  export let label: string;
  let state: 'idle' | 'copied' | 'failed' = 'idle';
  let timer: ReturnType<typeof setTimeout> | undefined;

  async function copy(): Promise<void> {
    try {
      await navigator.clipboard.writeText(text);
      state = 'copied';
    } catch {
      state = 'failed';
    }
    clearTimeout(timer);
    timer = setTimeout(() => (state = 'idle'), 2500);
  }
</script>

<div class="copy-line">
  <code aria-label={label}>{text}</code>
  <button type="button" class="small" on:click={copy}>
    {state === 'copied' ? 'Copied' : state === 'failed' ? 'Select the text and copy it' : 'Copy'}
  </button>
</div>

<style>
  .copy-line {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.4rem;
  }
  code {
    flex: 1 1 14rem;
    min-width: 0;
    overflow-wrap: anywhere;
    padding: 0.3rem 0.5rem;
    border: 1px solid var(--border);
    border-radius: 6px;
    background: var(--code-bg);
    font-size: 0.78rem;
    user-select: all;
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
</style>
