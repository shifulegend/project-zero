<script lang="ts">
  import { onDestroy, onMount, tick } from 'svelte';
  import ChatWindow from './lib/ChatWindow.svelte';
  import SettingsPanel from './lib/SettingsPanel.svelte';
  import WatermarkPanel from './lib/WatermarkPanel.svelte';
  import ThemeToggle from './lib/ThemeToggle.svelte';
  import ModelInfoPanel from './lib/ModelInfoPanel.svelte';
  import ModelsPanel from './lib/ModelsPanel.svelte';
  import { downloads, announcement, runningSummary } from './lib/downloads';
  import UpdateBanner from './lib/UpdateBanner.svelte';
  import AsciiLogo from './lib/AsciiLogo.svelte';
  import { fetchConfig, loadModel } from './lib/api';
  import { errorText } from './lib/errors';
  import { loadSettings, saveSettings, clearSavedSettings, defaultsFromConfig, countOverrides } from './lib/settings';
  import type { ServerConfig, Settings } from './lib/types';

  // Everything below is populated from GET /v1/config — the UI carries no
  // default sampling values, limits or branding of its own.
  type Panel = 'settings' | 'watermark' | 'models';
  const TITLES: Record<Panel, string> = {
    settings: 'Settings',
    models: 'Models',
    watermark: 'Watermark check',
  };
  const drawerTitle = (p: Panel | null): string => TITLES[p ?? 'settings'];
  let config: ServerConfig | null = null;
  let settings: Settings | null = null;
  let configError: string | null = null;
  let panel: Panel | null = null;
  let chat: ChatWindow | undefined;
  let drawerEl: HTMLElement | undefined;
  let settingsBtn: HTMLButtonElement | undefined;
  let watermarkBtn: HTMLButtonElement | undefined;
  let modelsBtn: HTMLButtonElement | undefined;

  // A server started without --model is asked again until it has one: quickly while it loads,
  // slowly otherwise (another client may load it).
  const LOADING_POLL_MS = 1000;
  const EMPTY_POLL_MS = 4000;
  let poll: ReturnType<typeof setTimeout> | undefined;
  let useError: string | null = null;

  async function refresh(): Promise<void> {
    clearTimeout(poll);
    const next = await fetchConfig();
    // Limits and defaults come from the model, so the settings are read again once it is in.
    if (!settings || next.model_state?.phase !== config?.model_state?.phase) {
      settings = loadSettings(next);
    }
    config = next;
    schedule();
  }

  function schedule(): void {
    const phase = config?.model_state?.phase;
    if (!phase || phase === 'ready') return;
    const wait = phase === 'loading' ? LOADING_POLL_MS : EMPTY_POLL_MS;
    poll = setTimeout(() => void refresh().catch(schedule), wait);
  }

  async function use(ref: string): Promise<void> {
    useError = null;
    try {
      await loadModel(ref);
      closePanel();
      await refresh();
    } catch (e) {
      useError = errorText(e);
    }
  }

  onMount(async () => {
    try {
      await refresh();
      if (config?.ui?.title) document.title = config.ui.title;
    } catch (e) {
      configError = errorText(e);
    }
  });
  onDestroy(() => clearTimeout(poll));

  $: if (config && settings) saveSettings(settings, config);
  $: brand = config?.ui?.title ?? '';
  $: logoAscii = config?.ui?.logo === 'ascii' ? config?.ui?.logo_ascii ?? '' : '';
  $: modelInfo = config?.model ?? null;
  $: overrides = config && settings ? countOverrides(settings, config) : 0;

  async function toggle(name: Panel): Promise<void> {
    panel = panel === name ? null : name;
    if (panel) {
      await tick();
      closeBtn?.focus(); // keyboard users land inside the dialog
    }
  }

  let closeBtn: HTMLButtonElement | undefined;

  // Close the open panel and put focus back on the button that opened it.
  function closePanel(): void {
    const openers = { watermark: watermarkBtn, models: modelsBtn, settings: settingsBtn };
    const opener = openers[panel ?? 'settings'];
    panel = null;
    opener?.focus();
  }

  function onWindowKeydown(e: KeyboardEvent): void {
    if (!panel || e.defaultPrevented) return;
    if (e.key === 'Escape') {
      e.preventDefault();
      closePanel();
    } else if (e.key === 'Tab') {
      trapTab(e);
    }
  }

  // The dialog is modal: Tab and Shift+Tab cycle inside it instead of reaching the page behind.
  function trapTab(e: KeyboardEvent): void {
    const items = drawerEl?.querySelectorAll<HTMLElement>(
      'button, input, select, textarea, a[href], summary'
    );
    // Not disabled, and on screen: the contents of a closed <details> cannot take focus.
    const usable = items
      ? [...items].filter(
          (el) => !(el as HTMLButtonElement).disabled && el.getClientRects().length > 0
        )
      : [];
    if (usable.length === 0) return;
    const first = usable[0];
    const last = usable[usable.length - 1];
    const active = document.activeElement;
    if (e.shiftKey && (active === first || !drawerEl?.contains(active))) {
      e.preventDefault();
      last.focus();
    } else if (!e.shiftKey && (active === last || !drawerEl?.contains(active))) {
      e.preventDefault();
      first.focus();
    }
  }

  function resetSettings(): void {
    clearSavedSettings();
    settings = defaultsFromConfig(config);
  }
</script>

<svelte:window on:keydown={onWindowKeydown} />

<div class="shell">
  <header class="topbar">
    <h1 class="brand">
      {#if logoAscii}
        <span class="brand-logo"><AsciiLogo rows={logoAscii} label={brand} size="sm" /></span>
      {/if}
      <span class="brand-name" class:with-logo={logoAscii}>{brand}</span>
    </h1>
    <div class="topbar-actions">
      <button class="icon-btn" on:click={() => chat?.clearConversation()} title="Start a new conversation" disabled={!settings}>New chat</button>
      <button
        class="icon-btn"
        bind:this={settingsBtn}
        class:active={panel === 'settings'}
        on:click={() => toggle('settings')}
        aria-expanded={panel === 'settings'}
        title="Generation settings"
        disabled={!settings}
      >
        Settings{#if overrides}<span class="badge" title="{overrides} setting(s) differ from the server defaults">{overrides}</span>{/if}
      </button>
      {#if config?.features?.watermark}
        <button
          class="icon-btn"
          bind:this={watermarkBtn}
          class:active={panel === 'watermark'}
          on:click={() => toggle('watermark')}
          aria-expanded={panel === 'watermark'}
          title="Check text for this server's watermark">Watermark</button
        >
      {/if}
      <ThemeToggle />
    </div>
  </header>

  {#if config && ((panel === 'settings' && settings) || panel === 'watermark' || panel === 'models')}
    <!-- Panels are an overlay (drawer on wide screens, full-height sheet on narrow ones), so
         opening one never moves or shrinks the chat underneath. -->
    <button
      class="backdrop"
      type="button"
      tabindex="-1"
      aria-label="Close panel"
      on:click={closePanel}
    ></button>
    <aside
      class="drawer"
      class:wide={panel === 'models'}
      bind:this={drawerEl}
      role="dialog"
      aria-modal="true"
      aria-labelledby="drawer-title"
    >
      <div class="drawer-head">
        <h2 id="drawer-title">{drawerTitle(panel)}</h2>
        <button class="icon-btn" type="button" bind:this={closeBtn} on:click={closePanel}>
          Close
        </button>
      </div>
      <div class="drawer-body">
        {#if panel === 'settings' && settings && config}
          <SettingsPanel bind:settings {config} onReset={resetSettings} />
        {:else if panel === 'models' && config}
          {#if useError}<p class="boot-error" role="alert">{useError}</p>{/if}
          <ModelsPanel
            canDownload={config.features?.catalog_download === true}
            server={config.model_state}
            onUse={use}
          />
        {:else if panel === 'watermark' && config}
          <WatermarkPanel {config} defaultKey={settings?.watermark_key ?? ''} />
        {/if}
      </div>
    </aside>
  {/if}

  <!-- Phase changes of downloads (and nothing else) are spoken here, whether or not the Models
       drawer is open. -->
  <div class="sr-only" role="status" aria-live="polite" aria-atomic="true">{$announcement}</div>

  <ModelInfoPanel
    {modelInfo}
    modelState={config?.model_state}
    runtime={config?.runtime ?? null}
    onModels={config?.features?.catalog ? () => toggle('models') : null}
    modelsOpen={panel === 'models'}
    progress={runningSummary($downloads)}
    bind:modelsBtn
  />
  {#if config}<UpdateBanner />{/if}

  <main class="main">
    {#if configError}
      <div class="boot-error" role="alert"><strong>Error:</strong> could not load server configuration ({configError}).</div>
    {:else if settings && config}
      <ChatWindow
        bind:this={chat}
        {settings}
        {config}
        {brand}
        {logoAscii}
        visionCapable={modelInfo?.vision === true}
        modelState={config.model_state}
        onChooseModel={config.features?.catalog ? () => toggle('models') : null}
      />
    {/if}
  </main>
</div>

<style>
  :global(:root) {
    --bg: #f7f8fa;
    --panel: #ffffff;
    --border: #d8dce3;
    --text: #1a1d23;
    --text-dim: #5b6270;
    --accent: #176b49;
    --accent-contrast: #ffffff;
    --user-bubble: #eef1f5;
    --code-bg: #eef0f3;
  }

  :global(:root[data-theme='dark']) {
    --bg: #0b0d12;
    --panel: #12151c;
    --border: #262b36;
    --text: #e6e8ee;
    --text-dim: #8b93a3;
    --accent: #7ee2a8;
    --accent-contrast: #0b0d12;
    --user-bubble: #1a1e27;
    --code-bg: #0d1b14;
  }

  @media (prefers-color-scheme: dark) {
    :global(:root:not([data-theme='light'])) {
      --bg: #0b0d12;
      --panel: #12151c;
      --border: #262b36;
      --text: #e6e8ee;
      --text-dim: #8b93a3;
      --accent: #7ee2a8;
      --accent-contrast: #0b0d12;
      --user-bubble: #1a1e27;
      --code-bg: #0d1b14;
    }
  }

  :global(html, body) {
    margin: 0;
    height: 100%;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
  }

  /* Links in every component follow the theme; the browser default blue is unreadable on dark. */
  :global(a) {
    color: var(--accent);
    text-underline-offset: 2px;
  }

  /* !important: component rules like .send-btn { cursor: pointer } are more specific. */
  :global(button:disabled) {
    opacity: 0.45 !important;
    cursor: not-allowed !important;
  }

  :global(#app) {
    height: 100%;
  }

  .shell {
    display: flex;
    flex-direction: column;
    height: 100vh;
  }

  .topbar {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    align-items: center;
    justify-content: space-between;
    padding: 0.75rem 1.25rem;
    border-bottom: 1px solid var(--border);
    background: var(--panel);
  }

  .brand {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    margin: 0;
    font-weight: 600;
    font-size: 1.05rem;
  }

  /* With a block wordmark the name is spoken by the logo's label, so the text is only shown
     where the 5px wordmark would blur into speckles (narrow screens). */
  .brand-name.with-logo {
    display: none;
  }

  @media (max-width: 639px) {
    .brand-logo {
      display: none;
    }
    .brand-name.with-logo {
      display: inline;
    }
  }

  /* Touch-sized targets on phones, tablets and any coarse pointer. */
  @media (pointer: coarse), (max-width: 768px) {
    :global(button) {
      min-height: 44px;
    }
  }

  .topbar-actions {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.5rem;
  }

  .icon-btn {
    background: transparent;
    border: 1px solid var(--border);
    color: var(--text);
    border-radius: 6px;
    padding: 0.4rem 0.7rem;
    font-size: 0.85rem;
    cursor: pointer;
  }

  .icon-btn.active {
    border-color: var(--accent);
  }

  @media (hover: hover) {
    .icon-btn:hover:not(:disabled) {
      border-color: var(--accent);
    }
  }

  .badge {
    display: inline-block;
    margin-left: 0.35rem;
    min-width: 1.1rem;
    padding: 0 0.25rem;
    border-radius: 4px;
    background: var(--accent);
    color: var(--accent-contrast);
    font-size: 0.7rem;
    font-family: ui-monospace, Menlo, Consolas, monospace;
    text-align: center;
  }

  .backdrop {
    position: fixed;
    inset: 0;
    z-index: 20;
    border: 0;
    padding: 0;
    background: rgba(0, 0, 0, 0.35);
    cursor: default;
  }

  .drawer {
    position: fixed;
    top: 0;
    right: 0;
    bottom: 0;
    z-index: 21;
    display: flex;
    flex-direction: column;
    width: min(36rem, 100vw);
    background: var(--panel);
    border-left: 1px solid var(--border);
    box-shadow: -8px 0 24px rgba(0, 0, 0, 0.25);
  }

  .drawer-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    padding: 0.75rem 1.25rem;
    border-bottom: 1px solid var(--border);
  }

  .drawer-head h2 {
    margin: 0;
    font-size: 1rem;
  }

  /* The body scrolls on its own; the shadows at its edges appear only while there is more to
     scroll to (the cover layers use background-attachment: local and hide them at the ends). */
  .drawer-body {
    flex: 1;
    min-height: 0;
    overflow-y: auto;
    overscroll-behavior: contain;
    background:
      linear-gradient(var(--panel) 30%, transparent) top / 100% 2.5rem no-repeat local,
      linear-gradient(transparent, var(--panel) 70%) bottom / 100% 2.5rem no-repeat local,
      linear-gradient(rgba(0, 0, 0, 0.22), transparent) top / 100% 0.6rem no-repeat scroll,
      linear-gradient(transparent, rgba(0, 0, 0, 0.22)) bottom / 100% 0.6rem no-repeat scroll;
    background-color: var(--panel);
  }

  /* The model list has tables and long names: more room on a desktop. */
  .drawer.wide {
    width: min(52rem, 100vw);
  }

  .sr-only {
    position: absolute;
    width: 1px;
    height: 1px;
    overflow: hidden;
    clip: rect(0 0 0 0);
    white-space: nowrap;
  }

  @media (max-width: 767px) {
    .drawer {
      width: 100vw;
      border-left: 0;
    }
  }

  .boot-error {
    margin: auto;
    color: #e5484d;
    font-size: 0.9rem;
  }

  .main {
    flex: 1;
    min-height: 0;
    display: flex;
    flex-direction: column;
  }
</style>
