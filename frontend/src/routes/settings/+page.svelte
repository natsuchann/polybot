<script lang="ts">
  import { onMount } from 'svelte';
  import { fetchHealth } from '$lib/api';

  let tradingMode = $state('paper');
  let maxExposure = $state(10000);
  let maxPositions = $state(10);

  async function loadSettings() {
    try {
      const h = await fetchHealth();
      tradingMode = h.mode;
    } catch {
      // keep defaults
    }
  }

  onMount(() => {
    loadSettings();
  });
</script>

<div class="page">
  <h1 class="page-title">Settings</h1>
  <p class="subtitle">Bot configuration and risk parameters</p>

  <div class="settings-grid">
    <div class="setting-card">
      <label class="setting-label">Trading Mode</label>
      <div class="setting-value">
        <span class="mode-badge" class:live={tradingMode === 'live'}>
          {tradingMode.toUpperCase()}
        </span>
      </div>
      <p class="setting-desc">
        Current execution mode. Switch between paper and live trading.
      </p>
    </div>

    <div class="setting-card">
      <label class="setting-label">Max Exposure</label>
      <div class="setting-value">
        <span class="mono">${maxExposure.toLocaleString()}</span>
      </div>
      <p class="setting-desc">
        Maximum total portfolio exposure across all strategies.
      </p>
    </div>

    <div class="setting-card">
      <label class="setting-label">Max Positions</label>
      <div class="setting-value">
        <span class="mono">{maxPositions}</span>
      </div>
      <p class="setting-desc">
        Maximum number of concurrent open positions.
      </p>
    </div>
  </div>
</div>

<style>
  .page {
    max-width: 1200px;
  }

  .page-title {
    font-size: 1.5rem;
    margin-bottom: 4px;
  }

  .subtitle {
    font-size: 0.875rem;
    color: var(--text-secondary);
    margin-bottom: 20px;
  }

  .settings-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
    gap: 16px;
  }

  .setting-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 20px;
  }

  .setting-label {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--text-secondary);
    display: block;
    margin-bottom: 8px;
  }

  .setting-value {
    font-size: 1.25rem;
    font-weight: 700;
    margin-bottom: 10px;
  }

  .mono {
    font-family: 'SF Mono', 'Fira Code', 'Cascadia Code', monospace;
    font-variant-numeric: tabular-nums;
  }

  .mode-badge {
    color: var(--accent-blue);
  }

  .mode-badge.live {
    color: var(--accent-green);
  }

  .setting-desc {
    font-size: 0.8rem;
    color: var(--text-secondary);
    line-height: 1.5;
  }
</style>
