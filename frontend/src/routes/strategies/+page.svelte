<script lang="ts">
  import { onMount } from 'svelte';
  import { fetchHealth } from '$lib/api';
  import type { StrategyMetrics } from '$lib/api';
  import { strategies } from '$lib/stores/bot';

  let strategyList: StrategyMetrics[] = $state([
    { name: 'Grid Trading', type: 'market-making', status: 'active', target: 'BTC-PERP', pnl: 0, trades: 0, win_rate: 0 },
    { name: 'Trend Following', type: 'momentum', status: 'active', target: 'ETH-PERP', pnl: 0, trades: 0, win_rate: 0 },
    { name: 'Mean Reversion', type: 'statistical', status: 'active', target: 'SOL-PERP', pnl: 0, trades: 0, win_rate: 0 },
    { name: 'Funding Rate Arb', type: 'arbitrage', status: 'active', target: 'Multi', pnl: 0, trades: 0, win_rate: 0 },
    { name: 'Breakout', type: 'momentum', status: 'paused', target: 'BTC-PERP', pnl: 0, trades: 0, win_rate: 0 },
    { name: 'Pairs Trading', type: 'statistical', status: 'active', target: 'BTC/ETH', pnl: 0, trades: 0, win_rate: 0 },
    { name: 'Volatility Scalp', type: 'scalping', status: 'active', target: 'Multi', pnl: 0, trades: 0, win_rate: 0 }
  ]);

  async function poll() {
    try {
      const h = await fetchHealth();
      if (h.strategies && h.strategies.length > 0) {
        strategyList = h.strategies;
        strategies.set(h.strategies);
      }
    } catch {
      // keep defaults on error
    }
  }

  onMount(() => {
    poll();
    const interval = setInterval(poll, 5000);
    return () => clearInterval(interval);
  });

  function statusColor(s: string): string {
    if (s === 'active') return 'var(--accent-green)';
    if (s === 'paused') return 'var(--text-secondary)';
    if (s === 'error') return 'var(--accent-red)';
    return 'var(--text-secondary)';
  }

  function pnlColor(v: number): string {
    if (v > 0) return 'var(--accent-green)';
    if (v < 0) return 'var(--accent-red)';
    return 'var(--text-secondary)';
  }

  function formatPnl(v: number): string {
    const sign = v >= 0 ? '+' : '';
    return `${sign}$${v.toFixed(2)}`;
  }
</script>

<div class="page">
  <h1 class="page-title">Strategies</h1>
  <p class="subtitle">Active trading strategies and performance</p>

  <div class="strategy-grid">
    {#each strategyList as strat}
      <div class="strategy-card">
        <div class="card-header">
          <h3 class="strat-name">{strat.name}</h3>
          <span class="status-badge" style="color: {statusColor(strat.status)}">
            {strat.status.toUpperCase()}
          </span>
        </div>
        <div class="card-meta">
          <span class="type-tag">{strat.type}</span>
          <span class="target">{strat.target}</span>
        </div>
        <div class="card-stats">
          <div class="stat">
            <span class="stat-label">P&L</span>
            <span class="stat-value" style="color: {pnlColor(strat.pnl)}">{formatPnl(strat.pnl)}</span>
          </div>
          <div class="stat">
            <span class="stat-label">Trades</span>
            <span class="stat-value">{strat.trades}</span>
          </div>
          <div class="stat">
            <span class="stat-label">Win Rate</span>
            <span class="stat-value">{(strat.win_rate * 100).toFixed(1)}%</span>
          </div>
        </div>
      </div>
    {/each}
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

  .strategy-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
    gap: 16px;
  }

  .strategy-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 16px 20px;
  }

  .card-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 8px;
  }

  .strat-name {
    font-size: 1rem;
    font-weight: 600;
  }

  .status-badge {
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 0.06em;
  }

  .card-meta {
    display: flex;
    gap: 8px;
    margin-bottom: 14px;
  }

  .type-tag {
    font-size: 0.7rem;
    padding: 2px 8px;
    border-radius: 4px;
    background: rgba(33, 150, 243, 0.1);
    color: var(--accent-blue);
    font-weight: 500;
  }

  .target {
    font-size: 0.75rem;
    color: var(--text-secondary);
    align-self: center;
  }

  .card-stats {
    display: flex;
    gap: 20px;
    padding-top: 12px;
    border-top: 1px solid var(--border);
  }

  .stat {
    display: flex;
    flex-direction: column;
    gap: 2px;
  }

  .stat-label {
    font-size: 0.65rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-secondary);
  }

  .stat-value {
    font-size: 0.9rem;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
  }
</style>
