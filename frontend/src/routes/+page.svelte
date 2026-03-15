<script lang="ts">
  import { onMount } from 'svelte';
  import StatCard from '$lib/components/StatCard.svelte';
  import PositionTable from '$lib/components/PositionTable.svelte';
  import { fetchHealth, fetchPositions } from '$lib/api';
  import type { Position, HealthStatus } from '$lib/api';
  import {
    health,
    positions,
    totalPnl,
    exposure,
    circuitBreakerState,
    lastUpdate
  } from '$lib/stores/bot';

  let mode = $state('paper');
  let openPositionCount = $state(0);
  let positionList: Position[] = $state([]);
  let pnl = $state(0);
  let exp = $state(0);
  let status = $state('unknown');
  let cb = $state('closed');

  async function poll() {
    try {
      const h = await fetchHealth();
      status = h.status;
      mode = h.mode;
      pnl = h.total_pnl;
      exp = h.exposure;
      openPositionCount = h.open_positions;
      cb = h.circuit_breaker;

      health.set(h.status);
      totalPnl.set(h.total_pnl);
      exposure.set(h.exposure);
      circuitBreakerState.set(h.circuit_breaker);
      lastUpdate.set(new Date());
    } catch {
      status = 'error';
    }

    try {
      const p = await fetchPositions();
      positionList = p;
      positions.set(p);
    } catch {
      // keep stale data on error
    }
  }

  onMount(() => {
    poll();
    const interval = setInterval(poll, 5000);
    return () => clearInterval(interval);
  });

  function pnlColor(v: number): string {
    if (v > 0) return 'var(--accent-green)';
    if (v < 0) return 'var(--accent-red)';
    return 'var(--text-primary)';
  }

  function statusColor(s: string): string {
    if (s === 'ok') return 'var(--accent-green)';
    if (s === 'error') return 'var(--accent-red)';
    return 'var(--text-secondary)';
  }

  function cbColor(s: string): string {
    if (s === 'closed') return 'var(--accent-green)';
    if (s === 'open') return 'var(--accent-red)';
    return 'var(--accent-blue)';
  }
</script>

<div class="page">
  <h1 class="page-title">Overview</h1>

  <div class="stats-grid">
    <StatCard
      title="Total P&L"
      value="${pnl.toFixed(2)}"
      color={pnlColor(pnl)}
    />
    <StatCard
      title="Exposure"
      value="${exp.toFixed(2)}"
    />
    <StatCard
      title="Open Positions"
      value={openPositionCount}
    />
    <StatCard
      title="Mode"
      value={mode.toUpperCase()}
      color="var(--accent-blue)"
    />
    <StatCard
      title="Status"
      value={status.toUpperCase()}
      color={statusColor(status)}
    />
    <StatCard
      title="Circuit Breaker"
      value={cb.toUpperCase()}
      color={cbColor(cb)}
    />
  </div>

  <section class="section">
    <h2 class="section-title">Open Positions</h2>
    <PositionTable positions={positionList} />
  </section>
</div>

<style>
  .page {
    max-width: 1200px;
  }

  .page-title {
    font-size: 1.5rem;
    margin-bottom: 24px;
  }

  .stats-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
    gap: 16px;
    margin-bottom: 32px;
  }

  .section {
    margin-bottom: 32px;
  }

  .section-title {
    font-size: 1rem;
    color: var(--text-secondary);
    margin-bottom: 12px;
  }
</style>
