<script lang="ts">
  import { onMount } from 'svelte';
  import PositionTable from '$lib/components/PositionTable.svelte';
  import { fetchPositions } from '$lib/api';
  import type { Position } from '$lib/api';
  import { positions } from '$lib/stores/bot';

  let positionList: Position[] = $state([]);

  async function poll() {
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
    const interval = setInterval(poll, 3000);
    return () => clearInterval(interval);
  });
</script>

<div class="page">
  <h1 class="page-title">Positions</h1>
  <p class="subtitle">All open positions across strategies</p>
  <PositionTable positions={positionList} />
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
</style>
