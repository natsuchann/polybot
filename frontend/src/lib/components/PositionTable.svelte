<script lang="ts">
  import type { Position } from '$lib/api';

  let { positions = [] }: { positions: Position[] } = $props();

  function formatPnl(value: number): string {
    const sign = value >= 0 ? '+' : '';
    return `${sign}${value.toFixed(2)}`;
  }

  function pnlColor(value: number): string {
    if (value > 0) return 'var(--accent-green)';
    if (value < 0) return 'var(--accent-red)';
    return 'var(--text-secondary)';
  }

  function sideColor(side: string): string {
    return side === 'long' ? 'var(--accent-green)' : 'var(--accent-red)';
  }
</script>

<div class="table-wrapper">
  {#if positions.length === 0}
    <div class="empty">No open positions</div>
  {:else}
    <table>
      <thead>
        <tr>
          <th>Market</th>
          <th>Side</th>
          <th class="num">Qty</th>
          <th class="num">Entry</th>
          <th class="num">Unrealized P&L</th>
          <th class="num">Realized P&L</th>
        </tr>
      </thead>
      <tbody>
        {#each positions as pos}
          <tr>
            <td class="market">{pos.market}</td>
            <td style="color: {sideColor(pos.side)}">{pos.side.toUpperCase()}</td>
            <td class="num mono">{pos.quantity.toFixed(4)}</td>
            <td class="num mono">${pos.entry_price.toFixed(2)}</td>
            <td class="num mono" style="color: {pnlColor(pos.unrealized_pnl)}">
              {formatPnl(pos.unrealized_pnl)}
            </td>
            <td class="num mono" style="color: {pnlColor(pos.realized_pnl)}">
              {formatPnl(pos.realized_pnl)}
            </td>
          </tr>
        {/each}
      </tbody>
    </table>
  {/if}
</div>

<style>
  .table-wrapper {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
  }

  .empty {
    padding: 32px;
    text-align: center;
    color: var(--text-secondary);
    font-size: 0.9rem;
  }

  table {
    width: 100%;
  }

  th {
    padding: 10px 16px;
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--text-secondary);
    text-align: left;
    border-bottom: 1px solid var(--border);
    background: var(--bg-secondary);
  }

  th.num {
    text-align: right;
  }

  td {
    padding: 10px 16px;
    font-size: 0.875rem;
    border-bottom: 1px solid var(--border);
  }

  td.num {
    text-align: right;
  }

  td.mono {
    font-family: 'SF Mono', 'Fira Code', 'Cascadia Code', monospace;
    font-variant-numeric: tabular-nums;
  }

  .market {
    font-weight: 600;
  }

  tr:last-child td {
    border-bottom: none;
  }

  tr:hover {
    background: rgba(255, 255, 255, 0.02);
  }
</style>
