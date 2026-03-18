<script lang="ts">
    import type { PositionSnapshot } from '$lib/api';
    import Mascot from './Mascot.svelte';

    let { positions = [] }: { positions: PositionSnapshot[] } = $props();

    function formatCurrency(value: number): string {
        const abs = Math.abs(value);
        const formatted = new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD' }).format(abs);
        return value < 0 ? `-${formatted}` : `+${formatted}`;
    }

    function shortId(id: string): string {
        return id.length > 24 ? id.slice(0, 10) + '\u2026' + id.slice(-8) : id;
    }
</script>

{#if positions.length > 0}
    <div class="table-wrap reveal">
        <table>
            <thead>
                <tr>
                    <th>Market</th>
                    <th>Strategy</th>
                    <th>Side</th>
                    <th class="num">Qty</th>
                    <th class="num">Entry</th>
                    <th class="num">Unrealized</th>
                    <th class="num">Realized</th>
                </tr>
            </thead>
            <tbody>
                {#each positions as pos}
                    <tr>
                        <td class="market">
                            {#if pos.url}
                                <a href={pos.url} target="_blank" rel="noopener" class="market-link" title={pos.question || pos.market_id}>
                                    {pos.question || shortId(pos.market_id)}
                                </a>
                            {:else}
                                <span title={pos.market_id}>{pos.question || shortId(pos.market_id)}</span>
                            {/if}
                        </td>
                        <td><span class="badge">{pos.strategy}</span></td>
                        <td>
                            <span class="side" class:long={pos.side === 'buy' || pos.side === 'long'} class:short={pos.side === 'sell' || pos.side === 'short'}>
                                {pos.side.toUpperCase()}
                            </span>
                        </td>
                        <td class="num mono">{pos.quantity}</td>
                        <td class="num mono">{pos.avg_entry_price}</td>
                        <td class="num mono" class:positive={pos.unrealized_pnl > 0} class:negative={pos.unrealized_pnl < 0}>
                            {formatCurrency(pos.unrealized_pnl)}
                        </td>
                        <td class="num mono" class:positive={pos.realized_pnl > 0} class:negative={pos.realized_pnl < 0}>
                            {formatCurrency(pos.realized_pnl)}
                        </td>
                    </tr>
                {/each}
            </tbody>
        </table>
    </div>
{:else}
    <div class="empty reveal">
        <Mascot size={72} mood="thinking" />
        <span>No open positions</span>
    </div>
{/if}

<style>
    .table-wrap {
        overflow-x: auto;
        border-radius: var(--radius-md);
        background: var(--bg-surface);
        border: 1px solid var(--border);
        box-shadow: var(--shadow-sm);
    }

    table { width: 100%; border-collapse: collapse; }

    th {
        padding: 13px 18px;
        text-align: left;
        font-size: 0.7rem;
        font-weight: 520;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--text-tertiary);
        border-bottom: 1px solid var(--border);
    }

    td {
        padding: 13px 18px;
        font-size: 0.85rem;
        color: var(--text-primary);
        border-bottom: 1px solid var(--border);
    }

    tr:last-child td { border-bottom: none; }
    tbody tr { transition: background var(--duration) var(--ease-out); }
    tbody tr:hover { background: rgba(0, 0, 0, 0.015); }

    .num { text-align: right; }
    th.num { text-align: right; }

    .mono {
        font-family: var(--mono);
        font-size: 0.82rem;
        font-variant-numeric: tabular-nums;
    }

    .market {
        max-width: 280px;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
    }

    .market-link {
        color: var(--accent);
        text-decoration: none;
        font-weight: 480;
        font-size: 0.84rem;
    }
    .market-link:hover {
        text-decoration: underline;
    }

    .badge {
        background: var(--bg-tinted);
        padding: 3px 10px;
        border-radius: 7px;
        font-size: 0.75rem;
        font-weight: 520;
        color: var(--accent);
    }

    .side { font-weight: 600; font-size: 0.75rem; letter-spacing: 0.04em; }
    .side.long { color: var(--green); }
    .side.short { color: var(--red); }

    .positive { color: var(--green); }
    .negative { color: var(--red); }

    .empty {
        display: flex;
        flex-direction: column;
        align-items: center;
        gap: 16px;
        padding: 60px 24px;
        color: var(--text-tertiary);
        font-size: 0.88rem;
    }
</style>
