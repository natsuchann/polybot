<script lang="ts">
    import type { TradeRecord } from '$lib/api';
    import Mascot from './Mascot.svelte';

    let { trades = [], total = 0, page = 1, perPage = 50, onPageChange, onStrategyFilter }:
        { trades: TradeRecord[]; total: number; page: number; perPage: number; onPageChange: (p: number) => void; onStrategyFilter: (s: string) => void } = $props();

    const totalPages = $derived(Math.ceil(total / perPage));

    function formatCurrency(value: number): string {
        const abs = Math.abs(value);
        const formatted = new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD' }).format(abs);
        return value < 0 ? `-${formatted}` : value > 0 ? `+${formatted}` : formatted;
    }

    function formatTime(ts: string): string {
        const d = new Date(ts);
        const now = new Date();
        const diff = now.getTime() - d.getTime();
        if (diff < 60000) return `${Math.floor(diff / 1000)}s ago`;
        if (diff < 3600000) return `${Math.floor(diff / 60000)}m ago`;
        if (diff < 86400000) return `${Math.floor(diff / 3600000)}h ago`;
        return d.toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
    }

    function shortId(id: string): string {
        return id.length > 20 ? id.slice(0, 8) + '\u2026' + id.slice(-6) : id;
    }
</script>

{#if trades.length > 0}
    <div class="table-wrap reveal">
        <table>
            <thead>
                <tr>
                    <th>Time</th>
                    <th>Market</th>
                    <th>Strategy</th>
                    <th>Side</th>
                    <th class="num">Price</th>
                    <th class="num">Qty</th>
                    <th class="num">P&L</th>
                </tr>
            </thead>
            <tbody>
                {#each trades as trade}
                    <tr>
                        <td class="time">{formatTime(trade.timestamp)}</td>
                        <td class="market">{shortId(trade.market_id)}</td>
                        <td><span class="badge">{trade.strategy}</span></td>
                        <td>
                            <span class="side" class:long={trade.side === 'buy'} class:short={trade.side === 'sell'}>
                                {trade.side.toUpperCase()}
                            </span>
                        </td>
                        <td class="num mono">{trade.price}</td>
                        <td class="num mono">{trade.quantity}</td>
                        <td class="num mono" class:positive={trade.pnl > 0} class:negative={trade.pnl < 0}>
                            {formatCurrency(trade.pnl)}
                        </td>
                    </tr>
                {/each}
            </tbody>
        </table>
    </div>
{:else}
    <div class="empty reveal">
        <Mascot size={72} mood="thinking" />
        <span>No trades yet</span>
    </div>
{/if}

{#if totalPages > 1}
    <div class="pagination">
        <button class="page-btn" disabled={page <= 1} onclick={() => onPageChange(page - 1)} aria-label="Previous page">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><polyline points="15 18 9 12 15 6"/></svg>
        </button>
        <span class="page-info">{page} / {totalPages}</span>
        <button class="page-btn" disabled={page >= totalPages} onclick={() => onPageChange(page + 1)} aria-label="Next page">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><polyline points="9 18 15 12 9 6"/></svg>
        </button>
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
        padding: 12px 18px;
        font-size: 0.85rem;
        color: var(--text-primary);
        border-bottom: 1px solid var(--border);
    }

    tr:last-child td { border-bottom: none; }
    tbody tr { transition: background var(--duration) var(--ease-out); }
    tbody tr:hover { background: rgba(0, 0, 0, 0.015); }

    .num { text-align: right; }
    th.num { text-align: right; }

    .mono { font-family: var(--mono); font-size: 0.82rem; font-variant-numeric: tabular-nums; }
    .time { color: var(--text-secondary); font-size: 0.8rem; white-space: nowrap; }
    .market { max-width: 160px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: var(--text-secondary); font-family: var(--mono); font-size: 0.8rem; }

    .badge { background: var(--bg-tinted); padding: 3px 10px; border-radius: 7px; font-size: 0.75rem; font-weight: 520; color: var(--accent); }

    .side { font-weight: 600; font-size: 0.75rem; letter-spacing: 0.04em; }
    .side.long { color: var(--green); }
    .side.short { color: var(--red); }
    .positive { color: var(--green); }
    .negative { color: var(--red); }

    .empty { display: flex; flex-direction: column; align-items: center; gap: 16px; padding: 60px 24px; color: var(--text-tertiary); font-size: 0.88rem; }

    .pagination { display: flex; align-items: center; justify-content: center; gap: 16px; padding: 16px 0 4px; }

    .page-btn {
        display: flex; align-items: center; justify-content: center;
        width: 34px; height: 34px;
        border-radius: var(--radius-sm);
        background: var(--bg-surface);
        border: 1px solid var(--border);
        color: var(--text-secondary);
        box-shadow: var(--shadow-sm);
        transition: all var(--duration) var(--ease-out);
    }
    .page-btn:hover:not(:disabled) { box-shadow: var(--shadow-md); transform: translateY(-1px); color: var(--text-primary); }
    .page-btn:active:not(:disabled) { transform: translateY(0); transition-duration: var(--duration-fast); }
    .page-btn:disabled { opacity: 0.3; cursor: not-allowed; }

    .page-info { font-size: 0.8rem; color: var(--text-secondary); font-variant-numeric: tabular-nums; min-width: 50px; text-align: center; }
</style>
