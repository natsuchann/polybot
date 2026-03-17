<script lang="ts">
    import type { StrategyBreakdown } from '$lib/api';

    let { strategy, primary = false }: { strategy: StrategyBreakdown; primary?: boolean } = $props();

    function formatCurrency(value: number): string {
        const abs = Math.abs(value);
        const formatted = new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD' }).format(abs);
        return value < 0 ? `-${formatted}` : `+${formatted}`;
    }

    const pnlColor = $derived(strategy.pnl >= 0 ? 'var(--green)' : 'var(--red)');
    const pnlBg = $derived(strategy.pnl >= 0 ? 'var(--green-soft)' : 'var(--red-soft)');
    const winRate = $derived(strategy.trades > 0 ? ((strategy.wins / strategy.trades) * 100).toFixed(1) : '0.0');
</script>

<div class="card reveal" class:primary>
    <div class="header">
        <div class="name-row">
            {#if primary}
                <span class="primary-dot"></span>
            {/if}
            <h3>{strategy.strategy.replace(/_/g, ' ')}</h3>
        </div>
        <span class="pnl-pill" style="background: {pnlBg}; color: {pnlColor}">
            {formatCurrency(strategy.pnl)}
        </span>
    </div>

    <div class="metrics">
        <div class="metric">
            <span class="metric-value">{strategy.trades}</span>
            <span class="metric-label">trades</span>
        </div>
        <div class="metric">
            <span class="metric-value">{winRate}%</span>
            <span class="metric-label">win rate</span>
        </div>
        <div class="metric">
            <span class="metric-value">{strategy.wins}</span>
            <span class="metric-label">wins</span>
        </div>
    </div>
</div>

<style>
    .card {
        background: var(--bg-surface);
        border: 1px solid var(--border);
        border-radius: var(--radius-md);
        padding: 22px 24px;
        box-shadow: var(--shadow-sm);
        transition: all var(--duration) var(--ease-out);
    }

    .card:hover {
        box-shadow: var(--shadow-md);
        transform: translateY(-3px);
        border-color: var(--border-hover);
    }

    .card:active {
        transform: translateY(-1px);
        transition-duration: var(--duration-fast);
    }

    .card.primary {
        border-color: rgba(99, 102, 241, 0.2);
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.03), rgba(139, 92, 246, 0.03));
    }

    .card.primary:hover {
        border-color: rgba(99, 102, 241, 0.35);
        box-shadow: var(--shadow-lg);
    }

    .header { display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 20px; }
    .name-row { display: flex; align-items: center; gap: 8px; }

    .primary-dot {
        width: 7px; height: 7px; border-radius: 50%;
        background: linear-gradient(135deg, #6366F1, #8B5CF6);
        box-shadow: 0 0 8px rgba(99, 102, 241, 0.4);
    }

    h3 {
        margin: 0; font-size: 0.92rem; font-weight: 580;
        color: var(--text-primary); text-transform: capitalize;
    }

    .pnl-pill {
        font-size: 0.78rem; font-weight: 620; font-variant-numeric: tabular-nums;
        padding: 4px 11px; border-radius: 8px;
    }

    .metrics { display: flex; gap: 28px; }

    .metric { display: flex; flex-direction: column; gap: 3px; }
    .metric-value { font-size: 1.05rem; font-weight: 620; font-variant-numeric: tabular-nums; color: var(--text-primary); }
    .metric-label { font-size: 0.68rem; color: var(--text-tertiary); text-transform: uppercase; letter-spacing: 0.04em; }
</style>
