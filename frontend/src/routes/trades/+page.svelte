<script lang="ts">
    import { fetchTrades } from '$lib/api';
    import TradeTable from '$lib/components/TradeTable.svelte';
    import type { TradeRecord } from '$lib/api';
    import { onMount, onDestroy } from 'svelte';
    import { bot } from '$lib/stores/bot.svelte';

    let trades = $state<TradeRecord[]>([]);
    let total = $state(0);
    let currentPage = $state(1);
    let perPage = 50;
    let strategyFilter = $state('');
    let loading = $state(true);

    async function loadTrades() {
        loading = true;
        try {
            const res = await fetchTrades(currentPage, perPage, strategyFilter || undefined);
            trades = res.trades;
            total = res.total;
        } catch {
        } finally {
            loading = false;
        }
    }

    function onPageChange(p: number) { currentPage = p; loadTrades(); }
    function onStrategyFilter(s: string) { strategyFilter = s; currentPage = 1; loadTrades(); }

    let refreshInterval: ReturnType<typeof setInterval> | undefined;

    onMount(() => {
        loadTrades();
        refreshInterval = setInterval(() => {
            if (bot.connected) loadTrades();
        }, 30_000);
    });

    onDestroy(() => {
        if (refreshInterval) clearInterval(refreshInterval);
    });
</script>

<div class="page">
    <header class="page-header reveal">
        <div class="title-row">
            <h1>Trades</h1>
            {#if total > 0}
                <span class="pill">{total.toLocaleString()} total</span>
            {/if}
        </div>
        <div class="filter">
            <select bind:value={strategyFilter} onchange={() => onStrategyFilter(strategyFilter)}>
                <option value="">All strategies</option>
                <option value="longshot_bias">Longshot Bias</option>
                <option value="sub_dollar">Sub Dollar</option>
                <option value="negrisk_arb">Neg Risk Arb</option>
                <option value="correlation">Correlation</option>
            </select>
        </div>
    </header>
    {#if loading}
        <div class="loading reveal">Loading trades...</div>
    {:else}
        <TradeTable {trades} {total} page={currentPage} {perPage} {onPageChange} {onStrategyFilter} />
    {/if}
</div>

<style>
    .page { display: flex; flex-direction: column; gap: var(--gap-lg); }
    .page-header { display: flex; justify-content: space-between; align-items: center; }
    .title-row { display: flex; align-items: center; gap: 12px; }
    h1 { font-size: 1.5rem; font-weight: 680; letter-spacing: -0.03em; }
    .pill { font-size: 0.76rem; color: var(--accent); background: var(--accent-soft); padding: 4px 12px; border-radius: var(--radius-full); font-weight: 550; }

    .filter select {
        appearance: none;
        background: var(--bg-surface);
        border: 1px solid var(--border);
        color: var(--text-primary);
        padding: 9px 36px 9px 14px;
        border-radius: var(--radius-sm);
        font-size: 0.82rem;
        font-family: var(--font);
        box-shadow: var(--shadow-sm);
        cursor: pointer;
        transition: all var(--duration) var(--ease-out);
        background-image: url("data:image/svg+xml,%3Csvg width='12' height='12' viewBox='0 0 24 24' fill='none' stroke='rgba(0,0,0,0.35)' stroke-width='2' stroke-linecap='round' xmlns='http://www.w3.org/2000/svg'%3E%3Cpolyline points='6 9 12 15 18 9'/%3E%3C/svg%3E");
        background-repeat: no-repeat;
        background-position: right 12px center;
    }
    .filter select:hover { border-color: var(--border-hover); box-shadow: var(--shadow-md); }
    .filter select:focus { outline: none; border-color: var(--accent); box-shadow: 0 0 0 3px var(--accent-soft); }

    .loading {
        display: flex; align-items: center; justify-content: center;
        padding: 60px 24px; color: var(--text-tertiary); font-size: 0.88rem;
        background: var(--bg-surface); border: 1px solid var(--border);
        border-radius: var(--radius-md); box-shadow: var(--shadow-sm);
    }
</style>
