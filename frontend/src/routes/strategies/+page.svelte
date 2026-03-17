<script lang="ts">
    import { bot } from '$lib/stores/bot.svelte';
    import StrategyCard from '$lib/components/StrategyCard.svelte';
    import Mascot from '$lib/components/Mascot.svelte';

    const breakdown = $derived(bot.status?.strategy_breakdown ?? []);
    const flb = $derived(breakdown.find(s => s.strategy === 'longshot_bias'));
    const others = $derived(breakdown.filter(s => s.strategy !== 'longshot_bias'));
</script>

<div class="page">
    <header class="page-header reveal">
        <h1>Strategies</h1>
        {#if breakdown.length > 0}
            <span class="pill">{breakdown.length} active</span>
        {/if}
    </header>

    {#if flb}
        <StrategyCard strategy={flb} primary={true} />
    {/if}

    {#if others.length > 0}
        <div class="grid stagger">
            {#each others as strat}
                <StrategyCard strategy={strat} />
            {/each}
        </div>
    {/if}

    {#if breakdown.length === 0}
        <div class="empty reveal">
            <Mascot size={80} mood="thinking" />
            <span>No strategy data yet</span>
        </div>
    {/if}
</div>

<style>
    .page { display: flex; flex-direction: column; gap: var(--gap-lg); }
    .page-header { display: flex; align-items: center; gap: 12px; }
    h1 { font-size: 1.5rem; font-weight: 680; letter-spacing: -0.03em; }
    .pill { font-size: 0.76rem; color: var(--accent); background: var(--accent-soft); padding: 4px 12px; border-radius: var(--radius-full); font-weight: 550; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(270px, 1fr)); gap: var(--gap); }
    .empty { display: flex; flex-direction: column; align-items: center; gap: 16px; padding: 80px 24px; color: var(--text-tertiary); font-size: 0.88rem; }
</style>
