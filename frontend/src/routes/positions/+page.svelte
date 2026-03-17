<script lang="ts">
    import { bot } from '$lib/stores/bot.svelte';
    import PositionTable from '$lib/components/PositionTable.svelte';
</script>

<div class="page">
    <header class="page-header reveal">
        <h1>Positions</h1>
        {#if bot.positions.length > 0}
            <span class="pill">{bot.positions.length} open</span>
        {/if}
    </header>
    <PositionTable positions={bot.positions} />
</div>

<style>
    .page { display: flex; flex-direction: column; gap: var(--gap-lg); }
    .page-header { display: flex; align-items: center; gap: 12px; }
    h1 { font-size: 1.5rem; font-weight: 680; letter-spacing: -0.03em; }
    .pill { font-size: 0.76rem; color: var(--accent); background: var(--accent-soft); padding: 4px 12px; border-radius: var(--radius-full); font-weight: 550; }
</style>
