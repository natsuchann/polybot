<script lang="ts">
    import { bot } from '$lib/stores/bot.svelte';
    import ScannerTable from '$lib/components/ScannerTable.svelte';

    function timeSince(ts: number): string {
        const diff = Date.now() - ts;
        if (diff < 60000) return `${Math.floor(diff / 1000)}s ago`;
        return `${Math.floor(diff / 60000)}m ago`;
    }

    const lastDetected = $derived(bot.scanner.length > 0 ? bot.scanner[0].detected_at : null);
</script>

<div class="page">
    <header class="page-header reveal">
        <div class="title-row">
            <h1>Scanner</h1>
            {#if bot.scanner.length > 0}
                <span class="pill">{bot.scanner.length} found</span>
            {/if}
        </div>
        {#if lastDetected}
            <span class="last-update">Updated {timeSince(lastDetected)}</span>
        {/if}
    </header>
    <ScannerTable opportunities={bot.scanner} />
</div>

<style>
    .page { display: flex; flex-direction: column; gap: var(--gap-lg); }
    .page-header { display: flex; justify-content: space-between; align-items: center; }
    .title-row { display: flex; align-items: center; gap: 12px; }
    h1 { font-size: 1.5rem; font-weight: 680; letter-spacing: -0.03em; }
    .pill { font-size: 0.76rem; color: var(--accent); background: var(--accent-soft); padding: 4px 12px; border-radius: var(--radius-full); font-weight: 550; }
    .last-update { font-size: 0.78rem; color: var(--text-tertiary); }
</style>
