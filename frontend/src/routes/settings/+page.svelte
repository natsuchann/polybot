<script lang="ts">
    import { bot } from '$lib/stores/bot.svelte';
    import { fetchConfig, type ConfigResponse } from '$lib/api';
    import KillButton from '$lib/components/KillButton.svelte';
    import Mascot from '$lib/components/Mascot.svelte';
    import { onMount } from 'svelte';

    let config = $state<ConfigResponse | null>(null);
    let loading = $state(true);

    onMount(async () => {
        try { config = await fetchConfig(); } catch {} finally { loading = false; }
    });

    function timeSince(d: Date | null): string {
        if (!d) return 'never';
        const diff = Date.now() - d.getTime();
        if (diff < 60000) return `${Math.floor(diff / 1000)}s ago`;
        return `${Math.floor(diff / 60000)}m ago`;
    }
</script>

<div class="page">
    <h1 class="reveal">Settings</h1>

    <section class="card reveal">
        <h2>Controls</h2>
        <div class="controls-row">
            <KillButton />
            <span class="status-pill" class:running={bot.isRunning} class:halted={bot.isHalted}>
                <span class="status-dot"></span>
                {bot.isHalted ? 'Halted' : (bot.connected ? 'Running' : 'Offline')}
            </span>
        </div>
    </section>

    {#if loading}
        <div class="card reveal loading-card">Loading configuration...</div>
    {:else if config}
        <section class="card reveal">
            <h2>Trading</h2>
            <div class="info-grid">
                <div class="info-item"><span class="label">Mode</span><span class="value">{config.mode}</span></div>
                <div class="info-item"><span class="label">Max Exposure</span><span class="value">${config.max_exposure_usd.toLocaleString()}</span></div>
                <div class="info-item"><span class="label">Max Positions</span><span class="value">{config.max_positions}</span></div>
                <div class="info-item"><span class="label">Loop Interval</span><span class="value">{config.loop_interval_ms}ms</span></div>
            </div>
        </section>

        <section class="card reveal">
            <h2>FLB Parameters</h2>
            <div class="info-grid">
                <div class="info-item"><span class="label">Min Bias</span><span class="value">{config.flb_params.min_bias_bps} bps</span></div>
                <div class="info-item"><span class="label">Max NO Price</span><span class="value">{config.flb_params.max_no_price}</span></div>
                <div class="info-item"><span class="label">Min Volume</span><span class="value">${config.flb_params.min_volume.toLocaleString()}</span></div>
            </div>
        </section>

        <section class="card reveal">
            <h2>Risk</h2>
            <div class="info-grid">
                <div class="info-item"><span class="label">CB Losses</span><span class="value">{config.risk.circuit_breaker_consecutive_losses}</span></div>
                <div class="info-item"><span class="label">Daily Limit</span><span class="value">{config.risk.daily_loss_limit_pct}%</span></div>
                <div class="info-item"><span class="label">Weekly Limit</span><span class="value">{config.risk.weekly_loss_limit_pct}%</span></div>
            </div>
        </section>

        <section class="card reveal">
            <h2>Strategies</h2>
            <div class="tags">
                {#each config.enabled_strategies as s}
                    <span class="tag">{s.replace(/_/g, ' ')}</span>
                {/each}
            </div>
        </section>
    {/if}

    <section class="card reveal">
        <h2>Connection</h2>
        <div class="info-grid">
            <div class="info-item">
                <span class="label">SSE Stream</span>
                <span class="value" class:connected={bot.connected}>{bot.connected ? 'Connected' : 'Disconnected'}</span>
            </div>
            <div class="info-item">
                <span class="label">Last Update</span>
                <span class="value">{timeSince(bot.lastUpdate)}</span>
            </div>
        </div>
    </section>

    <!-- Footer mascot -->
    <div class="footer-mascot reveal">
        <Mascot size={48} mood="happy" />
    </div>
</div>

<style>
    .page { display: flex; flex-direction: column; gap: var(--gap); max-width: 720px; }
    h1 { font-size: 1.5rem; font-weight: 680; letter-spacing: -0.03em; }

    .card {
        background: var(--bg-surface);
        border: 1px solid var(--border);
        border-radius: var(--radius-md);
        padding: 24px;
        box-shadow: var(--shadow-sm);
        transition: all var(--duration) var(--ease-out);
    }
    .card:hover { border-color: var(--border-hover); box-shadow: var(--shadow-md); }

    h2 { margin: 0 0 16px 0; font-size: 0.72rem; font-weight: 520; color: var(--text-tertiary); text-transform: uppercase; letter-spacing: 0.06em; }

    .controls-row { display: flex; align-items: center; gap: 16px; }

    .status-pill {
        display: inline-flex; align-items: center; gap: 8px;
        font-size: 0.82rem; font-weight: 520; color: var(--text-secondary);
        padding: 6px 14px; border-radius: var(--radius-full);
        background: var(--bg-page);
    }
    .status-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--text-disabled); }
    .status-pill.running { color: var(--green); }
    .status-pill.running .status-dot { background: var(--green); box-shadow: 0 0 6px rgba(16, 185, 129, 0.5); }
    .status-pill.halted { color: var(--red); }
    .status-pill.halted .status-dot { background: var(--red); }

    .info-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 20px; }
    .info-item { display: flex; flex-direction: column; gap: 4px; }
    .label { font-size: 0.7rem; font-weight: 520; color: var(--text-tertiary); text-transform: uppercase; letter-spacing: 0.04em; }
    .value { font-size: 0.95rem; font-weight: 560; color: var(--text-primary); font-variant-numeric: tabular-nums; }
    .connected { color: var(--green); }

    .tags { display: flex; flex-wrap: wrap; gap: 8px; }
    .tag { background: var(--accent-soft); color: var(--accent); padding: 6px 14px; border-radius: var(--radius-sm); font-size: 0.8rem; font-weight: 520; text-transform: capitalize; }

    .footer-mascot { display: flex; justify-content: center; padding: 20px 0 0; opacity: 0.6; }

    .loading-card {
        display: flex; align-items: center; justify-content: center;
        padding: 60px 24px; color: var(--text-tertiary); font-size: 0.88rem;
    }
</style>
