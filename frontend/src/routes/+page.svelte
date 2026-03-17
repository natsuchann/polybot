<script lang="ts">
    import { bot } from '$lib/stores/bot.svelte';
    import StatCard from '$lib/components/StatCard.svelte';
    import EquityChart from '$lib/components/EquityChart.svelte';
    import PositionTable from '$lib/components/PositionTable.svelte';
    import Mascot from '$lib/components/Mascot.svelte';

    function fmtCurrency(value: number): string {
        const abs = Math.abs(value);
        if (abs >= 1000) return (value < 0 ? '-' : '') + '$' + (abs / 1000).toFixed(1) + 'K';
        return new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD' }).format(value);
    }

    function fmtPct(value: number): string {
        return (value * 100).toFixed(1) + '%';
    }

    const pnlColor = $derived((bot.status?.total_pnl ?? 0) >= 0 ? 'var(--green)' : 'var(--red)');
    const dailyColor = $derived((bot.status?.daily_pnl ?? 0) >= 0 ? 'var(--green)' : 'var(--red)');
    const weeklyColor = $derived((bot.status?.weekly_pnl ?? 0) >= 0 ? 'var(--green)' : 'var(--red)');
    const mascotMood = $derived(bot.isHalted ? 'neutral' : (bot.connected ? 'happy' : 'thinking'));
</script>

<div class="dashboard">
    <!-- Hero greeting -->
    <header class="hero reveal">
        <div class="hero-content">
            <h1 class="hero-title">
                <span class="gradient-text">Dashboard</span>
            </h1>
            <p class="hero-sub">
                {bot.isHalted ? 'Trading is paused.' : (bot.connected ? 'Your bot is running smoothly.' : 'Waiting for connection...')}
            </p>
        </div>
        <div class="hero-mascot">
            <Mascot size={80} mood={mascotMood} />
        </div>
    </header>

    <!-- Stats -->
    <div class="stats-grid stagger">
        <StatCard label="Total P&L" value={fmtCurrency(bot.status?.total_pnl ?? 0)} color={pnlColor} />
        <StatCard label="Daily P&L" value={fmtCurrency(bot.status?.daily_pnl ?? 0)} color={dailyColor} />
        <StatCard label="Weekly P&L" value={fmtCurrency(bot.status?.weekly_pnl ?? 0)} color={weeklyColor} />
        <StatCard label="Win Rate" value={fmtPct(bot.status?.win_rate ?? 0)} />
        <StatCard label="Regime" value={bot.isHalted ? 'Halted' : !bot.connected ? 'Offline' : (bot.status?.win_rate ?? 0) < 0.40 ? 'Cautious' : (bot.status?.win_rate ?? 0) >= 0.50 ? 'Strong' : 'Normal'} color={bot.isHalted ? 'var(--red)' : !bot.connected ? 'var(--text-tertiary)' : (bot.status?.win_rate ?? 0) < 0.40 ? 'var(--orange, #f59e0b)' : (bot.status?.win_rate ?? 0) >= 0.50 ? 'var(--green)' : undefined} />
        <StatCard label="Positions" value={String(bot.status?.active_positions ?? 0)} />
        <StatCard label="Exposure" value={fmtCurrency(bot.status?.total_exposure ?? 0)} />
    </div>

    <!-- Equity chart -->
    <section class="section">
        <div class="section-header reveal">
            <h2>Equity Curve</h2>
            {#if bot.equityCurve.length > 0}
                <span class="section-meta">{bot.equityCurve.length.toLocaleString()} points</span>
            {/if}
        </div>
        <EquityChart data={bot.equityCurve} />
    </section>

    <!-- Positions preview -->
    <section class="section">
        <div class="section-header reveal">
            <h2>Open Positions</h2>
            <a href="/positions" class="view-all">
                View all
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><polyline points="9 18 15 12 9 6"/></svg>
            </a>
        </div>
        <PositionTable positions={bot.positions.slice(0, 5)} />
    </section>
</div>

<style>
    .dashboard {
        display: flex;
        flex-direction: column;
        gap: var(--gap-xl);
    }

    /* ── Hero ─────────────────────────────────────────── */
    .hero {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 8px 0 16px;
    }

    .hero-title {
        font-size: clamp(1.6rem, 3vw, 2.2rem);
        font-weight: 700;
        letter-spacing: -0.035em;
        line-height: 1.1;
        margin-bottom: 6px;
    }

    .gradient-text {
        background: linear-gradient(135deg, #6366F1 0%, #8B5CF6 50%, #A78BFA 100%);
        background-size: 200% 100%;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        animation: gradient-shift 6s ease infinite;
    }

    .hero-sub {
        font-size: 0.92rem;
        color: var(--text-secondary);
        font-weight: 420;
    }

    .hero-mascot {
        flex-shrink: 0;
    }

    /* ── Stats grid ──────────────────────────────────── */
    .stats-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
        gap: var(--gap);
    }

    /* ── Sections ────────────────────────────────────── */
    .section {
        display: flex;
        flex-direction: column;
        gap: 14px;
    }

    .section-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0 4px;
    }

    h2 {
        font-size: 1rem;
        font-weight: 620;
        color: var(--text-primary);
        letter-spacing: -0.015em;
    }

    .section-meta {
        font-size: 0.75rem;
        color: var(--text-tertiary);
        font-variant-numeric: tabular-nums;
    }

    .view-all {
        display: inline-flex;
        align-items: center;
        gap: 4px;
        font-size: 0.82rem;
        color: var(--accent);
        font-weight: 520;
        transition: opacity var(--duration) var(--ease-out);
    }
    .view-all:hover { opacity: 0.7; }
</style>
