<script lang="ts">
    import type { ScannerOpportunity } from '$lib/api';
    import Mascot from './Mascot.svelte';

    let { opportunities = [] }: { opportunities: ScannerOpportunity[] } = $props();

    const categoryColors: Record<string, string> = {
        'Entertainment': '#8B5CF6',
        'Crypto': '#06B6D4',
        'World Events': '#F59E0B',
        'Science': '#10B981',
        'Economics': '#EAB308',
        'Sports': '#EF4444',
        'Politics': '#3B82F6',
    };

    function getCategoryColor(cat: string): string {
        return categoryColors[cat] || 'var(--text-secondary)';
    }

    function formatVolume(v: number): string {
        if (v >= 1_000_000) return `$${(v / 1_000_000).toFixed(1)}M`;
        if (v >= 1_000) return `$${(v / 1_000).toFixed(1)}K`;
        return `$${v.toFixed(0)}`;
    }
</script>

{#if opportunities.length > 0}
    <div class="table-wrap reveal">
        <table>
            <thead>
                <tr>
                    <th>Market</th>
                    <th>Category</th>
                    <th class="num">Prices</th>
                    <th class="num">Volume</th>
                    <th class="num">Bias</th>
                    <th class="num">Score</th>
                    <th>Action</th>
                </tr>
            </thead>
            <tbody>
                {#each opportunities as opp}
                    <tr>
                        <td class="question">{opp.question}</td>
                        <td>
                            <span class="category" style="color: {getCategoryColor(opp.category)}">
                                <span class="cat-dot" style="background: {getCategoryColor(opp.category)}"></span>
                                {opp.category}
                            </span>
                        </td>
                        <td class="num mono prices">{opp.yes_price.toFixed(2)} <span class="unit">/</span> {opp.no_price.toFixed(2)}</td>
                        <td class="num mono">{formatVolume(opp.volume)}</td>
                        <td class="num mono">{opp.bias_bps} <span class="unit">bps</span></td>
                        <td class="num mono score">{opp.score.toFixed(2)}</td>
                        <td><span class="action">{opp.suggested_action}</span></td>
                    </tr>
                {/each}
            </tbody>
        </table>
    </div>
{:else}
    <div class="empty reveal">
        <Mascot size={72} mood="thinking" />
        <span>Scanning for opportunities...</span>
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
        padding: 13px 18px; text-align: left;
        font-size: 0.7rem; font-weight: 520; text-transform: uppercase;
        letter-spacing: 0.05em; color: var(--text-tertiary);
        border-bottom: 1px solid var(--border);
    }

    td {
        padding: 13px 18px; font-size: 0.85rem;
        color: var(--text-primary); border-bottom: 1px solid var(--border);
    }

    tr:last-child td { border-bottom: none; }
    tbody tr { transition: background var(--duration) var(--ease-out); }
    tbody tr:hover { background: rgba(0, 0, 0, 0.015); }

    .num { text-align: right; }
    th.num { text-align: right; }
    .mono { font-family: var(--mono); font-size: 0.82rem; font-variant-numeric: tabular-nums; }

    .question { max-width: 340px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }

    .category { display: inline-flex; align-items: center; gap: 6px; font-size: 0.8rem; font-weight: 520; }
    .cat-dot { width: 7px; height: 7px; border-radius: 50%; flex-shrink: 0; }

    .unit { font-size: 0.7rem; color: var(--text-tertiary); }
    .score { font-weight: 620; }
    .action { font-weight: 520; color: var(--green); font-size: 0.82rem; }

    .prices { white-space: nowrap; }

    .empty { display: flex; flex-direction: column; align-items: center; gap: 16px; padding: 60px 24px; color: var(--text-tertiary); font-size: 0.88rem; }
</style>
