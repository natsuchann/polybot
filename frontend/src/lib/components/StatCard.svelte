<script lang="ts">
    let { label, value, color = 'var(--text-primary)', sub = '' }: {
        label: string;
        value: string | number;
        color?: string;
        sub?: string;
    } = $props();
</script>

<div class="card reveal">
    <span class="label">{label}</span>
    <span class="value" style="color: {color}">{value}</span>
    {#if sub}
        <span class="sub">{sub}</span>
    {/if}
</div>

<style>
    .card {
        background: var(--bg-surface);
        border: 1px solid var(--border);
        border-radius: var(--radius-md);
        padding: 22px 24px;
        display: flex;
        flex-direction: column;
        gap: 6px;
        box-shadow: var(--shadow-sm);
        transition: all var(--duration) var(--ease-out);
        min-width: 0;
    }

    .card:hover {
        box-shadow: var(--shadow-md);
        transform: translateY(-2px);
        border-color: var(--border-hover);
    }

    .card:active {
        transform: translateY(0);
        transition-duration: var(--duration-fast);
    }

    .label {
        font-size: 0.72rem;
        font-weight: 520;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--text-tertiary);
    }

    .value {
        font-size: 1.6rem;
        font-weight: 650;
        font-variant-numeric: tabular-nums;
        line-height: 1.1;
        letter-spacing: -0.025em;
    }

    .sub {
        font-size: 0.72rem;
        color: var(--text-tertiary);
        font-variant-numeric: tabular-nums;
    }
</style>
