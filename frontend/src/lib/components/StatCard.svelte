<script lang="ts">
  let { title, value, unit = '', color = 'var(--text-primary)' }: {
    title: string;
    value: string | number;
    unit?: string;
    color?: string;
  } = $props();
</script>

<div class="stat-card">
  <span class="label">{title}</span>
  <span class="value" style="color: {color}">
    {value}{#if unit}<span class="unit">{unit}</span>{/if}
  </span>
</div>

<style>
  .stat-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 16px 20px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }

  .label {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--text-secondary);
  }

  .value {
    font-size: 1.5rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    line-height: 1.2;
  }

  .unit {
    font-size: 0.85rem;
    font-weight: 500;
    margin-left: 4px;
    opacity: 0.7;
  }
</style>
