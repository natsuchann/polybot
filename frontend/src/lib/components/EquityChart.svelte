<script lang="ts">
    import { onMount, onDestroy } from 'svelte';
    import { createChart, ColorType } from 'lightweight-charts';
    import type { EquityPoint } from '$lib/api';
    import type { IChartApi, ISeriesApi } from 'lightweight-charts';

    let { data = [] }: { data: EquityPoint[] } = $props();
    let container: HTMLDivElement;
    let chart: IChartApi;
    let series: ISeriesApi<'Area'>;
    let ro: ResizeObserver;

    onMount(() => {
        chart = createChart(container, {
            layout: {
                background: { type: ColorType.Solid, color: '#FFFFFF' },
                textColor: '#AEAEB2',
                fontFamily: 'Inter, -apple-system, sans-serif',
                fontSize: 11,
            },
            grid: {
                vertLines: { color: 'rgba(0, 0, 0, 0.03)' },
                horzLines: { color: 'rgba(0, 0, 0, 0.03)' },
            },
            width: container.clientWidth,
            height: 360,
            timeScale: {
                timeVisible: true,
                secondsVisible: false,
                borderColor: 'rgba(0, 0, 0, 0.06)',
            },
            rightPriceScale: {
                borderColor: 'rgba(0, 0, 0, 0.06)',
            },
            crosshair: {
                mode: 0,
                vertLine: {
                    color: 'rgba(0, 0, 0, 0.08)',
                    labelBackgroundColor: '#6366F1',
                },
                horzLine: {
                    color: 'rgba(0, 0, 0, 0.08)',
                    labelBackgroundColor: '#6366F1',
                },
            },
            handleScroll: { vertTouchDrag: false },
        });
        series = chart.addAreaSeries({
            lineColor: '#6366F1',
            topColor: 'rgba(99, 102, 241, 0.15)',
            bottomColor: 'rgba(99, 102, 241, 0.0)',
            lineWidth: 2,
            crosshairMarkerRadius: 5,
            crosshairMarkerBackgroundColor: '#6366F1',
            crosshairMarkerBorderColor: '#FFFFFF',
            crosshairMarkerBorderWidth: 2,
        });
        updateData(data);
        ro = new ResizeObserver(() => chart?.applyOptions({ width: container.clientWidth }));
        ro.observe(container);
    });

    function updateData(points: EquityPoint[]) {
        if (!series || !points.length) return;
        series.setData(points.map(p => ({
            time: Math.floor(p.timestamp / 1000) as any,
            value: p.equity,
        })));
    }

    $effect(() => { updateData(data); });

    onDestroy(() => {
        ro?.disconnect();
        chart?.remove();
    });
</script>

<div class="chart-wrap reveal">
    <div bind:this={container} class="chart-container"></div>
</div>

<style>
    .chart-wrap {
        border-radius: var(--radius-md);
        overflow: hidden;
        background: var(--bg-surface);
        border: 1px solid var(--border);
        box-shadow: var(--shadow-sm);
    }

    .chart-container {
        width: 100%;
    }
</style>
