import { writable, derived } from 'svelte/store';
import type { Position, StrategyMetrics } from '$lib/api';

export const health = writable<string>('unknown');
export const positions = writable<Position[]>([]);
export const strategies = writable<StrategyMetrics[]>([]);
export const totalPnl = writable<number>(0);
export const exposure = writable<number>(0);
export const circuitBreakerState = writable<string>('closed');
export const lastUpdate = writable<Date | null>(null);

export const positionCount = derived(positions, ($positions) => $positions.length);
export const isHealthy = derived(health, ($health) => $health === 'ok');
