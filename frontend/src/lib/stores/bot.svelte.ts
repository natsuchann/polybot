import type { StatusSnapshot, PositionSnapshot, EquityPoint, ScannerOpportunity } from '$lib/api';

class BotState {
    status = $state<StatusSnapshot | null>(null);
    positions = $state<PositionSnapshot[]>([]);
    equityCurve = $state<EquityPoint[]>([]);
    scanner = $state<ScannerOpportunity[]>([]);
    connected = $state(false);
    lastUpdate = $state<Date | null>(null);

    get isRunning() { return this.status?.mode !== undefined && !this.status?.circuit_breaker_halted; }
    get isHalted() { return this.status?.circuit_breaker_halted ?? false; }
    get totalPnl() { return this.status?.total_pnl ?? 0; }
    get positionCount() { return this.positions.length; }
    get mode() { return this.status?.mode ?? 'unknown'; }
    get winRate() { return this.status?.win_rate ?? 0; }
}

export const bot = new BotState();
