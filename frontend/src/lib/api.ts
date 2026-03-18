// API Types matching Rust backend responses

export interface StatusSnapshot {
    total_pnl: number;
    daily_pnl: number;
    weekly_pnl: number;
    active_positions: number;
    total_trades: number;
    circuit_breaker_halted: boolean;
    consecutive_losses: number;
    win_rate: number;
    total_exposure: number;
    mode: string;
    timestamp: number;
    strategy_breakdown: StrategyBreakdown[];
}

export interface StrategyBreakdown {
    strategy: string;
    trades: number;
    pnl: number;
    wins: number;
}

export interface PositionSnapshot {
    key: string;
    market_id: string;
    strategy: string;
    side: string;
    quantity: string;
    avg_entry_price: string;
    unrealized_pnl: number;
    realized_pnl: number;
    question: string;
    url: string;
}

export interface EquityPoint {
    timestamp: number;
    equity: number;
    trade_count: number;
}

export interface ScannerOpportunity {
    market_id: string;
    question: string;
    category: string;
    yes_price: number;
    no_price: number;
    implied_prob: number;
    estimated_true_prob: number;
    bias_bps: number;
    volume: number;
    score: number;
    suggested_action: string;
    detected_at: number;
}

export interface TradeRecord {
    market_id: string;
    strategy: string;
    side: string;
    price: string;
    quantity: string;
    fee: string;
    pnl: number;
    timestamp: string;
}

export interface TradesPage {
    trades: TradeRecord[];
    total: number;
    page: number;
    per_page: number;
}

export interface ConfigResponse {
    mode: string;
    max_exposure_usd: number;
    max_positions: number;
    max_position_pct: number;
    loop_interval_ms: number;
    enabled_strategies: string[];
    risk: RiskSummary;
    flb_params: FlbParamsSummary;
}

export interface RiskSummary {
    circuit_breaker_consecutive_losses: number;
    daily_loss_limit_pct: number;
    weekly_loss_limit_pct: number;
}

export interface FlbParamsSummary {
    min_bias_bps: number;
    max_no_price: number;
    min_volume: number;
}

export interface BotEvent {
    type: 'Status' | 'Trade' | 'Scanner' | 'Positions' | 'Equity';
    data: any;
}

async function apiFetch<T>(path: string): Promise<T> {
    const res = await fetch(path);
    if (!res.ok) throw new Error(`API error: ${res.status}`);
    return res.json();
}

export async function fetchStatus(): Promise<StatusSnapshot> {
    return apiFetch('/api/status');
}

export async function fetchPositions(): Promise<PositionSnapshot[]> {
    return apiFetch('/api/positions');
}

export async function fetchTrades(page = 1, perPage = 50, strategy?: string): Promise<TradesPage> {
    let url = `/api/trades?page=${page}&per_page=${perPage}`;
    if (strategy) url += `&strategy=${encodeURIComponent(strategy)}`;
    return apiFetch(url);
}

export async function fetchEquity(): Promise<EquityPoint[]> {
    return apiFetch('/api/equity');
}

export async function fetchScanner(): Promise<ScannerOpportunity[]> {
    return apiFetch('/api/scanner');
}

export async function fetchConfig(): Promise<ConfigResponse> {
    return apiFetch('/api/config');
}

export async function killBot(token?: string): Promise<{ status: string; message: string }> {
    const headers: Record<string, string> = {};
    if (token) headers['X-Kill-Token'] = token;
    const res = await fetch('/api/kill', { method: 'POST', headers });
    if (res.status === 401) throw new Error('unauthorized');
    if (!res.ok) throw new Error(`Kill failed: ${res.status}`);
    return res.json();
}
