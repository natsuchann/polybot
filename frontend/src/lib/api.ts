const API_BASE = '/api';

export interface Position {
  market: string;
  side: 'long' | 'short';
  quantity: number;
  entry_price: number;
  current_price: number;
  unrealized_pnl: number;
  realized_pnl: number;
  strategy: string;
}

export interface Order {
  id: string;
  market: string;
  side: 'buy' | 'sell';
  order_type: string;
  quantity: number;
  price: number | null;
  status: string;
  created_at: string;
}

export interface HealthStatus {
  status: string;
  mode: string;
  uptime_seconds: number;
  total_pnl: number;
  exposure: number;
  open_positions: number;
  circuit_breaker: string;
  strategies: StrategyMetrics[];
}

export interface StrategyMetrics {
  name: string;
  type: string;
  status: string;
  target: string;
  pnl: number;
  trades: number;
  win_rate: number;
}

async function apiFetch<T>(path: string): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`);
  if (!response.ok) {
    throw new Error(`API error: ${response.status} ${response.statusText}`);
  }
  return response.json();
}

export function fetchHealth(): Promise<HealthStatus> {
  return apiFetch<HealthStatus>('/health');
}

export function fetchPositions(): Promise<Position[]> {
  return apiFetch<Position[]>('/positions');
}

export function fetchMetrics(): Promise<StrategyMetrics[]> {
  return apiFetch<StrategyMetrics[]>('/metrics');
}

export function createWebSocket(path: string): WebSocket {
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const host = window.location.host;
  return new WebSocket(`${protocol}//${host}/api${path}`);
}
