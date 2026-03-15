# Monitoring

Polybot exposes Prometheus metrics and integrates with Grafana for visualization. The monitoring stack provides real-time visibility into trading performance, risk state, and system health.

## Prometheus metrics

The bot exposes metrics on the `/metrics` endpoint (default port 8080). Prometheus scrapes this endpoint and stores the time series.

### Available metrics

| Metric | Type | Labels | Description |
|--------|------|--------|-------------|
| `polybot_orders_total` | Counter | strategy, side | Total orders placed |
| `polybot_signals_total` | Counter | strategy, direction | Total signals generated |
| `polybot_errors_total` | Counter | component | Total errors by component |
| `polybot_pnl_total` | Gauge | -- | Total P&L (realized + unrealized) |
| `polybot_pnl_strategy` | Gauge | strategy | P&L per strategy |
| `polybot_exposure_usd` | Gauge | -- | Current total exposure in USD |
| `polybot_strategy_exposure` | Gauge | strategy | Exposure per strategy |
| `polybot_active_positions` | Gauge | -- | Number of open positions |
| `polybot_consecutive_losses` | Gauge | -- | Current consecutive loss count |
| `polybot_circuit_breaker_state` | Gauge | -- | 0=trading, 1=paused, 2=halted |
| `polybot_order_latency_seconds` | Histogram | -- | Order placement latency |

### Querying metrics

Access Prometheus directly at [http://localhost:9090](http://localhost:9090) and use PromQL:

```promql
# Total P&L over time
polybot_pnl_total

# Orders per strategy in the last hour
rate(polybot_orders_total[1h])

# P95 order latency
histogram_quantile(0.95, polybot_order_latency_seconds_bucket)

# Strategy comparison
polybot_pnl_strategy

# Error rate
rate(polybot_errors_total[5m])
```

## Health endpoint

The bot exposes a health check at `GET /health` that returns JSON:

```json
{
  "status": "healthy",
  "mode": "paper",
  "strategies": ["sub_dollar", "correlation", "market_maker", "late_window"],
  "exposure": "45.20",
  "positions": 3,
  "realized_pnl": "12.50",
  "unrealized_pnl": "-2.10",
  "circuit_breaker": "continue"
}
```

The health endpoint is used by:

- Docker health checks (every 15 seconds)
- External monitoring (uptime services, load balancers)
- Manual verification (`curl http://localhost:8080/health`)

## Grafana dashboards

Access Grafana at [http://localhost:3000](http://localhost:3000) (login: admin / polybot).

### Pre-provisioned dashboards

Dashboards are provisioned from `infra/grafana/provisioning/` and include:

**Trading Overview**

- Total P&L over time
- Active positions count
- Exposure utilization
- Circuit breaker state

**Strategy Performance**

- Per-strategy P&L comparison
- Order count by strategy
- Signal generation rate
- Win rate tracking

**Risk Dashboard**

- Consecutive losses gauge
- Daily loss tracking vs circuit breaker thresholds
- Exposure vs limits
- Inventory levels for market maker

**System Health**

- Order latency histogram
- Error rate by component
- Redis event bus throughput
- ClickHouse write rate

### Creating custom dashboards

1. Open Grafana and click "New Dashboard"
2. Add panels using the Prometheus datasource
3. Use ClickHouse datasource for market data queries
4. Save and optionally export to `infra/grafana/provisioning/`

## Alerting

Polybot supports Discord and Telegram alerts for critical events:

### Discord

Set the `DISCORD_WEBHOOK_URL` environment variable to a Discord webhook URL. The bot sends alerts for:

- Circuit breaker state changes
- Kill switch activation
- Position reconciliation discrepancies

### Telegram

Set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` to receive alerts via Telegram.

### Alert events

| Event | Severity | Content |
|-------|----------|---------|
| Circuit breaker PAUSE | Warning | Previous state, daily P&L, consecutive losses |
| Circuit breaker HALT | Critical | Same as pause + all orders cancelled |
| Kill switch | Critical | All positions snapshot, realized P&L |
| Reconciliation mismatch | Warning | Discrepancy details (live mode only) |

## Monitoring architecture

```mermaid
graph LR
    BOT["Polybot<br/>:8080/metrics"] -->|scrape| PROM["Prometheus<br/>:9090"]
    PROM --> GRAF["Grafana<br/>:3000"]
    CH["ClickHouse<br/>:8123"] --> GRAF
    BOT -->|alerts| DISC["Discord"]
    BOT -->|alerts| TELE["Telegram"]
```

## Key alerts to configure

For production deployments, configure Prometheus alerting rules for:

```yaml
# Circuit breaker triggered
- alert: CircuitBreakerHalt
  expr: polybot_circuit_breaker_state == 2
  for: 0m
  labels:
    severity: critical

# High error rate
- alert: HighErrorRate
  expr: rate(polybot_errors_total[5m]) > 0.1
  for: 5m
  labels:
    severity: warning

# No orders placed (strategy may be stuck)
- alert: NoTrading
  expr: rate(polybot_orders_total[30m]) == 0
  for: 30m
  labels:
    severity: info

# Order latency spike
- alert: HighLatency
  expr: histogram_quantile(0.99, polybot_order_latency_seconds_bucket) > 5
  for: 5m
  labels:
    severity: warning
```
