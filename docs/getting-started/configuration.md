# Configuration

Polybot uses a layered TOML configuration system. A base config provides defaults, and environment-specific files override only the settings that differ.

## Config file hierarchy

```
config/
  base.toml          # All defaults -- always loaded first
  paper.toml         # Paper trading overrides
  production.toml    # Live trading overrides
```

The bot loads `base.toml` first, then merges the environment file on top. Only keys present in the override file are changed; everything else inherits from `base.toml`.

## Config sections

### `[trading]`

Top-level trading parameters.

```toml
[trading]
mode = "paper"           # "paper" or "live"
max_exposure_usd = 100   # Maximum total exposure in USD
max_positions = 15       # Maximum number of simultaneous positions
max_position_pct = 5.0   # Maximum single position as % of portfolio
```

| Field | Paper | Production | Description |
|-------|-------|------------|-------------|
| `mode` | `"paper"` | `"live"` | Paper simulates fills locally; live sends to CLOB |
| `max_exposure_usd` | 100 | 1000 | Total dollar exposure cap |
| `max_positions` | 15 | 25 | Concurrent position limit |
| `max_position_pct` | 5.0 | 8.0 | Single position concentration limit |

### `[risk]`

Risk management and circuit breaker settings.

```toml
[risk]
circuit_breaker_consecutive_losses = 3
circuit_breaker_daily_loss_pct = 15.0
circuit_breaker_weekly_loss_pct = 25.0
half_kelly_window = 100
inventory_limit_pct = 30.0
inventory_warn_pct = 25.0
inventory_force_reduce_pct = 40.0
```

The circuit breaker has three states:

- **CONTINUE** -- normal trading
- **PAUSE** -- temporarily halt signal processing after consecutive losses
- **HALT** -- cancel all open orders and stop trading (triggered by daily/weekly loss limits)

!!! warning "Production tightening"
    Production uses stricter limits: 3 consecutive losses (vs 5 in paper), 10% daily loss limit (vs 20%), and 20% weekly loss limit (vs 35%).

### `[redis]`

```toml
[redis]
url = "redis://localhost:6379"
```

### `[clickhouse]`

```toml
[clickhouse]
url = "http://localhost:8123"
database = "polymarket"
```

### `[monitoring]`

```toml
[monitoring]
prometheus_port = 9090
health_check_port = 8080
```

The health check endpoint (`GET /health`) returns JSON with the bot's current state:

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

### `[strategies.*]`

Each strategy has its own configuration section. All strategies share an `enabled` boolean and `target_categories` list. Strategy-specific parameters vary.

```toml
[strategies.market_maker]
enabled = true
spread_bps = 50
min_spread_bps = 20
inventory_limit = 0.3
target_categories = ["Crypto"]
requires_fee_enabled = true

[strategies.ai_arb]
enabled = false
min_edge_pct = 15.0
groq_model = "llama-3.3-70b-versatile"
ollama_model = "mistral"
ensemble_weights = [0.5, 0.3, 0.2]
exclude_categories = ["Crypto"]
prefer_fee_free = true
```

!!! tip "Category targeting"
    Strategies can target specific market categories or exclude them. An empty `target_categories` list means "all categories." The `prefer_fee_free` flag prioritizes markets without Polymarket fees (politics, economics, pop culture).

## Environment variables

Environment variables override config file values where applicable. The bot reads `.env` on startup.

Key environment variables:

```bash
# Required
POLYMARKET_PRIVATE_KEY=0x...
GROQ_API_KEY=gsk_...

# Infrastructure (override config file URLs)
REDIS_URL=redis://localhost:6379
CLICKHOUSE_URL=http://localhost:8123

# Optional services
CEREBRAS_API_KEY=...
FRED_API_KEY=...
DISCORD_WEBHOOK_URL=https://discord.com/api/webhooks/...
TELEGRAM_BOT_TOKEN=...
TELEGRAM_CHAT_ID=...

# VPN / proxy
POLYMARKET_PROXY=socks5://...
VPN_ENABLED=true
```

## Switching environments

To run with a specific config:

```bash
# Paper trading (default)
make paper

# Live trading
make live
```

## Creating custom configs

You can create additional config files for testing. Only include the keys you want to override:

```toml
# config/test-conservative.toml
[trading]
mode = "paper"
max_exposure_usd = 50

[strategies.market_maker]
enabled = false

[strategies.sub_dollar]
enabled = true
min_profit_bps = 25
```
