# Production Deployment

This guide covers hardening Polybot for live trading with real capital.

!!! warning "Risk of loss"
    Live trading involves real financial risk. Start with small amounts, monitor closely, and ensure all safety mechanisms are working before increasing exposure.

## Pre-deployment checklist

Before going live, complete every item:

- [ ] All tests pass (`make test-all`)
- [ ] Paper trading ran successfully for at least a week
- [ ] Backtest results are positive with walk-forward validation
- [ ] Kill switch tested (`curl -X POST http://localhost:8080/kill` from localhost, or with `X-Kill-Token` header if `POLYBOT_KILL_TOKEN` is set)
- [ ] Circuit breaker tested (verify it halts trading after consecutive losses)
- [ ] Alerting configured and tested (Discord or Telegram)
- [ ] VPN / split routing verified (if applicable)
- [ ] Hot wallet funded with limited capital
- [ ] `.env` file secured with correct production credentials
- [ ] Position reconciliation tested in paper mode
- [ ] Monitoring dashboards accessible

## Production configuration

The production config (`config/production.toml`) uses tighter risk limits than paper:

```toml
[trading]
mode = "live"
max_exposure_usd = 1000
max_positions = 25
max_position_pct = 8.0

[risk]
circuit_breaker_consecutive_losses = 3       # Halt after 3 consecutive losses
circuit_breaker_daily_loss_pct = 10.0         # Halt at 10% daily loss
circuit_breaker_weekly_loss_pct = 20.0        # Halt at 20% weekly loss
half_kelly_window = 200                       # Longer window for Kelly sizing
inventory_limit_pct = 25.0                    # Tighter inventory limit
inventory_warn_pct = 20.0                     # Earlier warning
inventory_force_reduce_pct = 35.0             # Earlier force-reduce
```

Key differences from paper:

| Setting | Paper | Production | Reason |
|---------|-------|------------|--------|
| Consecutive loss limit | 5 | 3 | Faster halt to preserve capital |
| Daily loss limit | 20% | 10% | Tighter downside protection |
| Weekly loss limit | 35% | 20% | Limit weekly drawdown |
| Kelly window | 100 | 200 | More stable allocation estimates |
| Market maker spread | 50 bps | 40 bps | Tighter spread for better fills |
| AI arb min edge | 10% | 20% | Higher confidence requirement |
| Sub-dollar min profit | 10 bps | 15 bps | Account for live execution slippage |

## Safety features

### Kill switch

The kill switch provides immediate emergency shutdown:

```bash
# HTTP trigger
curl -X POST http://localhost:8080/kill

# Keyboard trigger
# Press Ctrl+C in the terminal running the bot
```

When activated, the kill switch:

1. Sends cancel-all orders to the execution engine
2. Logs all current positions with market IDs, quantities, and P&L
3. Sets circuit breaker to SHUTDOWN state
4. Sends an alert via Discord/Telegram
5. Stops the bot gracefully

### Circuit breaker

The circuit breaker monitors P&L and automatically halts trading:

| State | Trigger | Action |
|-------|---------|--------|
| CONTINUE | Normal operation | All strategies active |
| PAUSE | N consecutive losses | Skip new signals temporarily |
| HALT | Daily or weekly loss limit hit | Cancel all open orders, stop trading |
| SHUTDOWN | Kill switch or fatal error | Cancel all, log positions, stop bot |

In live mode, transitioning to HALT automatically cancels all open orders on the CLOB.

### Exposure limits

The exposure manager enforces capital limits:

- **Total exposure**: capped at `max_exposure_usd`
- **Per-strategy exposure**: proportional to MetaController allocation
- **Per-position**: capped at `max_position_pct` of portfolio

Any signal that would exceed these limits is blocked and logged.

### Position reconciliation

In live mode, the bot periodically compares its internal position state against the Polymarket API. Reconciliation detects:

- Missing positions (bot thinks it has a position that the API does not show)
- Extra positions (API shows a position the bot does not track)
- Quantity mismatches (local and API quantities differ)

## Deployment options

### Option 1: Local process + Docker infrastructure

Run infrastructure in Docker, application locally:

```bash
make docker-up
make live
```

Simplest option, good for initial deployment. Monitor from the same machine.

### Option 2: Full Docker deployment

Run everything in Docker:

```bash
docker compose -f infra/docker-compose.yml --profile production up -d
```

Requires `.env` file with all credentials. Application container restarts automatically.

### Option 3: Cloud deployment

For 24/7 operation, deploy to a cloud server:

1. Set up a VM (2+ CPU, 4+ GB RAM)
2. Install Docker and Docker Compose
3. Clone the repository
4. Create `.env` with production credentials
5. Run the full Docker stack
6. Configure cloud monitoring (Grafana Cloud, Datadog, etc.)

## Wallet security

- Use a **dedicated hot wallet** with limited funds (only what you are willing to risk)
- Never use your main wallet for bot trading
- Set `max_exposure_usd` to a fraction of the wallet balance
- Monitor wallet balance independently of the bot
- Keep the private key in `.env` only (never in config files or source code)

## Monitoring in production

Essential monitoring for production:

1. **Health endpoint**: poll `GET /health` every 30 seconds
2. **Grafana dashboards**: P&L, exposure, circuit breaker state
3. **Alerting**: Discord/Telegram for circuit breaker events and kills
4. **Log aggregation**: collect structured log output for forensic analysis
5. **Process monitoring**: ensure the bot process stays alive (use systemd or Docker restart policy)

## Incident response

If something goes wrong:

1. **Trigger kill switch** immediately: `curl -X POST http://localhost:8080/kill`
2. **Check positions** in the kill switch log output
3. **Verify cancellations** via Polymarket UI
4. **Review logs** for the root cause
5. **Do not restart** until the issue is understood and fixed
6. **Start in paper mode** to validate the fix before going live again
