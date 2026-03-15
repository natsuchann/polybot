# Polybot Operational Runbook

## Table of Contents

1. [Startup Procedures](#startup-procedures)
2. [Shutdown Procedures](#shutdown-procedures)
3. [Backup & Restore](#backup--restore)
4. [Monitoring & Alerts](#monitoring--alerts)
5. [Troubleshooting](#troubleshooting)
6. [Emergency Procedures](#emergency-procedures)

---

## Startup Procedures

### Full Stack (Infrastructure + Trading)

```bash
# 1. Ensure VPN is connected (required for Polymarket access)
# 2. Verify .env file is present and populated
cat .env | head -5

# 3. Start all services
./scripts/deploy.sh up

# 4. Verify health
./scripts/deploy.sh health

# 5. Check Grafana dashboard
# Open http://localhost:3000 (admin / polybot)
```

### Infrastructure Only (Development)

```bash
./scripts/deploy.sh up --infra-only
```

### Post-Startup Checklist

- [ ] All health checks pass (`./scripts/deploy.sh health`)
- [ ] Grafana dashboard shows live metrics at http://localhost:3000
- [ ] Prometheus targets are UP at http://localhost:9090/targets
- [ ] Alertmanager is running at http://localhost:9093
- [ ] Redis is accepting connections
- [ ] ClickHouse has the `polymarket` database

---

## Shutdown Procedures

### Graceful Shutdown

```bash
# Stops all services in dependency order
./scripts/deploy.sh down
```

### Emergency Kill (trading only)

```bash
# Hit the kill switch endpoint -- cancels all orders, logs positions
curl -X POST http://localhost:8080/kill
```

After an emergency kill, always take a position snapshot before full shutdown:

```bash
./scripts/deploy.sh down
```

---

## Backup & Restore

### ClickHouse Backup

```bash
# Run the ClickHouse backup script
./scripts/backup_clickhouse.sh
```

### Redis Data

Redis is configured with AOF persistence (`--appendonly yes --appendfsync everysec`). Data is persisted to the `redis-data` Docker volume.

To manually export Redis data:

```bash
docker compose -f infra/docker-compose.yml exec redis redis-cli BGSAVE
docker cp $(docker compose -f infra/docker-compose.yml ps -q redis):/data/dump.rdb ./backups/redis_dump_$(date +%Y%m%d).rdb
```

### Restore from Backup

1. Stop services: `./scripts/deploy.sh down`
2. Restore ClickHouse data from backup
3. Copy Redis dump back into the volume if needed
4. Restart: `./scripts/deploy.sh up`
5. Verify with health checks: `./scripts/deploy.sh health`

---

## Monitoring & Alerts

### Dashboards

| Dashboard | URL | Purpose |
|-----------|-----|---------|
| Polybot Overview | http://localhost:3000/d/polybot-overview | Main trading dashboard |
| Prometheus | http://localhost:9090 | Raw metrics & alert status |
| Alertmanager | http://localhost:9093 | Active alerts & silences |

### Alert Severity Levels

| Alert | Severity | Condition | Notification |
|-------|----------|-----------|-------------|
| BotUnhealthy | Critical | Bot service down > 2m | Telegram |
| LargeDrawdown | Critical | P&L < -$50 | Telegram |
| CircuitBreakerTripped | Critical | CB in HALTED state | Telegram |
| HighRedisLag | Warning | Redis lag > 5s for 1m | Discord |
| HighOrderLatency | Warning | p95 latency > 2s for 5m | Discord |

### Silencing Alerts

```bash
# Via Alertmanager UI: http://localhost:9093/#/silences
# Or via API:
curl -X POST http://localhost:9093/api/v2/silences -d '{
  "matchers": [{"name": "alertname", "value": "HighRedisLag"}],
  "startsAt": "2024-01-01T00:00:00Z",
  "endsAt": "2024-01-01T01:00:00Z",
  "createdBy": "operator",
  "comment": "Maintenance window"
}'
```

---

## Troubleshooting

### Service Won't Start

```bash
# Check logs for the failing service
./scripts/deploy.sh logs polybot

# Check resource usage
docker stats

# Verify .env file exists and has required variables
grep -c "POLYMARKET_PRIVATE_KEY" .env
```

### High Redis Lag

1. Check Redis memory usage: `docker compose -f infra/docker-compose.yml exec redis redis-cli INFO memory`
2. Check if the bot is processing messages: look at `polybot_redis_lag_seconds` in Grafana
3. Restart the bot: `./scripts/deploy.sh restart polybot`

### High Order Latency

1. Check Polymarket API status
2. Verify VPN connection is stable
3. Check the order latency distribution panel in Grafana
4. If persistent, consider reducing order rate

### Circuit Breaker Tripped

1. Check the Grafana "Circuit Breaker & Risk" row for the trigger reason
2. Review recent trades and P&L
3. If safe to resume: restart the bot to reset the breaker
4. If not safe: leave halted and investigate

### ClickHouse Disk Usage

```bash
# Check disk usage
docker compose -f infra/docker-compose.yml exec clickhouse clickhouse-client --query "SELECT database, table, formatReadableSize(sum(bytes_on_disk)) FROM system.parts GROUP BY database, table ORDER BY sum(bytes_on_disk) DESC"
```

### WebSocket Disconnections

1. Check `polybot_ws_reconnections_total` in Grafana
2. Review bot logs: `./scripts/deploy.sh logs polybot`
3. Verify network / VPN connectivity
4. If persistent, restart: `./scripts/deploy.sh restart polybot`

---

## Emergency Procedures

### 1. Immediate Trading Halt

```bash
# Option A: Kill switch (graceful -- cancels orders, logs state)
curl -X POST http://localhost:8080/kill

# Option B: Force stop trading service only
docker compose -f infra/docker-compose.yml stop polybot
```

### 2. Full Emergency Shutdown

```bash
# 1. Kill switch
curl -X POST http://localhost:8080/kill

# 2. Stop everything
./scripts/deploy.sh down
```

### 3. Recovery After Emergency

```bash
# 1. Investigate root cause from logs
./scripts/deploy.sh logs polybot 2>&1 | tail -200

# 2. Fix the issue

# 3. Start infrastructure first
./scripts/deploy.sh up --infra-only

# 4. Verify infra health
./scripts/deploy.sh health

# 5. Start trading services
./scripts/deploy.sh up

# 6. Monitor closely via Grafana for the first 30 minutes
```

### 4. Lost Connectivity / VPN Down

If VPN drops mid-trade:
1. The WebSocket client will attempt automatic reconnection
2. Monitor `polybot_ws_reconnections_total` in Grafana
3. If reconnection fails after 2 minutes, the `BotUnhealthy` alert fires
4. Reconnect VPN manually and verify with `./scripts/deploy.sh health`

### 5. Contact & Escalation

- All critical alerts go to Telegram
- Warning alerts go to Discord
- Check Alertmanager for active alerts: http://localhost:9093
