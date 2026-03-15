# Docker Setup

Polybot uses Docker Compose to manage its infrastructure services. The infrastructure stack includes Redis, ClickHouse, Prometheus, and Grafana. The Polybot application can optionally run in a container as well.

## Quick start

```bash
# Start infrastructure services
make docker-up

# Check status
docker compose -f infra/docker-compose.yml ps

# View logs
make docker-logs

# Stop everything
make docker-down
```

## Services

### Infrastructure (always running)

| Service | Image | Ports | Purpose |
|---------|-------|-------|---------|
| Redis | `redis:7-alpine` | 6379 | Event bus and caching |
| ClickHouse | `clickhouse/clickhouse-server:24-alpine` | 8123, 9000 | Time-series data storage |
| Prometheus | `prom/prometheus:v2.54.0` | 9090 | Metrics collection |
| Grafana | `grafana/grafana:11.2.0` | 3000 | Dashboards and visualization |

### Application (production profile)

| Service | Dockerfile | Ports | Purpose |
|---------|-----------|-------|---------|
| polybot | `infra/Dockerfile` | 8080, 3001 | Polybot binary (orchestrator, WebSocket, execution) |

The application service is behind the `production` profile and only starts when explicitly requested.

## Infrastructure details

### Redis

```yaml
redis:
  image: redis:7-alpine
  ports: ["6379:6379"]
  command: redis-server --maxmemory 512mb --maxmemory-policy allkeys-lru
  volumes: ["redis-data:/data"]
```

- **Max memory**: 512 MB with LRU eviction
- **Persistence**: data volume persists across restarts
- **Health check**: `redis-cli ping` every 5 seconds

### ClickHouse

```yaml
clickhouse:
  image: clickhouse/clickhouse-server:24-alpine
  ports: ["8123:8123", "9000:9000"]
  environment:
    CLICKHOUSE_DB: polymarket
    CLICKHOUSE_USER: default
    CLICKHOUSE_PASSWORD: ""
```

- **Port 8123**: HTTP interface
- **Port 9000**: Native protocol (used by Rust client)
- **Init script**: `infra/clickhouse/init.sql` creates tables on first start
- **Persistence**: data volume persists across restarts

### Prometheus

```yaml
prometheus:
  image: prom/prometheus:v2.54.0
  ports: ["9090:9090"]
  command:
    - '--config.file=/etc/prometheus/prometheus.yml'
    - '--storage.tsdb.retention.time=30d'
```

- **Retention**: 30 days of metrics history
- **Config**: `infra/prometheus/prometheus.yml` defines scrape targets
- **Scrapes**: the bot's `/metrics` endpoint

### Grafana

```yaml
grafana:
  image: grafana/grafana:11.2.0
  ports: ["3000:3000"]
  environment:
    GF_SECURITY_ADMIN_PASSWORD: polybot
    GF_INSTALL_PLUGINS: grafana-clickhouse-datasource
```

- **Login**: admin / `polybot`
- **Plugins**: ClickHouse datasource plugin installed automatically
- **Provisioning**: pre-configured dashboards in `infra/grafana/provisioning/`
- **Depends on**: ClickHouse and Prometheus

## Running application containers

For production deployment, start the full stack including the application service:

```bash
docker compose -f infra/docker-compose.yml --profile production up -d
```

The application container needs environment variables. Create a `.env` file in the project root (it is read by Docker Compose):

```bash
TRADING_MODE=paper
MAX_EXPOSURE_USD=100
POLYMARKET_PRIVATE_KEY=0x...
POLYMARKET_API_KEY=...
POLYMARKET_API_SECRET=...
POLYMARKET_API_PASSPHRASE=...
GROQ_API_KEY=gsk_...
```

### Application container

The Polybot container runs the orchestrator binary, which handles WebSocket connections, strategy evaluation, and order execution in a single process. It:

- Connects to Redis and ClickHouse via internal Docker networking
- Exposes port 8080 for health checks and Prometheus scraping
- Exposes port 3001 for the MCP server
- Restarts automatically unless explicitly stopped
- Waits for Redis and ClickHouse to be healthy before starting

## Volumes

Four named volumes persist data across container restarts:

| Volume | Service | Content |
|--------|---------|---------|
| `redis-data` | Redis | In-memory data snapshots |
| `clickhouse-data` | ClickHouse | Market data, trades, metrics |
| `prometheus-data` | Prometheus | 30 days of time-series metrics |
| `grafana-data` | Grafana | Dashboard configurations, user settings |

To reset all data:

```bash
make docker-down
docker volume rm infra_redis-data infra_clickhouse-data infra_prometheus-data infra_grafana-data
make docker-up
```

!!! warning "Data loss"
    Removing volumes deletes all stored market data, metrics history, and dashboard customizations. Only do this if you want a clean slate.

## Development vs production

For development, run infrastructure in Docker but the application locally:

```bash
# Start infrastructure
make docker-up

# Run bot locally (connects to Docker services)
make paper
```

For production, run everything in Docker:

```bash
docker compose -f infra/docker-compose.yml --profile production up -d
```
