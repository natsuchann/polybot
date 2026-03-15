# Installation

This guide walks through setting up Polybot from scratch on a fresh machine.

## Prerequisites

You need the following tools installed before proceeding:

| Tool | Version | Purpose |
|------|---------|---------|
| Rust | 2024 edition (1.85+) | All application code (strategies, ML, execution, data) |
| Docker + Compose | latest | Infrastructure (Redis, ClickHouse, etc.) |
| Git | latest | Source control |

### Installing prerequisites

=== "Linux / macOS"

    ```bash
    # Rust
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

    # Docker
    # Follow https://docs.docker.com/engine/install/ for your distro
    ```

=== "Windows"

    ```powershell
    # Rust
    winget install Rustlang.Rustup

    # Docker Desktop
    winget install Docker.DockerDesktop
    ```

## Clone and set up

```bash
git clone https://github.com/teren/polybot.git
cd polybot
```

### Install all dependencies

```bash
cargo build
```

This compiles the Rust workspace (8 crates).

### Environment variables

Copy the example environment file and fill in your credentials:

```bash
cp .env.example .env
```

Required variables:

| Variable | Description |
|----------|-------------|
| `POLYMARKET_PRIVATE_KEY` | Ethereum private key for the trading wallet |
| `GROQ_API_KEY` | Free API key from [groq.com](https://groq.com) |

Optional variables:

| Variable | Description |
|----------|-------------|
| `CEREBRAS_API_KEY` | Free API key from Cerebras |
| `FRED_API_KEY` | Federal Reserve Economic Data API |
| `DISCORD_WEBHOOK_URL` | Discord alerts |
| `TELEGRAM_BOT_TOKEN` | Telegram alerts |
| `TELEGRAM_CHAT_ID` | Telegram chat for alerts |
| `POLYMARKET_PROXY` | Proxy URL for Polymarket access |
| `VPN_ENABLED` | Set to `true` if using VPN |

!!! warning "Security"
    Never commit your `.env` file. Use a dedicated hot wallet with limited funds for trading. The `.env` file is already in `.gitignore`.

## Start infrastructure

Polybot requires Redis, ClickHouse, Prometheus, and Grafana. These run as Docker containers:

```bash
make docker-up
```

Verify all services are healthy:

```bash
docker compose -f infra/docker-compose.yml ps
```

You should see four services running: `redis`, `clickhouse`, `prometheus`, and `grafana`.

| Service | Port | Purpose |
|---------|------|---------|
| Redis | 6379 | Event bus and caching |
| ClickHouse | 8123, 9000 | Time-series data storage |
| Prometheus | 9090 | Metrics collection |
| Grafana | 3000 | Dashboards (password: `polybot`) |

## Verify installation

Run the full test suite to confirm everything is working:

```bash
make test
```

This runs `cargo test --workspace` across all 8 crates.

For a more thorough check including integration tests (requires running infrastructure):

```bash
make test-all
```

## Next steps

- [Configuration](configuration.md) -- customize trading parameters
- [First Run](first-run.md) -- start paper trading
- [VPN Setup](vpn-setup.md) -- required for UK users
