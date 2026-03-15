.PHONY: setup build test test-integration test-all lint fmt fmt-check check docker-up docker-down docker-logs paper live backtest prepare-data download-data collect clean help

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

setup: ## Build Rust workspace
	cargo build

build: ## Build in release mode
	cargo build --release

test: ## Run all tests
	cargo test --workspace

test-integration: ## Run integration tests (requires infrastructure)
	cargo test --workspace -- --ignored

test-all: ## Run all tests including integration
	cargo test --workspace && cargo test --workspace -- --ignored

lint: ## Run clippy linter
	cargo clippy --workspace -- -D warnings

fmt: ## Format code
	cargo fmt --all

fmt-check: ## Check formatting without changes
	cargo fmt --all -- --check

check: test lint ## Run tests and linter

docker-up: ## Start infrastructure (Redis, ClickHouse, Prometheus, Grafana)
	docker compose -f infra/docker-compose.yml up -d

docker-down: ## Stop infrastructure
	docker compose -f infra/docker-compose.yml down

docker-logs: ## Tail infrastructure logs
	docker compose -f infra/docker-compose.yml logs -f

paper: ## Start paper trading
	cargo run --release --bin polybot -- --config config/paper.toml

live: ## Start live trading (use with caution)
	cargo run --release --bin polybot -- --config config/production.toml

backtest: ## Run backtest suite
	cargo test -p polybot-backtest

prepare-data: ## Process raw Polymarket data into backtest-ready Parquet
	cargo run --release --bin prepare-data

prepare-data-sample: ## Process first 1M trades (quick test)
	cargo run --release --bin prepare-data -- --limit 1000000

download-data: ## Download pre-built historical datasets
	scripts/download-data.sh

collect: ## Run market data collector (VPN required for UK)
	cargo test -p polybot-data -- collector --nocapture

clean: ## Clean build artifacts
	cargo clean
