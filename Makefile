.PHONY: setup build test lint fmt fmt-check docker-up docker-down docker-logs paper live clean help

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

setup: ## Build Rust workspace
	cargo build

build: ## Build in release mode
	cargo build --release

test: ## Run all tests
	cargo test --workspace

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
	cargo run --release --bin polybot-backtest

clean: ## Clean build artifacts
	cargo clean
