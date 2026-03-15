# Contributing to Polybot

Thank you for your interest in contributing to Polybot. This document outlines the process for contributing to the project.

## Prerequisites

- Rust (stable, 2024 edition)
- Docker and Docker Compose

## Getting Started

1. Fork the repository and clone your fork:
   ```bash
   git clone https://github.com/<your-username>/polybot.git
   cd polybot
   ```

2. Set up the development environment:
   ```bash
   cp .env.example .env    # fill in required API keys
   cargo build             # build Rust workspace
   ```

3. Start infrastructure services:
   ```bash
   cd infra && docker compose up -d
   ```

## Code Style

- **Linter:** clippy (`cargo clippy --workspace`)
- **Formatter:** rustfmt (`cargo fmt --all`)
- **Decimal types:** Use `rust_decimal::Decimal` for prices (never `f64`)
- **Logging:** tracing

## Testing

All tests must pass before submitting a pull request.

```bash
# Run all tests
cargo test --workspace

# Lint
cargo clippy --workspace

# Format check
cargo fmt --all -- --check

# Full check
cargo test --workspace && cargo clippy --workspace
```

### Testing Requirements

- **New features** must include unit tests.
- **API changes** (REST endpoints, Redis messages, config schema) must include integration tests.
- **Strategy changes** should include backtest results demonstrating the impact.

## Commit Messages

Use [Conventional Commits](https://www.conventionalcommits.org/):

```
type(scope): description
```

Examples:
- `feat(strategy): add momentum factor to market maker`
- `fix(execution): handle partial fill edge case`
- `refactor(data): simplify collector batch logic`
- `test(risk): add circuit breaker threshold tests`
- `docs(readme): update architecture diagram`

Common types: `feat`, `fix`, `refactor`, `test`, `docs`, `chore`, `perf`, `ci`

## Pull Request Process

1. Create a feature branch from `main`:
   ```bash
   git checkout -b feat/my-feature main
   ```

2. Make your changes and commit using conventional commits.

3. Run the full test suite and linters (see Testing above).

4. Push your branch and open a pull request against `main`.

5. Fill in the PR template with a description of changes, motivation, and test plan.

6. Address any review feedback.

## Project Layout

See the [README](README.md) for the full project structure. Key directories:

- `crates/` -- Rust workspace (all active code: strategies, backtesting, data, execution, ML, MCP)
- `python/` -- Legacy code, fully replaced by Rust crates
- `config/` -- TOML configuration files
- `infra/` -- Docker Compose and monitoring setup
