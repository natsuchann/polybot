#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
COMPOSE_FILE="$PROJECT_ROOT/infra/docker-compose.yml"
COMPOSE_CMD="docker compose -f $COMPOSE_FILE"

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

log_info()  { echo -e "${GREEN}[INFO]${NC}  $*"; }
log_warn()  { echo -e "${YELLOW}[WARN]${NC}  $*"; }
log_error() { echo -e "${RED}[ERROR]${NC} $*"; }

usage() {
    cat <<EOF
Polybot Deployment Helper

Usage: $(basename "$0") <command> [options]

Commands:
  up          Start all services (infra + production)
  down        Stop all services
  restart     Restart all services (or specific service)
  status      Show service status
  logs        Tail logs (all or specific service)
  health      Run health checks against all services

Options:
  --infra-only    Only start infrastructure (redis, clickhouse, prometheus, grafana)

Examples:
  $(basename "$0") up
  $(basename "$0") up --infra-only
  $(basename "$0") restart polybot-python
  $(basename "$0") logs polybot-rust
  $(basename "$0") health
EOF
}

cmd_up() {
    if [[ "${1:-}" == "--infra-only" ]]; then
        log_info "Starting infrastructure services..."
        $COMPOSE_CMD up -d redis clickhouse prometheus grafana alertmanager
    else
        log_info "Starting all services (infra + production)..."
        $COMPOSE_CMD --profile production up -d
    fi
    log_info "Services started. Run '$(basename "$0") status' to check."
}

cmd_down() {
    log_info "Stopping all services..."
    $COMPOSE_CMD --profile production down
    log_info "All services stopped."
}

cmd_restart() {
    local service="${1:-}"
    if [[ -n "$service" ]]; then
        log_info "Restarting $service..."
        $COMPOSE_CMD restart "$service"
    else
        log_info "Restarting all services..."
        $COMPOSE_CMD --profile production restart
    fi
    log_info "Restart complete."
}

cmd_status() {
    log_info "Service status:"
    $COMPOSE_CMD --profile production ps
}

cmd_logs() {
    local service="${1:-}"
    if [[ -n "$service" ]]; then
        $COMPOSE_CMD logs -f --tail=100 "$service"
    else
        $COMPOSE_CMD --profile production logs -f --tail=50
    fi
}

cmd_health() {
    log_info "Running health checks..."

    local all_ok=true

    # Redis
    if docker compose -f "$COMPOSE_FILE" exec -T redis redis-cli ping 2>/dev/null | grep -q PONG; then
        log_info "Redis:           OK"
    else
        log_error "Redis:           FAIL"
        all_ok=false
    fi

    # ClickHouse
    if curl -sf http://localhost:8123/ping >/dev/null 2>&1; then
        log_info "ClickHouse:      OK"
    else
        log_error "ClickHouse:      FAIL"
        all_ok=false
    fi

    # Prometheus
    if curl -sf http://localhost:9090/-/healthy >/dev/null 2>&1; then
        log_info "Prometheus:      OK"
    else
        log_error "Prometheus:      FAIL"
        all_ok=false
    fi

    # Grafana
    if curl -sf http://localhost:3000/api/health >/dev/null 2>&1; then
        log_info "Grafana:         OK"
    else
        log_error "Grafana:         FAIL"
        all_ok=false
    fi

    # Alertmanager
    if curl -sf http://localhost:9093/-/healthy >/dev/null 2>&1; then
        log_info "Alertmanager:    OK"
    else
        log_error "Alertmanager:    FAIL"
        all_ok=false
    fi

    # Polybot Python
    if curl -sf http://localhost:8080/health >/dev/null 2>&1; then
        log_info "Polybot Python:  OK"
    else
        log_warn "Polybot Python:  UNAVAILABLE (may not be in production profile)"
    fi

    # Polybot Rust
    if curl -sf http://localhost:3001/health >/dev/null 2>&1; then
        log_info "Polybot Rust:    OK"
    else
        log_warn "Polybot Rust:    UNAVAILABLE (may not be in production profile)"
    fi

    if $all_ok; then
        log_info "All core services healthy."
    else
        log_error "Some services are unhealthy!"
        exit 1
    fi
}

# --- Main ---
if [[ $# -lt 1 ]]; then
    usage
    exit 1
fi

command="$1"
shift

case "$command" in
    up)      cmd_up "$@" ;;
    down)    cmd_down "$@" ;;
    restart) cmd_restart "$@" ;;
    status)  cmd_status "$@" ;;
    logs)    cmd_logs "$@" ;;
    health)  cmd_health "$@" ;;
    help|-h|--help) usage ;;
    *)
        log_error "Unknown command: $command"
        usage
        exit 1
        ;;
esac
