#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DATA_DIR="$PROJECT_ROOT/data"

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

log_info()  { echo -e "${GREEN}[INFO]${NC}  $*"; }
log_warn()  { echo -e "${YELLOW}[WARN]${NC}  $*"; }

mkdir -p "$DATA_DIR"

# Tier 1a: poly_data (on-chain trade history)
if [ -d "$DATA_DIR/poly_data" ]; then
    log_info "poly_data already exists, pulling latest..."
    cd "$DATA_DIR/poly_data" && git pull --ff-only 2>/dev/null || log_warn "poly_data pull failed (may be on different branch)"
    cd "$PROJECT_ROOT"
else
    log_info "Cloning warproxxx/poly_data..."
    git clone --depth 1 https://github.com/warproxxx/poly_data.git "$DATA_DIR/poly_data"
fi

# Tier 1b: pmxt (hourly orderbook snapshots)
if [ -d "$DATA_DIR/pmxt" ]; then
    log_info "pmxt already exists, skipping."
else
    log_info "Creating pmxt directory (download snapshots from pmxt.dev manually)..."
    mkdir -p "$DATA_DIR/pmxt"
    log_warn "Visit https://pmxt.dev to download orderbook snapshots into data/pmxt/"
fi

# Tier 1c: kaggle (community datasets)
if [ -d "$DATA_DIR/kaggle" ]; then
    log_info "kaggle directory already exists, skipping."
else
    log_info "Creating kaggle directory..."
    mkdir -p "$DATA_DIR/kaggle"
    log_warn "Download Polymarket datasets from Kaggle into data/kaggle/"
fi

# Parquet output directory
mkdir -p "$DATA_DIR/parquet"

log_info "Data directories ready. Run 'make collect' to fetch current market data."
