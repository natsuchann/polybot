#!/usr/bin/env bash
# Polybot Autonomous Optimization Runner
# Usage: ./scripts/autonomous.sh [HOURS] [PHASE...]
# Examples:
#   ./scripts/autonomous.sh 4              # Run all phases for 4 hours total
#   ./scripts/autonomous.sh 2 ml exec      # Run ML + execution phases for 2 hours
#   ./scripts/autonomous.sh 8              # Full 8-hour optimization run
#
# Phases: ml, exec, strategy, cleanup, test, all (default)
# Requires: claude CLI in PATH

set -euo pipefail
cd "$(dirname "$0")/.."

HOURS="${1:-4}"
shift 2>/dev/null || true
PHASES=("${@:-all}")
REPORT_DIR="reports/autonomous/$(date +%Y-%m-%d_%H%M)"
START_TIME=$(date +%s)
END_TIME=$((START_TIME + HOURS * 3600))

mkdir -p "$REPORT_DIR"

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$REPORT_DIR/session.log"; }
time_left() { echo $(( (END_TIME - $(date +%s)) / 60 )); }
should_continue() { [ "$(date +%s)" -lt "$END_TIME" ]; }

# Verify build first
log "Verifying build before starting..."
if ! cargo test --workspace > "$REPORT_DIR/pre_test.txt" 2>&1; then
    log "ERROR: Tests fail before starting. Aborting."
    exit 1
fi
log "Build verified. $(grep -c 'test result' "$REPORT_DIR/pre_test.txt") test suites pass."

run_phase() {
    local phase="$1"
    local prompt="$2"
    local max_turns="${3:-50}"

    if ! should_continue; then
        log "Time expired. Skipping phase: $phase"
        return 0
    fi

    log "=== Starting phase: $phase ($(time_left) min remaining) ==="

    claude -p "$prompt" \
        --allowedTools "Read,Edit,Write,Bash(cargo *),Bash(git diff*),Bash(git log*),Bash(git status*),Bash(git add *),Bash(git commit *),Bash(wc *),Bash(ls *),Bash(cat *),Glob,Grep" \
        --max-turns "$max_turns" \
        --verbose \
        > "$REPORT_DIR/${phase}.txt" 2>&1 || true

    log "Phase $phase complete. Output: $REPORT_DIR/${phase}.txt"
}

# ─── Phase definitions ───

phase_ml() {
    run_phase "ml_optimization" "$(cat <<'PROMPT'
You are optimizing the ML pipeline in the polybot trading bot at the current directory.
Read CLAUDE.md for project context and rules.

Focus areas (in priority order):
1. BayesianStacker convergence — verify weights are learning from real trade outcomes
2. Thompson Sampling MAB — verify reward normalization produces correct strategy selection
3. ADWIN drift detection — verify calibration (delta, window size, reset behavior)
4. Kelly criterion — verify regime detection stability and sizing accuracy
5. Signal flow — trace a signal from generation through ML gate to execution, verify no data loss

For each area:
- Read the relevant code
- Check mathematical correctness against published algorithms
- Look for edge cases (NaN, division by zero, overflow)
- If you find a bug, fix it and add a test
- Run cargo test --workspace && cargo clippy --workspace after each fix
- Commit each fix separately with a descriptive message

Do NOT push to remote. Do NOT add new strategies. Do NOT use Python.
PROMPT
)" 50
}

phase_exec() {
    run_phase "execution_hardening" "$(cat <<'PROMPT'
You are hardening the execution engine for live Polymarket trading in the polybot bot at the current directory.
Read CLAUDE.md for project context and rules.

Focus areas (in priority order):
1. CLOB order lifecycle — verify place → fill/cancel → position update → P&L flow
2. EIP-712 signing — verify signature matches payload exactly
3. Fee calculation — verify against Polymarket docs (fee = qty * p * fee_rate * (p*(1-p))^exp)
4. Position reconciliation — verify startup import and fill polling work correctly
5. Kill switch — verify it cancels via engine directly, not just Redis
6. Circuit breaker — verify daily/weekly resets, consecutive loss tracking
7. Order validation — verify price in [0,1], quantity > 0, valid token IDs

For each area:
- Read the relevant code thoroughly
- Check for any hardcoded values, TODO/FIXME comments, or incomplete implementations
- If you find a bug, fix it and add a test
- Run cargo test --workspace && cargo clippy --workspace after each fix
- Commit each fix separately with a descriptive message

Do NOT push to remote. Do NOT modify .env or secrets.
PROMPT
)" 50
}

phase_strategy() {
    run_phase "strategy_optimization" "$(cat <<'PROMPT'
You are optimizing the 4 approved trading strategies in the polybot bot at the current directory.
Read CLAUDE.md for project context and rules.

The 4 strategies: longshot_bias, sub_dollar, negrisk_arb, correlation.

Focus areas:
1. Parameter sensitivity — are thresholds/windows well-calibrated?
2. Edge detection — do strategies correctly identify when an edge exists vs noise?
3. Exit logic — are exit conditions optimal (take profit, stop loss, time-based)?
4. Market filtering — are strategies correctly filtering for liquid, active markets?
5. Regime adaptation — can strategies detect and adapt to the post-Nov-2025 regime change?
6. Signal strength — is the strength calculation meaningful and well-calibrated?

For each strategy:
- Read the full implementation (both strategy/ and backtest signal_generator.rs)
- Verify the math matches the intended algorithm
- Check edge cases (empty orderbooks, single-sided markets, stale data)
- If you find improvements, implement them and add tests
- Run cargo test --workspace && cargo clippy --workspace after each change
- Commit each change separately

Do NOT add new strategies. Do NOT push to remote.
PROMPT
)" 50
}

phase_cleanup() {
    run_phase "code_cleanup" "$(cat <<'PROMPT'
You are cleaning up the polybot trading bot codebase at the current directory.
Read CLAUDE.md for project context and rules.

Focus areas:
1. Dead code — find and remove unused functions, imports, structs, modules
2. TODO/FIXME/HACK comments — address or remove stale ones
3. Duplicate logic — find repeated code that could be consolidated
4. Error handling — replace unwrap() with proper error handling where it could panic in production
5. Logging — ensure critical paths have appropriate tracing spans/events
6. Config — verify all config fields are used and documented
7. Test coverage — add tests for untested critical paths

Rules:
- Only remove code if you're CERTAIN it's unused (grep for references first)
- Don't refactor working code just for style — only fix actual problems
- Run cargo test --workspace && cargo clippy --workspace after each change
- Commit each change separately
- Keep changes small and reversible

Do NOT push to remote. Do NOT add Python. Do NOT add new strategies.
PROMPT
)" 50
}

phase_test() {
    run_phase "test_verification" "$(cat <<'PROMPT'
You are verifying and improving the test suite for the polybot trading bot at the current directory.
Read CLAUDE.md for project context and rules.

Focus areas:
1. Run cargo test --workspace and verify all tests pass
2. Check test coverage of critical paths:
   - ML pipeline (BayesianStacker, MAB, ADWIN, Kelly)
   - Execution engine (paper + live order flow)
   - Strategy signal generation (all 4 strategies)
   - Fee calculations
   - Circuit breaker logic
   - Position tracking and reconciliation
3. Add integration tests that verify end-to-end signal → execution flow
4. Add edge case tests for:
   - Empty market data
   - Extreme prices (0.001, 0.999)
   - Very large/small quantities
   - Concurrent operations
5. Fix any flaky or incorrect test assertions

After all improvements:
- Run cargo test --workspace — must be 100% pass
- Run cargo clippy --workspace — zero warnings
- Commit all changes with descriptive messages

Do NOT push to remote.
PROMPT
)" 50
}

# ─── Main ───

log "Autonomous optimization starting: ${HOURS}h, phases: ${PHASES[*]}"
log "Reports: $REPORT_DIR"

for phase in "${PHASES[@]}"; do
    case "$phase" in
        ml)       phase_ml ;;
        exec)     phase_exec ;;
        strategy) phase_strategy ;;
        cleanup)  phase_cleanup ;;
        test)     phase_test ;;
        all)
            phase_ml
            phase_exec
            phase_strategy
            phase_cleanup
            phase_test
            ;;
        *)
            log "Unknown phase: $phase"
            ;;
    esac
done

# Final verification
log "=== Final verification ==="
if cargo test --workspace > "$REPORT_DIR/post_test.txt" 2>&1; then
    TOTAL=$(grep -c 'passed' "$REPORT_DIR/post_test.txt" || echo "0")
    log "All tests pass ($TOTAL suites)"
else
    log "WARNING: Some tests fail after autonomous run. Check $REPORT_DIR/post_test.txt"
fi

cargo clippy --workspace > "$REPORT_DIR/post_clippy.txt" 2>&1 || true
WARNINGS=$(grep -c 'warning' "$REPORT_DIR/post_clippy.txt" || echo "0")
log "Clippy warnings: $WARNINGS"

# Git summary
COMMITS=$(git log --oneline --since="$HOURS hours ago" | wc -l)
log "Commits made this session: $COMMITS"
git log --oneline --since="$HOURS hours ago" >> "$REPORT_DIR/session.log" 2>/dev/null || true

log "=== Autonomous session complete ==="
log "Duration: ${HOURS}h, Phases: ${PHASES[*]}, Commits: $COMMITS"
