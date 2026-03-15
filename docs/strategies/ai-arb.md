# AI Arbitrage Strategy

The AI arb strategy uses an ensemble of large language models to estimate the probability of prediction market outcomes, then trades when the model's estimate diverges significantly from the market price.

## How it works

1. **Fetch market context**: question text, category, available information
2. **Query LLM ensemble**: each model independently estimates the probability
3. **Aggregate**: compute weighted median probability from all models
4. **Compare**: if the ensemble estimate diverges from the market price by more than `min_edge_pct`, generate a trading signal
5. **Trade**: buy if the ensemble thinks the market is underpriced; sell if overpriced

## LLM ensemble

The strategy queries multiple LLM providers for each market:

| Provider | Model | Cost | Access |
|----------|-------|------|--------|
| Groq | Llama 3.3 70B | Free | API key |
| Ollama | Mistral | Free | Local |
| Cerebras | LLM | Free | API key |

All providers are accessed through the OpenAI-compatible API format, making it straightforward to add new providers.

!!! note "Zero cost"
    All LLM providers used by Polybot are free. Groq and Cerebras offer free API tiers; Ollama runs locally on CPU. No GPU is required.

### Ensemble aggregation

Each model returns a probability estimate. The strategy computes:

- **Weighted median**: `weights = [0.5, 0.3, 0.2]` (configurable)
- **Confidence**: based on inter-model agreement
- **Disagreement**: standard deviation of estimates

```rust
pub struct EnsembleResult {
    pub probabilities: HashMap<String, f64>,  // per-model estimates
    pub weighted_median: f64,                 // aggregated probability
    pub confidence: f64,                      // agreement-based confidence
    pub disagreement: f64,                    // inter-model disagreement
}
```

High disagreement reduces position sizing; the MetaController further adjusts allocation based on trailing AI arb performance.

## Configuration

```toml
[strategies.ai_arb]
enabled = false                              # Disabled by default
min_edge_pct = 15.0                          # Minimum divergence to trade
groq_model = "llama-3.3-70b-versatile"       # Groq model
ollama_model = "mistral"                     # Ollama model
ensemble_weights = [0.5, 0.3, 0.2]           # Provider weights
exclude_categories = ["Crypto"]              # Never trade crypto
prefer_fee_free = true                       # Prefer fee-free markets
```

| Parameter | Paper | Production | Description |
|-----------|-------|------------|-------------|
| `min_edge_pct` | 10.0 | 20.0 | Minimum edge (production is more conservative) |
| `enabled` | true | true | Enabled in both environments |

## Why exclude crypto?

Crypto epoch markets resolve based on price data -- whether BTC is above or below a threshold at a specific time. LLMs have no edge in predicting short-term crypto price movements because:

- They do not have access to real-time order flow
- Price movements are driven by market microstructure, not reasoning
- The Binance delta (used by late window) is a much better predictor

The AI arb strategy works best on markets that require **reasoning about real-world events**: politics, economics, pop culture, sports outcomes, and biotech approvals.

## Ideal market types

The strategy performs best on:

- **Politics**: elections, legislation, policy decisions
- **Economics**: GDP targets, inflation thresholds, employment numbers
- **Pop culture**: awards, entertainment outcomes
- **Biotech**: FDA approval decisions (PDUFA dates)

These markets depend on domain knowledge and probabilistic reasoning, which is where LLMs can provide an edge over market consensus.

## VPN interaction

Groq's API blocks VPN IP addresses, which creates a conflict for UK-based users who need a VPN for Polymarket. The ensemble handles this gracefully:

1. Try Groq (fastest, most capable model)
2. If Groq fails (VPN block), fall back to Ollama (local, no network needed)
3. If Cerebras key is set, include it as a third opinion

See [VPN Setup](../getting-started/vpn-setup.md) for split-routing configuration.

## Signal generation

```mermaid
graph TB
    MKT["Market Question"] --> G["Groq<br/>p = 0.65"]
    MKT --> O["Ollama<br/>p = 0.70"]
    MKT --> C["Cerebras<br/>p = 0.62"]
    G --> AGG["Weighted Median<br/>p = 0.66"]
    O --> AGG
    C --> AGG
    AGG --> CMP{"Market price<br/>= 0.45?"}
    CMP -->|"Edge = 21%<br/>> 15% threshold"| BUY["BUY YES"]
    CMP -->|"Edge < threshold"| SKIP["No trade"]
```

When the ensemble estimates a probability of 0.66 but the market price is 0.45, the edge is 21% -- above the 15% threshold. The strategy emits a buy signal for YES tokens.

## Limitations

- **Latency**: LLM inference takes 1-5 seconds per query; this strategy is not suitable for high-frequency trading
- **Model hallucination**: LLMs can produce confidently wrong estimates; the ensemble and minimum edge threshold mitigate this
- **Stale knowledge**: model training data has a cutoff date; very recent events may not be captured
- **Rate limits**: Groq's free tier has rate limits that cap the number of markets analyzed per minute
