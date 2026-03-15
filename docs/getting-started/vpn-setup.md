# VPN Setup

Polymarket is geoblocked in the United Kingdom and several other jurisdictions. If you are in a restricted region, you need a VPN to access Polymarket APIs and the trading interface.

## The problem

Polymarket blocks access from UK IP addresses. However, some API services that Polybot depends on (notably Groq) also block VPN IP addresses. This creates a conflict: you need a VPN for Polymarket but cannot use one for Groq.

The solution is **split routing** -- route Polymarket traffic through the VPN while keeping other traffic on your normal connection.

## NordVPN split-tunnel setup

NordVPN supports split tunneling, which allows you to choose which applications or domains use the VPN connection.

### Windows

1. Open NordVPN settings
2. Navigate to **Split tunneling**
3. Enable split tunneling
4. Select **Only enable VPN for selected apps**
5. Add your terminal to the VPN list
6. Connect to a US server

### Linux

```bash
# Install NordVPN CLI
sh <(curl -sSf https://downloads.nordcdn.com/apps/linux/install.sh)

# Login
nordvpn login

# Enable split tunneling by whitelisting Groq domains
nordvpn whitelist add port 443
nordvpn set technology nordlynx

# Connect to a US server
nordvpn connect United_States
```

!!! tip "Server selection"
    Choose a US server for the best latency to Polymarket's infrastructure. West coast servers (Los Angeles, San Francisco) tend to have the lowest latency.

## Groq API and VPN conflicts

Groq's API blocks requests from known VPN IP ranges. When Polybot detects that Groq is unreachable, the LLM ensemble automatically falls back to Ollama (local inference).

You have three options:

### Option 1: Split routing (recommended)

Route only Polymarket traffic through the VPN. Groq API calls go through your normal ISP connection.

### Option 2: Ollama-only mode

Run all LLM inference locally with Ollama. No Groq API key needed.

```bash
# Install Ollama
curl -fsSL https://ollama.com/install.sh | sh

# Pull the model
ollama pull mistral

# Polybot will automatically use Ollama when Groq is unavailable
```

In `config/base.toml`, you can set the AI arb strategy to prefer Ollama:

```toml
[strategies.ai_arb]
enabled = true
ollama_model = "mistral"
# Groq will be tried first, falls back to Ollama automatically
```

### Option 3: Cerebras as alternative

Cerebras provides a free API that may work from some VPN IPs. Set `CEREBRAS_API_KEY` in your `.env` to use it as an additional ensemble member.

## Environment configuration

Set these variables in your `.env` file:

```bash
# Enable VPN mode
VPN_ENABLED=true

# Optional: SOCKS5 proxy for Polymarket-specific traffic
POLYMARKET_PROXY=socks5://127.0.0.1:1080
```

The `POLYMARKET_PROXY` variable, if set, routes all Polymarket API calls through the specified proxy. This is useful if you use a proxy server instead of a system-wide VPN.

## Verifying connectivity

After configuring your VPN/proxy, verify that both Polymarket and Groq are accessible:

```bash
# Test Polymarket API access
curl -s https://clob.polymarket.com/markets | head -c 200

# Test Groq API access (requires API key)
curl -s https://api.groq.com/openai/v1/models \
  -H "Authorization: Bearer $GROQ_API_KEY" | head -c 200
```

Both commands should return JSON responses. If Polymarket returns an error about geographic restrictions, your VPN is not routing correctly. If Groq returns a connection error, your split routing may not be configured properly.

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Polymarket returns 403 | VPN is not active or connected to a restricted server |
| Groq returns connection timeout | VPN is routing Groq traffic -- configure split routing |
| Ollama not responding | Ensure Ollama is running: `ollama serve` |
| Intermittent Polymarket disconnects | Try a different VPN server; some get blocked over time |
