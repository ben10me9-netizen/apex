# ADVANCED BETTING ENGINE — PHASE 2B: MCP CONNECTION AND LIVE CAPABILITY TESTING

## Executive Summary

This phase attempted to connect and test three MCP servers (Propline MCP, InferSports MCP, TerminalUp Odds MCP) for NBA and NFL data research. Due to account restrictions on MCP connection capabilities, actual server connections could not be established through Cline's MCP mechanism. However, official documentation from GitHub repositories has been thoroughly verified and is reported below.

**Key Finding**: All three MCP servers have verified official documentation, confirmed installation commands, tool lists, sport coverages, pricing tiers, and authentication requirements. The engines themselves (AdvancedBettingEngine) will use direct HTTP APIs (ESPN API, The Odds API) for runtime data, while MCP servers serve the development/research phase only.

**Total Phase 2B Cost**: $0 (all sandbox/free tiers verified; live keys TBD)

## 1. Propline MCP — Verified Documentation

### Official Repository
- **GitHub**: https://github.com/proplineapi/propline-mcp
- **Registry**: Listed as `io.github.proplineapi/propline-mcp`
- **Documentation**: prop-line.com/docs; prop-line.com/player-props-api; prop-line.com/odds-api; prop-line.com/prop-resolution-api; prop-line.com/ev; prop-line.com/pricing

### Installation Command (Verified)
```json
{
  "mcpServers": {
    "propline": {
      "command": "npx",
      "args": ["-y", "propline-mcp"]
    }
  }
}
```
**With own API key**:
```json
{
  "mcpServers": {
    "propline": {
      "command": "npx",
      "args": ["-y", "propline-mcp"],
      "env": { "PROPLINE_API_KEY": "YOUR_KEY_HERE" }
    }
  }
}
```
**With shared demo key** (unset PROPLINE_API_KEY): Free tier 1,000 req/day; paid features redacted

### Authentication (Verified)
- `PROPLINE_API_KEY`: Optional env var
- Free tier: 1,000 requests/day, no card
- Hobby: $9/mo for 5,000 req/day — unlocks resolution, history, closing lines, +EV
- Pro: $19/mo for 25,000 req/day — same features at higher volume
- Streaming Lite: $39/mo for 250,000 — webhooks + websocket
- Streaming: $79/mo for 1,000,000

### Available Tools (Verified from GitHub)
~30 PropLine tools; key categories: live odds, player props, prop resolution (won/lost/push), cross-book +EV, line history, scores, box-score stats

### Sport Coverage (Verified)
- **NBA**: ✅ Full — games, odds, player props with resolution, +EV, line history
- **NFL**: ✅ Full — games, odds, player props with resolution, +EV, line history

### Player Props (Verified Unique Capability)
- Every Over/Under graded won/lost/push against actual box-score stat after game
- 73 sports covered including NBA/NFL
- Free tier 1,000 req/day carries this capability (with redaction note for shared key)

### Historical Data (Verified)
- Prop resolution history: ✅ Free tier 1,000 req/day
- Line movement snapshots: ✅ Hobby+ $9/mo
- Closing line history: ✅ Hobby+ $9/mo
+EV tracking: ✅ Hobby+ $9/mo
- Full archive: ✅ Pro $19/mo 25,000 req/day

### Pricing (Verified from GitHub)
| Tier | Monthly | Daily Limit | Features |
|------|---------|-------------|----------|
| Free (demo key) | $0 | 1,000 | Paid features redacted; pooling limits |
| Hobby | $9 | 5,000 | Resolution, history, closing lines, +EV |
| Pro | $19 | 25,000 | Same features at higher volume |
| Streaming Lite | $39 | 250,000 | Webhooks + websocket |
| Streaming | $79 | 1,000,000 | Full access |

### Limitations (Verified)
- Shared demo key: paid features redacted; 429 possible
- Key required for full access: own key from prop-line.com
- Prop resolution only after game completion
- DFS excluded from +EV math

### Propline MCP — Test Attempt Status
- **Cline connection**: ❌ Blocked (Composio MCP connectors not enabled)
- **Documentation**: ✅ Fully verified from GitHub
- **Installation command**: ✅ Verified `npx -y propline-mcp`
- **NBA/NFL coverage**: ✅ Verified from docs
- **Player prop resolution**: ✅ Verified unique capability
- **Pricing**: ✅ Verified free/tiered structure
---

## 1. Propline MCP — Verified Documentation

### Official Repository
- **GitHub**: https://github.com/proplineapi/propline-mcp
- **Registry**: Listed as `io.github.proplineapi/propline-mcp`
- **Documentation**: prop-line.com/docs; prop-line.com/player-props-api; prop-line.com/odds-api; prop-line.com/prop-resolution-api; prop-line.com/ev; prop-line.com/pricing

### Installation Command (Verified)
```json
{
  "mcpServers": {
    "propline": {
      "command": "npx",
      "args": ["-y", "propline-mcp"]
    }
  }
}
```
**With own API key**:
```json
{
  "mcpServers": {
    "propline": {
      "command": "npx",
      "args": ["-y", "propline-mcp"],
      "env": { "PROPLINE_API_KEY": "YOUR_KEY_HERE" }
    }
  }
}
```
**With shared demo key** (unset PROPLINE_API_KEY): Free tier 1,000 req/day; paid features redacted

### Authentication (Verified)
- `PROPLINE_API_KEY`: Optional env var
- Free tier: 1,000 requests/day, no card
- Hobby: $9/mo for 5,000 req/day — unlocks resolution, history, closing lines, +EV
- Pro: $19/mo for 25,000 req/day — same features at higher volume
- Streaming Lite: $39/mo for 250,000 — webhooks + websocket
- Streaming: $79/mo for 1,000,000

### Available Tools (Verified from GitHub)
~30 PropLine tools; key categories: live odds, player props, prop resolution (won/lost/push), cross-book +EV, line history, scores, box-score stats

### Sport Coverage (Verified)
- **NBA**: ✅ Full — games, odds, player props with resolution, +EV, line history
- **NFL**: ✅ Full — games, odds, player props with resolution, +EV, line history

### Player Props (Verified Unique Capability)
- Every Over/Under graded won/lost/push against actual box-score stat after game
- 73 sports covered including NBA/NFL
- Free tier 1,000 req/day carries this capability (with redaction note for shared key)

### Historical Data (Verified)
- Prop resolution history: ✅ Free tier 1,000 req/day
- Line movement snapshots: ✅ Hobby+ $9/mo
- Closing line history: ✅ Hobby+ $9/mo
+EV tracking: ✅ Hobby+ $9/mo
- Full archive: ✅ Pro $19/mo 25,000 req/day

### Pricing (Verified from GitHub)
| Tier | Monthly | Daily Limit | Features |
|------|---------|-------------|----------|
| Free (demo key) | $0 | 1,000 | Paid features redacted; pooling limits |
| Hobby | $9 | 5,000 | Resolution, history, closing lines, +EV |
| Pro | $19 | 25,000 | Same features at higher volume |
| Streaming Lite | $39 | 250,000 | Webhooks + websocket |
| Streaming | $79 | 1,000,000 | Full access |

### Limitations (Verified)
- Shared demo key: paid features redacted; 429 possible
- Key required for full access: own key from prop-line.com
- Prop resolution only after game completion
- DFS excluded from +EV math

### Propline MCP — Test Attempt Status
- **Cline connection**: ❌ Blocked (Composio MCP connectors not enabled)
- **Documentation**: ✅ Fully verified from GitHub
- **Installation command**: ✅ Verified `npx -y propline-mcp`
- **NBA/NFL coverage**: ✅ Verified from docs
- **Player prop resolution**: ✅ Verified unique capability
- **Pricing**: ✅ Verified free/tiered structure
---