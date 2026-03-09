#!/bin/bash
# Installs AgentKit dependencies and registers the MCP server with Claude Code.
# Run once from the project root after filling in your CDP keys in .env.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  Coinbase AgentKit MCP Setup"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# Load .env
if [ -f "$PROJECT_ROOT/.env" ]; then
  echo "Loading .env..."
  set -o allexport
  source "$PROJECT_ROOT/.env"
  set +o allexport
else
  echo "⚠️  No .env file found. Copy .env.example to .env and fill in your keys."
  exit 1
fi

# Validate required keys
if [ -z "$CDP_API_KEY_NAME" ] || [ -z "$CDP_API_KEY_PRIVATE_KEY" ]; then
  echo "❌ CDP_API_KEY_NAME and CDP_API_KEY_PRIVATE_KEY must be set in .env"
  exit 1
fi

# Install Node.js dependencies
echo ""
echo "Installing AgentKit npm dependencies..."
cd "$PROJECT_ROOT/agentkit"
npm install
cd "$PROJECT_ROOT"
echo "✅ Dependencies installed."

# Register MCP server with Claude Code
echo ""
echo "Registering MCP server with Claude Code..."
claude mcp add coinbase-agentkit \
  -e CDP_API_KEY_NAME="$CDP_API_KEY_NAME" \
  -e CDP_API_KEY_PRIVATE_KEY="$CDP_API_KEY_PRIVATE_KEY" \
  -e LARGE_TRANSACTION_CONFIRMED="$LARGE_TRANSACTION_CONFIRMED" \
  -- node "$PROJECT_ROOT/agentkit/mcp_server.js"

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  ✅ AgentKit MCP registered successfully!"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "  Restart Claude Code to activate the MCP server."
echo ""
echo "  Then try:"
echo "    'What is my wallet balance on Base network?'"
echo "    'Get the current price of BTC'"
echo "    'Show my last 5 on-chain transactions'"
echo ""
