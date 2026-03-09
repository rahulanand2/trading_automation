/**
 * Coinbase AgentKit MCP Server (Path A — On-Chain)
 *
 * Exposes on-chain wallet actions to Claude Code via the Model Context Protocol.
 * Tools: get_wallet_balance, swap_tokens, get_token_price, transfer_tokens, get_transaction_history
 *
 * Spend limit: $500 per transaction (override with LARGE_TRANSACTION_CONFIRMED=true)
 * All tool invocations are logged with timestamp.
 */

import { Server } from '@modelcontextprotocol/sdk/server/index.js';
import { StdioServerTransport } from '@modelcontextprotocol/sdk/server/stdio.js';
import {
  CallToolRequestSchema,
  ListToolsRequestSchema,
} from '@modelcontextprotocol/sdk/types.js';

import {
  getWalletBalance,
  swapTokens,
  getTokenPrice,
  transferTokens,
  getTransactionHistory,
} from './onchain_actions.js';

// ── AgentKit initialisation ───────────────────────────────────────────────────
async function initAgentKit() {
  const cdpKeyName = process.env.CDP_API_KEY_NAME;
  const cdpPrivateKey = process.env.CDP_API_KEY_PRIVATE_KEY;

  if (!cdpKeyName || !cdpPrivateKey) {
    console.error('CDP_API_KEY_NAME and CDP_API_KEY_PRIVATE_KEY must be set');
    process.exit(1);
  }

  try {
    const { AgentKit } = await import('@coinbase/agentkit');
    const agentkit = await AgentKit.from({
      cdpApiKeyName: cdpKeyName,
      cdpApiKeyPrivateKey: cdpPrivateKey,
      networkId: process.env.NETWORK_ID || 'base-mainnet',
    });
    return agentkit;
  } catch (err) {
    console.error('Failed to initialise AgentKit:', err.message);
    // Return null — server still starts but tool calls will fail gracefully
    return null;
  }
}

// ── Logging ───────────────────────────────────────────────────────────────────
function logToolCall(toolName, args, result) {
  const entry = {
    timestamp: new Date().toISOString(),
    tool: toolName,
    args_summary: JSON.stringify(args).slice(0, 200),
    success: result?.success ?? true,
  };
  console.error(JSON.stringify(entry)); // stderr keeps stdout clean for MCP
}

// ── MCP Server setup ──────────────────────────────────────────────────────────
const server = new Server(
  { name: 'coinbase-agentkit', version: '1.0.0' },
  { capabilities: { tools: {} } }
);

const TOOLS = [
  {
    name: 'get_wallet_balance',
    description: 'Get all token balances in the Coinbase CDP wallet on Base/Ethereum network',
    inputSchema: {
      type: 'object',
      properties: {},
      required: [],
    },
  },
  {
    name: 'swap_tokens',
    description:
      'Execute a token swap on Base network via AgentKit. Requires ask permission. Max $500 per swap unless LARGE_TRANSACTION_CONFIRMED=true.',
    inputSchema: {
      type: 'object',
      properties: {
        from_token: { type: 'string', description: 'Token to sell (e.g. ETH, USDC)' },
        to_token: { type: 'string', description: 'Token to buy (e.g. USDC, ETH)' },
        amount: { type: 'number', description: 'Amount of from_token to swap' },
        estimated_value_usd: { type: 'number', description: 'Estimated USD value of transaction' },
      },
      required: ['from_token', 'to_token', 'amount', 'estimated_value_usd'],
    },
  },
  {
    name: 'get_token_price',
    description: 'Get current token price in USD from Pyth oracle (real-time, high accuracy)',
    inputSchema: {
      type: 'object',
      properties: {
        symbol: { type: 'string', description: 'Token symbol (BTC, ETH, SOL)' },
      },
      required: ['symbol'],
    },
  },
  {
    name: 'transfer_tokens',
    description:
      'Transfer tokens to another wallet address. Requires ask permission. Max $500 unless LARGE_TRANSACTION_CONFIRMED=true.',
    inputSchema: {
      type: 'object',
      properties: {
        to_address: { type: 'string', description: 'Recipient wallet address' },
        token_symbol: { type: 'string', description: 'Token to transfer' },
        amount: { type: 'number', description: 'Amount to transfer' },
        estimated_value_usd: { type: 'number', description: 'Estimated USD value' },
      },
      required: ['to_address', 'token_symbol', 'amount', 'estimated_value_usd'],
    },
  },
  {
    name: 'get_transaction_history',
    description: 'Get recent on-chain transaction history for the CDP wallet',
    inputSchema: {
      type: 'object',
      properties: {
        limit: { type: 'number', description: 'Number of transactions to return (default 10)' },
      },
      required: [],
    },
  },
];

server.setRequestHandler(ListToolsRequestSchema, async () => ({ tools: TOOLS }));

server.setRequestHandler(CallToolRequestSchema, async (request) => {
  const { name, arguments: args } = request.params;
  let result;

  try {
    switch (name) {
      case 'get_wallet_balance':
        result = await getWalletBalance(agentkit);
        break;
      case 'swap_tokens':
        result = await swapTokens(
          agentkit,
          args.from_token,
          args.to_token,
          args.amount,
          args.estimated_value_usd
        );
        break;
      case 'get_token_price':
        result = await getTokenPrice(args.symbol);
        break;
      case 'transfer_tokens':
        result = await transferTokens(
          agentkit,
          args.to_address,
          args.token_symbol,
          args.amount,
          args.estimated_value_usd
        );
        break;
      case 'get_transaction_history':
        result = await getTransactionHistory(agentkit, args.limit || 10);
        break;
      default:
        result = { success: false, error: `Unknown tool: ${name}` };
    }
  } catch (err) {
    result = { success: false, error: err.message };
  }

  logToolCall(name, args, result);

  return {
    content: [
      {
        type: 'text',
        text: JSON.stringify(result, null, 2),
      },
    ],
    isError: !result?.success,
  };
});

// ── Start server ──────────────────────────────────────────────────────────────
let agentkit = null;

async function main() {
  agentkit = await initAgentKit();
  const transport = new StdioServerTransport();
  await server.connect(transport);
  console.error('Coinbase AgentKit MCP server running on stdio');
}

main().catch((err) => {
  console.error('MCP server fatal error:', err);
  process.exit(1);
});
