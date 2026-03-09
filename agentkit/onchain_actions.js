/**
 * onchain_actions.js — AgentKit action implementations.
 * Called by mcp_server.js tool handlers.
 *
 * Spend limit: any single transaction > $500 requires LARGE_TRANSACTION_CONFIRMED=true
 */

const SPEND_LIMIT_USD = 500;

/**
 * Check if a transaction value exceeds the spend limit.
 * @param {number} valueUsd
 * @returns {boolean}
 */
export function isWithinSpendLimit(valueUsd) {
  const override = process.env.LARGE_TRANSACTION_CONFIRMED === 'true';
  if (valueUsd > SPEND_LIMIT_USD && !override) {
    return false;
  }
  return true;
}

/**
 * Format spend limit error message.
 */
export function spendLimitError(valueUsd) {
  return (
    `Transaction value $${valueUsd.toFixed(2)} exceeds single-transaction limit of $${SPEND_LIMIT_USD}. ` +
    `Set LARGE_TRANSACTION_CONFIRMED=true in environment to override.`
  );
}

/**
 * Get all token balances for the AgentKit wallet.
 */
export async function getWalletBalance(agentkit) {
  try {
    const walletDetails = await agentkit.getWalletDetails();
    return {
      success: true,
      address: walletDetails.address,
      network: walletDetails.network || 'base-mainnet',
      balances: walletDetails.balances || [],
    };
  } catch (err) {
    return { success: false, error: err.message };
  }
}

/**
 * Execute a token swap on Base network.
 * @param {object} agentkit
 * @param {string} fromToken - Token to sell (e.g. "ETH")
 * @param {string} toToken - Token to buy (e.g. "USDC")
 * @param {number} amount - Amount of fromToken to swap
 * @param {number} estimatedValueUsd - Estimated USD value for spend limit check
 */
export async function swapTokens(agentkit, fromToken, toToken, amount, estimatedValueUsd) {
  if (!isWithinSpendLimit(estimatedValueUsd)) {
    return { success: false, error: spendLimitError(estimatedValueUsd) };
  }
  try {
    // AgentKit swap action
    const result = await agentkit.run({
      action: 'swap',
      fromAssetId: fromToken.toLowerCase(),
      toAssetId: toToken.toLowerCase(),
      amount: amount.toString(),
    });
    return { success: true, txHash: result.transactionHash, result };
  } catch (err) {
    return { success: false, error: err.message };
  }
}

/**
 * Get token price from Pyth oracle.
 * @param {string} symbol - e.g. "BTC", "ETH"
 */
export async function getTokenPrice(symbol) {
  // Pyth price feed IDs for common tokens
  const PYTH_IDS = {
    BTC: '0xe62df6c8b4a85fe1a67db44dc12de5db330f7ac66b72dc658afedf0f4a415b43',
    ETH: '0xff61491a931112ddf1bd8147cd1b641375f79f5825126d665480874634fd0ace',
    SOL: '0xef0d8b6fda2ceba41da15d4095d1da392a0d2f8ed0c6c7bc0f4cfac8c280b56d',
  };
  const priceId = PYTH_IDS[symbol.toUpperCase()];
  if (!priceId) {
    return { success: false, error: `No Pyth price feed for ${symbol}` };
  }
  try {
    const res = await fetch(
      `https://hermes.pyth.network/v2/updates/price/latest?ids[]=${priceId}`
    );
    const data = await res.json();
    const parsed = data.parsed?.[0];
    if (!parsed) return { success: false, error: 'No price data returned' };
    const price = parsed.price.price * Math.pow(10, parsed.price.expo);
    return {
      success: true,
      symbol: symbol.toUpperCase(),
      price_usd: price,
      confidence: parsed.price.conf * Math.pow(10, parsed.price.expo),
      publish_time: new Date(parsed.price.publish_time * 1000).toISOString(),
    };
  } catch (err) {
    return { success: false, error: err.message };
  }
}

/**
 * Transfer tokens to another address.
 * @param {object} agentkit
 * @param {string} toAddress - Recipient address
 * @param {string} tokenSymbol - Token to transfer
 * @param {number} amount - Amount to transfer
 * @param {number} estimatedValueUsd - For spend limit check
 */
export async function transferTokens(agentkit, toAddress, tokenSymbol, amount, estimatedValueUsd) {
  if (!isWithinSpendLimit(estimatedValueUsd)) {
    return { success: false, error: spendLimitError(estimatedValueUsd) };
  }
  try {
    const result = await agentkit.run({
      action: 'transfer',
      assetId: tokenSymbol.toLowerCase(),
      amount: amount.toString(),
      destination: toAddress,
    });
    return { success: true, txHash: result.transactionHash, result };
  } catch (err) {
    return { success: false, error: err.message };
  }
}

/**
 * Get recent on-chain transaction history.
 * @param {object} agentkit
 * @param {number} limit - Number of transactions to return
 */
export async function getTransactionHistory(agentkit, limit = 10) {
  try {
    const walletDetails = await agentkit.getWalletDetails();
    const address = walletDetails.address;
    // Query Base network via public RPC
    const res = await fetch(
      `https://api.basescan.org/api?module=account&action=txlist&address=${address}&sort=desc&limit=${limit}`
    );
    const data = await res.json();
    const txs = (data.result || []).slice(0, limit).map(tx => ({
      hash: tx.hash,
      from: tx.from,
      to: tx.to,
      value_eth: parseInt(tx.value) / 1e18,
      timestamp: new Date(parseInt(tx.timeStamp) * 1000).toISOString(),
      status: tx.isError === '0' ? 'success' : 'failed',
    }));
    return { success: true, address, transactions: txs };
  } catch (err) {
    return { success: false, error: err.message };
  }
}
