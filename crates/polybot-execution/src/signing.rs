use anyhow::Result;
use polybot_core::types::Order;

/// Sign an order using EIP-712 typed structured data.
///
/// This produces a signature that the Polymarket CLOB can verify
/// on-chain via the CTF Exchange contract.
pub async fn sign_order(_order: &Order, _private_key: &str) -> Result<Vec<u8>> {
    todo!("implement EIP-712 signing using alloy signers")
}
