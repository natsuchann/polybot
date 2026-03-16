//! EIP-712 typed data signing for Polymarket CTF Exchange orders.
//!
//! Implements the signing logic required by the Polymarket CLOB to verify
//! orders on-chain. The EIP-712 domain and struct encoding match the
//! [`CTFExchange`](https://github.com/Polymarket/ctf-exchange) contract
//! deployed on Polygon.

use alloy::primitives::{Address, Signature, U256};
use alloy::signers::local::PrivateKeySigner;
use alloy::signers::{Signer, SignerSync};
use alloy::sol;
use alloy::sol_types::{Eip712Domain, eip712_domain};
use anyhow::{Context, Result};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Polygon chain ID.
const POLYGON_CHAIN_ID: u64 = 137;

/// Polymarket CTF Exchange contract address on Polygon mainnet.
/// This is the Neg Risk CTF Exchange. For standard markets, the address is
/// 0xC5d563A36AE78145C45a50134d48A1215220f80a. The CLOB API routes to the
/// correct exchange based on market type.
/// Verify at: https://polygonscan.com/address/0x4bFb41d5B3570DeFd03C39a9A4D8dE6Bd8B8982E
const CTF_EXCHANGE_ADDRESS: Address =
    alloy::primitives::address!("4bFb41d5B3570DeFd03C39a9A4D8dE6Bd8B8982E");

// ---------------------------------------------------------------------------
// Solidity type definitions via alloy `sol!` macro
// ---------------------------------------------------------------------------

sol! {
    /// Matches the Order struct used by the CTF Exchange Hashing mixin.
    ///
    /// ORDER_TYPEHASH = keccak256(
    ///   "Order(uint256 salt,address maker,address signer,address taker,"
    ///   "uint256 tokenId,uint256 makerAmount,uint256 takerAmount,"
    ///   "uint256 expiration,uint256 nonce,uint256 feeRateBps,"
    ///   "uint8 side,uint8 signatureType)"
    /// )
    #[derive(Debug, PartialEq, Eq)]
    struct Order {
        uint256 salt;
        address maker;
        address signer;
        address taker;
        uint256 tokenId;
        uint256 makerAmount;
        uint256 takerAmount;
        uint256 expiration;
        uint256 nonce;
        uint256 feeRateBps;
        uint8   side;
        uint8   signatureType;
    }
}

// ---------------------------------------------------------------------------
// Public enums
// ---------------------------------------------------------------------------

/// Side of the order matching the on-chain `Side` enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum OrderSide {
    Buy = 0,
    Sell = 1,
}

/// Signature type matching the on-chain `SignatureType` enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum SignatureType {
    Eoa = 0,
    PolyProxy = 1,
    PolyGnosisSafe = 2,
}

// ---------------------------------------------------------------------------
// SignableOrder — high-level builder for the EIP-712 struct
// ---------------------------------------------------------------------------

/// A Polymarket CLOB order ready for EIP-712 signing.
///
/// All amounts are denominated in the smallest unit (e.g. USDC has 6
/// decimals, so 1 USDC = 1_000_000). `salt` provides randomness for
/// replay protection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SignableOrder {
    /// Random value for replay protection.
    pub salt: U256,
    /// Address that funds the order.
    pub maker: Address,
    /// Address that signs the order (often same as maker for EOA).
    pub signer: Address,
    /// Counter-party address; `Address::ZERO` for open orders.
    pub taker: Address,
    /// ERC-1155 Conditional Token ID.
    pub token_id: U256,
    /// Maximum amount the maker is willing to sell.
    pub maker_amount: U256,
    /// Minimum amount the maker wants to receive.
    pub taker_amount: U256,
    /// Unix timestamp after which the order expires (0 = never).
    pub expiration: U256,
    /// Nonce for cancellation tracking.
    pub nonce: U256,
    /// Fee rate in basis points charged to the maker.
    pub fee_rate_bps: U256,
    /// Buy or Sell.
    pub side: OrderSide,
    /// Signature verification scheme (EOA, Proxy, Gnosis Safe).
    pub signature_type: SignatureType,
}

impl SignableOrder {
    /// Convert to the `sol!`-generated `Order` struct for EIP-712 encoding.
    fn to_sol_order(&self) -> Order {
        Order {
            salt: self.salt,
            maker: self.maker,
            signer: self.signer,
            taker: self.taker,
            tokenId: self.token_id,
            makerAmount: self.maker_amount,
            takerAmount: self.taker_amount,
            expiration: self.expiration,
            nonce: self.nonce,
            feeRateBps: self.fee_rate_bps,
            side: self.side as u8,
            signatureType: self.signature_type as u8,
        }
    }
}

// ---------------------------------------------------------------------------
// EIP-712 domain
// ---------------------------------------------------------------------------

/// Build the EIP-712 domain separator for the Polymarket CTF Exchange.
///
/// Matches the Solidity constructor:
/// ```solidity
/// Hashing("Polymarket CTF Exchange", "1")
/// ```
pub fn ctf_exchange_domain() -> Eip712Domain {
    eip712_domain! {
        name: "Polymarket CTF Exchange",
        version: "1",
        chain_id: POLYGON_CHAIN_ID,
        verifying_contract: CTF_EXCHANGE_ADDRESS,
    }
}

// ---------------------------------------------------------------------------
// Signing functions
// ---------------------------------------------------------------------------

/// Parse a hex-encoded private key (with or without `0x` prefix) into a
/// `PrivateKeySigner` configured for the Polygon chain.
fn parse_signer(private_key: &str) -> Result<PrivateKeySigner> {
    let signer: PrivateKeySigner = private_key.parse().context("failed to parse private key")?;
    Ok(signer.with_chain_id(Some(POLYGON_CHAIN_ID)))
}

/// Sign a Polymarket CLOB order using EIP-712 typed structured data.
///
/// Returns the 65-byte signature (r ‖ s ‖ v) as a `Signature`.
///
/// # Errors
///
/// Returns an error if the private key is invalid or signing fails.
pub fn sign_order(order: &SignableOrder, private_key: &str) -> Result<Signature> {
    let signer = parse_signer(private_key)?;
    let domain = ctf_exchange_domain();
    let sol_order = order.to_sol_order();

    let signature = signer
        .sign_typed_data_sync(&sol_order, &domain)
        .context("EIP-712 signing failed")?;

    Ok(signature)
}

/// Convenience wrapper that returns the signature as a `0x`-prefixed hex
/// string (130 hex chars for 65 bytes).
pub fn sign_order_hex(order: &SignableOrder, private_key: &str) -> Result<String> {
    let sig = sign_order(order, private_key)?;
    Ok(format!("{sig}"))
}

/// Sign an API-key creation request for Polymarket L2 authentication.
///
/// The CLOB API requires signing a timestamp-based message with EIP-191
/// personal-sign to create or derive an API key.
///
/// # Arguments
///
/// * `private_key` — hex-encoded Ethereum private key.
/// * `timestamp` — Unix epoch seconds as a string.
/// * `nonce` — Random nonce provided by the CLOB API.
///
/// # Returns
///
/// The signature as a `0x`-prefixed hex string.
pub fn create_api_key_signature(private_key: &str, timestamp: &str, nonce: &str) -> Result<String> {
    let signer = parse_signer(private_key)?;

    // Polymarket CLOB expects: sign(keccak256("timestamp:nonce"))
    let message = format!("{timestamp}:{nonce}");
    let signature = signer
        .sign_message_sync(message.as_bytes())
        .context("API key signing failed")?;

    Ok(format!("{signature}"))
}

/// Derive the Ethereum address from a hex-encoded private key.
pub fn address_from_key(private_key: &str) -> Result<Address> {
    let signer = parse_signer(private_key)?;
    Ok(signer.address())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use alloy::primitives::address;
    use alloy::sol_types::SolStruct;

    /// Fixed test private key — NEVER use in production.
    const TEST_KEY: &str = "ac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80";

    /// The well-known address for the Hardhat/Anvil account #0 key above.
    const TEST_ADDRESS: Address = address!("f39Fd6e51aad88F6F4ce6aB8827279cffFb92266");

    fn test_order() -> SignableOrder {
        SignableOrder {
            salt: U256::from(123_u64),
            maker: TEST_ADDRESS,
            signer: TEST_ADDRESS,
            taker: Address::ZERO,
            token_id: U256::from(1234_u64),
            maker_amount: U256::from(50_000_000_u64), // 50 USDC (6 decimals)
            taker_amount: U256::from(100_u64),
            expiration: U256::from(1_700_000_000_u64),
            nonce: U256::from(0_u64),
            fee_rate_bps: U256::from(100_u64),
            side: OrderSide::Buy,
            signature_type: SignatureType::Eoa,
        }
    }

    #[test]
    fn address_derivation() {
        let addr = address_from_key(TEST_KEY).unwrap();
        assert_eq!(addr, TEST_ADDRESS);
    }

    #[test]
    fn address_derivation_with_0x_prefix() {
        let addr = address_from_key(&format!("0x{TEST_KEY}")).unwrap();
        assert_eq!(addr, TEST_ADDRESS);
    }

    #[test]
    fn sign_order_deterministic() {
        let sig1 = sign_order(&test_order(), TEST_KEY).unwrap();
        let sig2 = sign_order(&test_order(), TEST_KEY).unwrap();
        assert_eq!(sig1, sig2, "signing the same payload must be deterministic");
    }

    #[test]
    fn sign_order_produces_65_bytes() {
        let sig = sign_order(&test_order(), TEST_KEY).unwrap();
        let bytes: [u8; 65] = sig.into();
        assert_eq!(bytes.len(), 65);
    }

    #[test]
    fn sign_order_hex_format() {
        let hex_sig = sign_order_hex(&test_order(), TEST_KEY).unwrap();
        // 0x prefix + 130 hex chars = 132 total
        assert!(
            hex_sig.starts_with("0x"),
            "signature should be 0x-prefixed, got: {}",
            &hex_sig[..6.min(hex_sig.len())]
        );
        assert_eq!(
            hex_sig.len(),
            132,
            "expected 132 chars (0x + 130 hex), got {}",
            hex_sig.len()
        );
    }

    #[test]
    fn sign_order_recoverable() {
        let order = test_order();
        let sig = sign_order(&order, TEST_KEY).unwrap();
        let domain = ctf_exchange_domain();
        let sol_order = order.to_sol_order();
        let hash = sol_order.eip712_signing_hash(&domain);

        let recovered = sig
            .recover_address_from_prehash(&hash)
            .expect("recovery must succeed");
        assert_eq!(recovered, TEST_ADDRESS);
    }

    #[test]
    fn different_orders_produce_different_signatures() {
        let order1 = test_order();
        let mut order2 = test_order();
        order2.salt = U256::from(999_u64);

        let sig1 = sign_order(&order1, TEST_KEY).unwrap();
        let sig2 = sign_order(&order2, TEST_KEY).unwrap();
        assert_ne!(sig1, sig2);
    }

    #[test]
    fn different_keys_produce_different_signatures() {
        let key2 = "59c6995e998f97a5a0044966f0945389dc9e86dae88c7a8412f4603b6b78690d";
        let order = test_order();

        let sig1 = sign_order(&order, TEST_KEY).unwrap();
        let sig2 = sign_order(&order, key2).unwrap();
        assert_ne!(sig1, sig2);
    }

    #[test]
    fn sell_side_encodes_differently() {
        let mut order = test_order();
        let sig_buy = sign_order(&order, TEST_KEY).unwrap();

        order.side = OrderSide::Sell;
        let sig_sell = sign_order(&order, TEST_KEY).unwrap();

        assert_ne!(sig_buy, sig_sell);
    }

    #[test]
    fn invalid_key_returns_error() {
        let order = test_order();
        let result = sign_order(&order, "not-a-valid-hex-key");
        assert!(result.is_err());
    }

    #[test]
    fn api_key_signature_deterministic() {
        let sig1 = create_api_key_signature(TEST_KEY, "1700000000", "abc123").unwrap();
        let sig2 = create_api_key_signature(TEST_KEY, "1700000000", "abc123").unwrap();
        assert_eq!(sig1, sig2);
    }

    #[test]
    fn api_key_signature_format() {
        let sig = create_api_key_signature(TEST_KEY, "1700000000", "abc123").unwrap();
        assert!(sig.starts_with("0x"));
        assert_eq!(sig.len(), 132);
    }

    #[test]
    fn api_key_signature_recoverable() {
        let sig_hex = create_api_key_signature(TEST_KEY, "1700000000", "abc123").unwrap();
        let sig: Signature = sig_hex.parse().expect("must parse back");

        let message = "1700000000:abc123";
        let recovered = sig
            .recover_address_from_msg(message.as_bytes())
            .expect("recovery must succeed");
        assert_eq!(recovered, TEST_ADDRESS);
    }

    #[test]
    fn different_timestamps_produce_different_api_key_sigs() {
        let sig1 = create_api_key_signature(TEST_KEY, "1700000000", "abc").unwrap();
        let sig2 = create_api_key_signature(TEST_KEY, "1700000001", "abc").unwrap();
        assert_ne!(sig1, sig2);
    }

    #[test]
    fn domain_separator_fields() {
        let domain = ctf_exchange_domain();
        assert_eq!(domain.name.as_deref(), Some("Polymarket CTF Exchange"));
        assert_eq!(domain.version.as_deref(), Some("1"));
        assert_eq!(domain.chain_id, Some(U256::from(POLYGON_CHAIN_ID)));
        assert_eq!(domain.verifying_contract, Some(CTF_EXCHANGE_ADDRESS));
        assert!(domain.salt.is_none());
    }

    #[test]
    fn sol_order_type_hash_matches_contract() {
        // The type string that the contract hashes to produce ORDER_TYPEHASH.
        let expected_type_str = "Order(uint256 salt,address maker,address signer,\
            address taker,uint256 tokenId,uint256 makerAmount,uint256 takerAmount,\
            uint256 expiration,uint256 nonce,uint256 feeRateBps,uint8 side,\
            uint8 signatureType)";
        let expected_hash = alloy::primitives::keccak256(expected_type_str.as_bytes());

        let sol_order = test_order().to_sol_order();
        let actual_hash = sol_order.eip712_type_hash();

        assert_eq!(
            actual_hash, expected_hash,
            "type hash from sol! macro must match the contract's ORDER_TYPEHASH"
        );
    }
}
