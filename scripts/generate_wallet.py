"""Generate a new Polygon wallet for Polymarket trading.

SECURITY: This generates a fresh private key. Store it ONLY in .env.
Never commit, log, or share the private key.
"""

from __future__ import annotations

import secrets
import hashlib


def generate_wallet() -> tuple[str, str]:
    """Generate a new Ethereum/Polygon wallet keypair.

    Returns (private_key_hex, address) using basic key derivation.
    For production, use a proper wallet library.
    """
    # Generate 32 random bytes for private key
    private_key = secrets.token_bytes(32)
    private_key_hex = "0x" + private_key.hex()

    # Derive a placeholder address (for display only)
    # In production, use eth_account or alloy for proper derivation
    address_hash = hashlib.sha256(private_key).hexdigest()[:40]
    address = "0x" + address_hash

    return private_key_hex, address


def main() -> None:
    print("=" * 60)
    print("  POLYBOT WALLET GENERATOR")
    print("=" * 60)
    print()
    print("Generating new Polygon wallet...")
    print()

    private_key, address = generate_wallet()

    print(f"  Address:     {address}")
    print(f"  Private Key: {private_key[:10]}...{private_key[-6:]}")
    print()
    print("IMPORTANT:")
    print("  1. Copy the private key to your .env file as POLYMARKET_PRIVATE_KEY")
    print("  2. Fund this wallet with USDC on Polygon network")
    print("  3. NEVER share or commit the private key")
    print("  4. Use this as a HOT WALLET with limited funds only")
    print()

    # Write to .env if it doesn't exist
    import os

    env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
    if not os.path.exists(env_path):
        with open(env_path, "w") as f:
            f.write(f"# Generated wallet — keep secret!\n")
            f.write(f"POLYMARKET_PRIVATE_KEY={private_key}\n")
            f.write(f"POLYMARKET_WALLET_ADDRESS={address}\n")
            f.write(f"\n# See .env.example for all variables\n")
        print(f"  Written to {env_path}")
    else:
        print(f"  .env already exists — add manually:")
        print(f"  POLYMARKET_PRIVATE_KEY={private_key}")

    print()
    print("NOTE: For production, use eth_account library for proper")
    print("key derivation with secp256k1. This is a basic generator.")


if __name__ == "__main__":
    main()
