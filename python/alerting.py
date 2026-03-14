"""Polybot — Discord and Telegram alerting."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Any

import httpx
import structlog

logger = structlog.get_logger()


class AlertType(Enum):
    """Types of alerts the bot can send."""

    TRADE_EXECUTED = "trade_executed"
    CIRCUIT_BREAKER = "circuit_breaker"
    DAILY_PNL = "daily_pnl"
    KILL_SWITCH = "kill_switch"
    ERROR = "error"


# Color mapping for Discord embeds (decimal RGB values)
_ALERT_COLORS: dict[AlertType, int] = {
    AlertType.TRADE_EXECUTED: 0x2ECC71,  # green
    AlertType.CIRCUIT_BREAKER: 0xE74C3C,  # red
    AlertType.DAILY_PNL: 0x3498DB,  # blue
    AlertType.KILL_SWITCH: 0xE74C3C,  # red
    AlertType.ERROR: 0xE67E22,  # orange
}


def build_discord_payload(
    message: str,
    *,
    alert_type: AlertType = AlertType.ERROR,
    embed: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a Discord webhook JSON payload.

    If *embed* is provided it is sent as-is inside the embeds list.
    Otherwise a default embed is constructed from *message* and *alert_type*.
    """
    if embed is not None:
        return {"embeds": [embed]}

    return {
        "embeds": [
            {
                "title": f"Polybot — {alert_type.value.replace('_', ' ').title()}",
                "description": message,
                "color": _ALERT_COLORS.get(alert_type, 0x95A5A6),
                "timestamp": datetime.now(tz=UTC).isoformat(),
            }
        ]
    }


def build_telegram_payload(chat_id: str, message: str) -> dict[str, Any]:
    """Build a Telegram sendMessage JSON payload."""
    return {
        "chat_id": chat_id,
        "text": message,
        "parse_mode": "Markdown",
    }


async def send_discord_alert(
    webhook_url: str,
    message: str,
    *,
    alert_type: AlertType = AlertType.ERROR,
    embed: dict[str, Any] | None = None,
) -> bool:
    """Send an alert to a Discord webhook.

    Returns *True* on success, *False* on failure.
    """
    if not webhook_url:
        logger.debug("alerting.discord_skipped", reason="no_webhook_url")
        return False

    payload = build_discord_payload(message, alert_type=alert_type, embed=embed)

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(webhook_url, json=payload)
            resp.raise_for_status()
        logger.info("alerting.discord_sent", alert_type=alert_type.value)
        return True
    except httpx.HTTPStatusError as exc:
        logger.warning(
            "alerting.discord_http_error",
            status=exc.response.status_code,
            body=exc.response.text[:200],
        )
        return False
    except httpx.HTTPError as exc:
        logger.warning("alerting.discord_error", error=str(exc))
        return False


async def send_telegram_alert(
    bot_token: str,
    chat_id: str,
    message: str,
) -> bool:
    """Send an alert via Telegram Bot API.

    Returns *True* on success, *False* on failure.
    """
    if not bot_token or not chat_id:
        logger.debug("alerting.telegram_skipped", reason="missing_credentials")
        return False

    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload = build_telegram_payload(chat_id, message)

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
        logger.info("alerting.telegram_sent")
        return True
    except httpx.HTTPStatusError as exc:
        logger.warning(
            "alerting.telegram_http_error",
            status=exc.response.status_code,
            body=exc.response.text[:200],
        )
        return False
    except httpx.HTTPError as exc:
        logger.warning("alerting.telegram_error", error=str(exc))
        return False


class AlertManager:
    """Convenience wrapper that sends to all configured channels."""

    def __init__(
        self,
        *,
        discord_webhook_url: str = "",
        telegram_bot_token: str = "",
        telegram_chat_id: str = "",
    ) -> None:
        self.discord_webhook_url = discord_webhook_url
        self.telegram_bot_token = telegram_bot_token
        self.telegram_chat_id = telegram_chat_id

    async def send(
        self,
        message: str,
        *,
        alert_type: AlertType = AlertType.ERROR,
        embed: dict[str, Any] | None = None,
    ) -> None:
        """Send alert to all configured channels (best-effort)."""
        if self.discord_webhook_url:
            await send_discord_alert(
                self.discord_webhook_url,
                message,
                alert_type=alert_type,
                embed=embed,
            )

        if self.telegram_bot_token and self.telegram_chat_id:
            # Prefix the message with the alert type for Telegram
            prefix = f"*[{alert_type.value.upper()}]*\n"
            await send_telegram_alert(
                self.telegram_bot_token,
                self.telegram_chat_id,
                prefix + message,
            )

    async def notify_circuit_breaker(self, action: str, details: str) -> None:
        """Send a circuit breaker state change alert."""
        msg = f"Circuit breaker: {action}\n{details}"
        await self.send(msg, alert_type=AlertType.CIRCUIT_BREAKER)

    async def notify_kill_switch(self, reason: str, positions: dict[str, Any]) -> None:
        """Send a kill switch activation alert."""
        pos_summary = ", ".join(f"{k}: qty={v.get('quantity', '?')}" for k, v in positions.items())
        msg = f"KILL SWITCH ACTIVATED\nReason: {reason}\nPositions: {pos_summary or 'none'}"
        await self.send(msg, alert_type=AlertType.KILL_SWITCH)

    async def notify_trade(self, strategy: str, side: str, price: str, qty: str) -> None:
        """Send a trade execution alert."""
        msg = f"Trade: {strategy} {side} {qty}@{price}"
        await self.send(msg, alert_type=AlertType.TRADE_EXECUTED)

    async def notify_daily_pnl(self, realized: str, unrealized: str, trades: int) -> None:
        """Send a daily P&L summary alert."""
        msg = (
            f"Daily P&L Summary\n"
            f"Realized: ${realized}\n"
            f"Unrealized: ${unrealized}\n"
            f"Trades today: {trades}"
        )
        await self.send(msg, alert_type=AlertType.DAILY_PNL)
