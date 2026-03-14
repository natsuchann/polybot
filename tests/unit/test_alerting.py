"""Tests for python.alerting — Discord and Telegram alerts."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from python.alerting import (
    AlertManager,
    AlertType,
    build_discord_payload,
    build_telegram_payload,
    send_discord_alert,
    send_telegram_alert,
)


# ---------------------------------------------------------------------------
# Payload builders
# ---------------------------------------------------------------------------


class TestBuildDiscordPayload:
    def test_default_embed(self) -> None:
        payload = build_discord_payload("server is on fire", alert_type=AlertType.ERROR)
        assert "embeds" in payload
        embed = payload["embeds"][0]
        assert "Polybot" in embed["title"]
        assert "Error" in embed["title"]
        assert embed["description"] == "server is on fire"
        assert "color" in embed
        assert "timestamp" in embed

    def test_trade_executed_title(self) -> None:
        payload = build_discord_payload("BUY 10@0.55", alert_type=AlertType.TRADE_EXECUTED)
        embed = payload["embeds"][0]
        assert "Trade Executed" in embed["title"]

    def test_custom_embed_passthrough(self) -> None:
        custom = {"title": "Custom", "description": "hello", "color": 123}
        payload = build_discord_payload("ignored", embed=custom)
        assert payload == {"embeds": [custom]}

    def test_circuit_breaker_color(self) -> None:
        payload = build_discord_payload("halted", alert_type=AlertType.CIRCUIT_BREAKER)
        embed = payload["embeds"][0]
        assert embed["color"] == 0xE74C3C  # red

    def test_daily_pnl_color(self) -> None:
        payload = build_discord_payload("$42", alert_type=AlertType.DAILY_PNL)
        embed = payload["embeds"][0]
        assert embed["color"] == 0x3498DB  # blue


class TestBuildTelegramPayload:
    def test_basic_payload(self) -> None:
        payload = build_telegram_payload("12345", "hello world")
        assert payload["chat_id"] == "12345"
        assert payload["text"] == "hello world"
        assert payload["parse_mode"] == "Markdown"


# ---------------------------------------------------------------------------
# send_discord_alert
# ---------------------------------------------------------------------------


class TestSendDiscordAlert:
    @pytest.mark.asyncio
    async def test_success(self) -> None:
        mock_resp = AsyncMock()
        mock_resp.status_code = 204
        mock_resp.raise_for_status = lambda: None

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_resp)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch("python.alerting.httpx.AsyncClient", return_value=mock_client):
            result = await send_discord_alert(
                "https://discord.com/api/webhooks/test",
                "test message",
            )

        assert result is True
        mock_client.post.assert_called_once()
        call_args = mock_client.post.call_args
        assert call_args[0][0] == "https://discord.com/api/webhooks/test"

    @pytest.mark.asyncio
    async def test_empty_url_skips(self) -> None:
        result = await send_discord_alert("", "test")
        assert result is False

    @pytest.mark.asyncio
    async def test_http_error_returns_false(self) -> None:
        mock_resp = AsyncMock()
        mock_resp.status_code = 429
        mock_resp.text = "rate limited"
        # raise_for_status is a sync method in httpx — use MagicMock, not AsyncMock
        mock_resp.raise_for_status = MagicMock(
            side_effect=httpx.HTTPStatusError(
                "429", request=httpx.Request("POST", "http://x"), response=mock_resp
            )
        )

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_resp)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch("python.alerting.httpx.AsyncClient", return_value=mock_client):
            result = await send_discord_alert("https://discord.com/api/webhooks/test", "test")

        assert result is False

    @pytest.mark.asyncio
    async def test_connection_error_returns_false(self) -> None:
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=httpx.ConnectError("connection refused"))
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch("python.alerting.httpx.AsyncClient", return_value=mock_client):
            result = await send_discord_alert("https://discord.com/api/webhooks/test", "test")

        assert result is False


# ---------------------------------------------------------------------------
# send_telegram_alert
# ---------------------------------------------------------------------------


class TestSendTelegramAlert:
    @pytest.mark.asyncio
    async def test_success(self) -> None:
        mock_resp = AsyncMock()
        mock_resp.status_code = 200
        mock_resp.raise_for_status = lambda: None

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_resp)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch("python.alerting.httpx.AsyncClient", return_value=mock_client):
            result = await send_telegram_alert("BOT_TOKEN", "CHAT_ID", "hello")

        assert result is True
        call_args = mock_client.post.call_args
        assert "BOT_TOKEN" in call_args[0][0]

    @pytest.mark.asyncio
    async def test_missing_token_skips(self) -> None:
        result = await send_telegram_alert("", "CHAT_ID", "hello")
        assert result is False

    @pytest.mark.asyncio
    async def test_missing_chat_id_skips(self) -> None:
        result = await send_telegram_alert("TOKEN", "", "hello")
        assert result is False

    @pytest.mark.asyncio
    async def test_http_error_returns_false(self) -> None:
        mock_resp = AsyncMock()
        mock_resp.status_code = 401
        mock_resp.text = "unauthorized"
        # raise_for_status is a sync method in httpx — use MagicMock, not AsyncMock
        mock_resp.raise_for_status = MagicMock(
            side_effect=httpx.HTTPStatusError(
                "401", request=httpx.Request("POST", "http://x"), response=mock_resp
            )
        )

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_resp)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch("python.alerting.httpx.AsyncClient", return_value=mock_client):
            result = await send_telegram_alert("TOKEN", "CHAT_ID", "hello")

        assert result is False


# ---------------------------------------------------------------------------
# AlertManager
# ---------------------------------------------------------------------------


class TestAlertManager:
    @pytest.mark.asyncio
    async def test_send_dispatches_to_discord(self) -> None:
        mgr = AlertManager(discord_webhook_url="https://discord.com/api/webhooks/test")

        with patch("python.alerting.send_discord_alert", new_callable=AsyncMock) as mock_discord:
            mock_discord.return_value = True
            await mgr.send("hello", alert_type=AlertType.TRADE_EXECUTED)

        mock_discord.assert_called_once()
        assert mock_discord.call_args[0][0] == "https://discord.com/api/webhooks/test"

    @pytest.mark.asyncio
    async def test_send_dispatches_to_telegram(self) -> None:
        mgr = AlertManager(telegram_bot_token="TOKEN", telegram_chat_id="CHAT")

        with patch(
            "python.alerting.send_telegram_alert", new_callable=AsyncMock
        ) as mock_telegram:
            mock_telegram.return_value = True
            await mgr.send("hello", alert_type=AlertType.ERROR)

        mock_telegram.assert_called_once()
        assert mock_telegram.call_args[0][0] == "TOKEN"
        assert mock_telegram.call_args[0][1] == "CHAT"

    @pytest.mark.asyncio
    async def test_send_skips_unconfigured_channels(self) -> None:
        mgr = AlertManager()  # no channels configured

        with (
            patch("python.alerting.send_discord_alert", new_callable=AsyncMock) as mock_discord,
            patch(
                "python.alerting.send_telegram_alert", new_callable=AsyncMock
            ) as mock_telegram,
        ):
            await mgr.send("hello")

        mock_discord.assert_not_called()
        mock_telegram.assert_not_called()

    @pytest.mark.asyncio
    async def test_notify_circuit_breaker(self) -> None:
        mgr = AlertManager(discord_webhook_url="https://hook.test")

        with patch("python.alerting.send_discord_alert", new_callable=AsyncMock) as mock_discord:
            mock_discord.return_value = True
            await mgr.notify_circuit_breaker("halt", "consecutive losses: 3")

        assert mock_discord.call_args[1]["alert_type"] == AlertType.CIRCUIT_BREAKER

    @pytest.mark.asyncio
    async def test_notify_kill_switch(self) -> None:
        mgr = AlertManager(discord_webhook_url="https://hook.test")
        positions = {"strat:mkt1": {"quantity": "10", "side": "buy"}}

        with patch("python.alerting.send_discord_alert", new_callable=AsyncMock) as mock_discord:
            mock_discord.return_value = True
            await mgr.notify_kill_switch("kill_switch", positions)

        msg = mock_discord.call_args[0][1]
        assert "KILL SWITCH" in msg
        assert "strat:mkt1" in msg

    @pytest.mark.asyncio
    async def test_notify_trade(self) -> None:
        mgr = AlertManager(discord_webhook_url="https://hook.test")

        with patch("python.alerting.send_discord_alert", new_callable=AsyncMock) as mock_discord:
            mock_discord.return_value = True
            await mgr.notify_trade("sub_dollar", "buy", "0.55", "100")

        msg = mock_discord.call_args[0][1]
        assert "sub_dollar" in msg
        assert "0.55" in msg

    @pytest.mark.asyncio
    async def test_notify_daily_pnl(self) -> None:
        mgr = AlertManager(discord_webhook_url="https://hook.test")

        with patch("python.alerting.send_discord_alert", new_callable=AsyncMock) as mock_discord:
            mock_discord.return_value = True
            await mgr.notify_daily_pnl("42.50", "-5.00", 15)

        msg = mock_discord.call_args[0][1]
        assert "42.50" in msg
        assert "15" in msg
