"""
Notifications Module — SMS/Email Alert System

Sends critical alerts via Twilio SMS and AWS SNS for:
    - Circuit breaker triggers
    - Large P&L events
    - System health issues
    - Daily summaries
"""

import os
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class NotificationManager:
    """Manages alert notifications via SMS (Twilio), AWS SNS, and Slack."""

    def __init__(self):
        self._twilio_client = None
        self._sns_client = None
        self.twilio_from = os.getenv("TWILIO_FROM_NUMBER")
        self.twilio_to = os.getenv("TWILIO_TO_NUMBER")
        self.sns_topic_arn = os.getenv("SNS_TOPIC_ARN")
        self.slack_webhook = os.getenv("SLACK_WEBHOOK_URL")
        self.telegram_token = os.getenv("TELEGRAM_BOT_TOKEN")
        self.telegram_chat_id = os.getenv("TELEGRAM_CHAT_ID")
        self._enabled = bool(
            os.getenv("TWILIO_ACCOUNT_SID")
            or os.getenv("SNS_TOPIC_ARN")
            or self.slack_webhook
            or self.telegram_token
        )

    def _get_twilio(self):
        """Lazy-initialize Twilio client."""
        if self._twilio_client is None:
            sid = os.getenv("TWILIO_ACCOUNT_SID")
            token = os.getenv("TWILIO_AUTH_TOKEN")
            if sid and token:
                from twilio.rest import Client
                self._twilio_client = Client(sid, token)
        return self._twilio_client

    def _get_sns(self):
        """Lazy-initialize AWS SNS client."""
        if self._sns_client is None and self.sns_topic_arn:
            import boto3
            self._sns_client = boto3.client("sns")
        return self._sns_client

    def send_alert(
        self,
        message: str,
        level: str = "INFO",
        via_sms: bool = True,
        via_sns: bool = True,
        via_slack: bool = True,
        via_telegram: bool = True,
    ) -> bool:
        """
        Send an alert notification.

        Args:
            message: Alert message text
            level: INFO, WARNING, CRITICAL
            via_sms: Send via Twilio SMS
            via_sns: Send via AWS SNS
            via_slack: Send via Slack webhook
            via_telegram: Send via Telegram Bot

        Returns:
            True if at least one delivery succeeded
        """
        if not self._enabled:
            logger.info(f"Alert (not sent): [{level}] {message}")
            return False

        prefix = f"[{level}] OptionsPro: "
        full_message = prefix + message
        success = False

        if via_sms:
            success = self._send_sms(full_message) or success

        if via_sns:
            success = self._send_sns(full_message, level) or success

        if via_slack:
            success = self._send_slack(full_message, level) or success

        if via_telegram:
            success = self._send_telegram(full_message, level) or success

        return success

    def _send_sms(self, message: str) -> bool:
        """Send SMS via Twilio."""
        client = self._get_twilio()
        if not client or not self.twilio_from or not self.twilio_to:
            return False

        try:
            client.messages.create(
                body=message[:1600],  # SMS limit
                from_=self.twilio_from,
                to=self.twilio_to,
            )
            logger.info(f"SMS sent: {message[:80]}...")
            return True
        except Exception as e:
            logger.error(f"SMS failed: {e}")
            return False

    def _send_sns(self, message: str, level: str) -> bool:
        """Publish to AWS SNS topic."""
        client = self._get_sns()
        if not client or not self.sns_topic_arn:
            return False

        try:
            client.publish(
                TopicArn=self.sns_topic_arn,
                Subject=f"OptionsPro Alert [{level}]",
                Message=message,
            )
            logger.info(f"SNS published: {message[:80]}...")
            return True
        except Exception as e:
            logger.error(f"SNS failed: {e}")
            return False

    def _send_telegram(self, message: str, level: str) -> bool:
        """Send message via Telegram Bot API."""
        if not self.telegram_token or not self.telegram_chat_id:
            return False

        emoji = {"INFO": "\u2139\ufe0f", "WARNING": "\u26a0\ufe0f", "CRITICAL": "\ud83d\udea8"}.get(level, "")
        text = f"{emoji} {message}" if emoji else message

        try:
            import requests
            resp = requests.post(
                f"https://api.telegram.org/bot{self.telegram_token}/sendMessage",
                json={
                    "chat_id": self.telegram_chat_id,
                    "text": text,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": True,
                },
                timeout=10,
            )
            if resp.status_code == 200:
                logger.info(f"Telegram sent: {message[:80]}...")
                return True
            else:
                logger.warning(f"Telegram API returned {resp.status_code}: {resp.text[:100]}")
                return False
        except Exception as e:
            logger.error(f"Telegram failed: {e}")
            return False

    def _send_slack(self, message: str, level: str) -> bool:
        """Send to Slack via incoming webhook."""
        if not self.slack_webhook:
            return False

        color_map = {"INFO": "#36a64f", "WARNING": "#ff9900", "CRITICAL": "#ff0000"}
        color = color_map.get(level, "#439FE0")

        try:
            import requests
            payload = {
                "attachments": [{
                    "color": color,
                    "text": message,
                    "footer": "OptionsPro Trading Bot",
                }]
            }
            resp = requests.post(self.slack_webhook, json=payload, timeout=10)
            if resp.status_code == 200:
                logger.info(f"Slack sent: {message[:80]}...")
                return True
            else:
                logger.warning(f"Slack webhook returned {resp.status_code}")
                return False
        except Exception as e:
            logger.error(f"Slack failed: {e}")
            return False

    # --- Convenience methods ---

    def alert_circuit_breaker(self, level: str, reason: str) -> None:
        """Alert on circuit breaker trigger."""
        self.send_alert(
            f"Circuit Breaker [{level.upper()}]: {reason}",
            level="CRITICAL",
        )

    def alert_trade_filled(self, strategy: str, underlying: str, pnl: float) -> None:
        """Alert on significant trade fill."""
        self.send_alert(
            f"Trade filled: {strategy} on {underlying}, P&L impact: ${pnl:+,.2f}",
            level="INFO",
        )

    def alert_daily_summary(self, summary: str) -> None:
        """Send daily performance summary."""
        self.send_alert(summary, level="INFO", via_sms=True, via_sns=True)

    def alert_system_error(self, error: str) -> None:
        """Alert on system error."""
        self.send_alert(f"System Error: {error}", level="CRITICAL")
