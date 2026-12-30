"""Decides when to warn, and sends the warning."""
import os
import urllib.parse
import urllib.request
import config


def should_alert(count, previous):
    """previous is None on the first check."""
    if previous is None:
        return count >= config.THRESHOLD
    crossed = previous < config.THRESHOLD <= count
    return crossed or count - previous >= config.RISE


def send(message):
    print("ALERT:", message)
    token, chat = os.getenv("TG_TOKEN"), os.getenv("TG_CHAT_ID")
    if not (token and chat):
        return False
    data = urllib.parse.urlencode({"chat_id": chat, "text": message}).encode()
    try:
        urllib.request.urlopen(f"https://api.telegram.org/bot{token}/sendMessage", data, timeout=10)
    except OSError as error:
        print("Telegram failed:", error)
        return False
    return True
