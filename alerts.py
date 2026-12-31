"""Decides when to warn, and sends the warning."""
import os
import threading
import urllib.parse
import urllib.request
import config


def should_alert(count, previous):
    """previous is None on the first check."""
    if previous is None:
        return count >= config.THRESHOLD
    crossed = previous < config.THRESHOLD <= count
    return crossed or count - previous >= config.RISE


def call(user, message):
    """Rings a Telegram user through the free CallMeBot service and reads the message aloud."""
    query = urllib.parse.urlencode({"user": user, "text": message})
    try:
        with urllib.request.urlopen("https://api.callmebot.com/start.php?" + query, timeout=90) as reply:
            print("Call requested, CallMeBot replied with status", reply.status)
    except Exception as error:
        print("Call failed:", error)


def send(message):
    print("ALERT:", message)
    if os.getenv("CALL_USER"):  # in the background, so the dashboard does not wait
        threading.Thread(target=call, args=(os.getenv("CALL_USER"), message)).start()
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
