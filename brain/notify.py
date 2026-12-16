"""Send notifications to the phone app (Web Push, free, no Apple developer account).

The phone app (docs/app, served by GitHub Pages and added to the iPhone home
screen) subscribes to push and hands its subscription to the Mac once
(scripts/phone_setup.py pair). From then on the Mac sends messages through
Apple's push service, signed with our own VAPID key.

Secrets live outside the repository, in ~/.hold-assistant/:
  vapid_private.pem   the signing key (the public half is in docs/app/config.js)
  subscription.json   where to send (the phone's push endpoint and keys)
"""

import json
import subprocess
import threading
from pathlib import Path

HOME = Path.home() / ".hold-assistant"
PRIVATE_KEY = HOME / "vapid_private.pem"
SUBSCRIPTION = HOME / "subscription.json"


def contact() -> str:
    """VAPID needs a contact for the push service; the git e-mail if there is one."""
    try:
        email = subprocess.run(["git", "config", "user.email"], capture_output=True, text=True).stdout.strip()
    except OSError:
        email = ""
    return f"mailto:{email or 'hold-assistant@example.com'}"


class PhoneNotifier:
    def __init__(self):
        if not (PRIVATE_KEY.exists() and SUBSCRIPTION.exists()):
            raise FileNotFoundError("phone not paired: run scripts/phone_setup.py keys, then pair")
        self.subscription = json.loads(SUBSCRIPTION.read_text())
        self.claims = {"sub": contact()}

    def send(self, title: str, body: str, kind: str = "update", status: dict | None = None,
             urgent: bool = False) -> bool:
        """Blocking send. Returns True when the push service accepted it."""
        from pywebpush import WebPushException, webpush

        payload = {"title": title, "body": body, "kind": kind}
        if status is not None:
            payload["status"] = status
        try:
            webpush(
                subscription_info=self.subscription,
                data=json.dumps(payload, ensure_ascii=False),
                vapid_private_key=str(PRIVATE_KEY),
                vapid_claims=dict(self.claims),
                ttl=300 if not urgent else 60,
                headers={"Urgency": "high" if urgent else "normal"},
            )
            return True
        except WebPushException as error:
            response = getattr(error, "response", None)
            code = response.status_code if response is not None else "?"
            print(f"[phone] push failed ({code}): {error}", flush=True)
            if code in (404, 410):
                print("[phone] the phone's subscription expired: pair again", flush=True)
            return False

    def send_async(self, *args, **kwargs) -> None:
        """Fire and forget, so the audio loop never waits for the network."""
        threading.Thread(target=self.send, args=args, kwargs=kwargs, daemon=True).start()
