"""Connect the phone app to this Mac.

    uv run python scripts/phone_setup.py keys    # once: create the signing key, write docs/app/config.js
    uv run python scripts/phone_setup.py pair    # after "copy pairing code" on the phone
    uv run python scripts/phone_setup.py test    # send a test notification

"pair" reads the code from the clipboard (copied on the iPhone, it reaches the
Mac through Universal Clipboard), or takes it as an argument.
"""

import base64
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "brain"))

from notify import HOME, PRIVATE_KEY, SUBSCRIPTION, PhoneNotifier  # noqa: E402

CONFIG_JS = ROOT / "docs" / "app" / "config.js"


def keys() -> None:
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
    from py_vapid import Vapid01

    HOME.mkdir(exist_ok=True)
    vapid = Vapid01()
    if PRIVATE_KEY.exists():
        vapid = Vapid01.from_file(str(PRIVATE_KEY))
        print(f"Using the existing key in {PRIVATE_KEY}")
    else:
        vapid.generate_keys()
        vapid.save_key(str(PRIVATE_KEY))
        PRIVATE_KEY.chmod(0o600)
        print(f"Created {PRIVATE_KEY} (keep it private; it is outside the repository)")
    raw = vapid.public_key.public_bytes(Encoding.X962, PublicFormat.UncompressedPoint)
    public = base64.urlsafe_b64encode(raw).rstrip(b"=").decode()
    CONFIG_JS.write_text(
        "// Filled in by: uv run python scripts/phone_setup.py keys\n"
        f'window.HOLD_CONFIG = {{ vapidPublicKey: "{public}" }};\n'
    )
    print(f"Wrote the public key to {CONFIG_JS.relative_to(ROOT)}. Commit and push it so the app gets it.")


def pair(code: str | None) -> None:
    if code is None:
        code = subprocess.run(["pbpaste"], capture_output=True, text=True).stdout.strip()
    if not code.startswith("HOLD1:"):
        sys.exit("No pairing code found. On the phone tap 'copy pairing code', then run this again.")
    subscription = json.loads(base64.b64decode(code[len("HOLD1:"):]).decode("utf-8"))
    if "endpoint" not in subscription or "keys" not in subscription:
        sys.exit("The pairing code is not complete. Copy it again on the phone.")
    HOME.mkdir(exist_ok=True)
    SUBSCRIPTION.write_text(json.dumps(subscription))
    SUBSCRIPTION.chmod(0o600)
    print(f"Paired. Saved to {SUBSCRIPTION}")
    test()


def test() -> None:
    notifier = PhoneNotifier()
    ok = notifier.send(
        "החיבור עובד",
        "מעכשיו העדכונים מההמתנה יגיעו לכאן.",
        status={"state": "idle"},
    )
    print("Test notification sent." if ok else "The push service refused the notification (see above).")


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "keys":
        keys()
    elif command == "pair":
        pair(sys.argv[2] if len(sys.argv) > 2 else None)
    elif command == "test":
        test()
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
