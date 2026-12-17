"""Record a hold and label it while it happens.

Start it once the call is on the Mac (moved from the iPhone):

    uv run python scripts/collect_hold.py bezeq

While it runs:
  * the tracker's live guesses are printed (learning / learned / alert / ...)
  * the call is audible on the Mac while the system learns, muted once it has
    learned, audible again on an alert, and muted again 15 s after the alert if
    no new speech followed
  * press Enter          when a LIVE AGENT starts talking
  * type r + Enter       when a recorded message you have not heard before starts
  * type m + Enter       "not an agent": mute again and keep waiting
  * type q + Enter       to stop
It stops by itself 10 s after you mark the agent (so the greeting is kept but
not the conversation), or when the call leaves the Mac.

Writes recordings/hold_<company>_<time>.wav, appends your marks to
data/labels.csv and the tracker's guesses to data/predictions.csv, so that
later the guesses can be scored against your marks.
"""

import argparse
import csv
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "brain"))

from hold_tracker import HoldTracker  # noqa: E402

try:
    from notify import PhoneNotifier  # noqa: E402
except ImportError:                   # pywebpush not installed yet
    PhoneNotifier = None

SAMPLE_RATE = 16000
BLOCK = 1600                      # 100 ms of 16-bit mono
AFTER_AGENT_SECONDS = 10.0


def append_rows(path: Path, header: list[str], rows: list[list]) -> None:
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(header)
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("company", help="short name, English letters, e.g. bezeq")
    parser.add_argument("--learn", type=float, default=90.0, help="minimum learning seconds after the hold starts")
    parser.add_argument("--no-auto-mute", action="store_true",
                        help="keep the call audible on the Mac the whole time")
    parser.add_argument("--update-minutes", type=float, default=3.0,
                        help="send a status update to the phone every N minutes")
    parser.add_argument("--probe", action="store_true",
                        help='on an alert play "hello?" in your voice, and "just a second" when you '
                             'mark the agent (record them with scripts/record_voice.py)')
    args = parser.parse_args()

    pid = subprocess.run(["pgrep", "avconferenced"], capture_output=True, text=True).stdout.split()
    if not pid:
        sys.exit("No call audio process found. Move the call to the Mac first.")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"hold_{args.company}_{stamp}.wav"
    wav = ROOT / "recordings" / name
    wav.parent.mkdir(exist_ok=True)

    command = [str(ROOT / "capture" / "holdtap"), "--pid", pid[0], "--stream", "--out", str(wav)]
    capture = subprocess.Popen(command, stdout=subprocess.PIPE)

    def set_audible(audible: bool) -> None:
        if args.no_auto_mute or capture.poll() is not None:
            return
        os.kill(capture.pid, signal.SIGUSR1 if audible else signal.SIGUSR2)

    def play_voice(name: str) -> None:
        """Play the user's own recording into the call, through the virtual microphone
        (see brain/voice_out.py). Runs in a thread so the audio loop never waits."""
        from voice_out import play
        threading.Thread(target=play, args=(name,), daemon=True).start()

    def act(event) -> None:
        if event.kind in ("learned", "back_to_waiting"):
            set_audible(False)
            state["name"] = "waiting"
            if event.kind == "learned":
                notify("למדתי את ההמתנה", "אפשר להפסיק להקשיב. אעדכן כאן.")
            else:
                notify("ממשיך להמתין", "זה לא היה נציג. השיחה מושתקת שוב.")
        elif event.kind == "call_left_mac":
            state["name"] = "done"
            notify("ההמתנה הסתיימה", "השיחה עברה לטלפון או הסתיימה.")
        elif event.kind == "unknown_speech":
            state["name"] = "alert"
            notify("ייתכן שנציג עלה!", "השיחה פתוחה במק. אם זה נציג, העבר אותה לטלפון.",
                   kind="alert", urgent=True)
            set_audible(True)
            print("\a", end="", flush=True)                 # terminal bell
            if args.probe:
                play_voice("hello")

    tracker = HoldTracker(min_learning_seconds=args.learn)

    phone = None
    if PhoneNotifier is not None:
        try:
            phone = PhoneNotifier()
            print("Phone notifications: on")
        except FileNotFoundError:
            print("Phone notifications: off (not paired; see scripts/phone_setup.py)")
    state = {"name": "learning", "next_update": args.update_minutes * 60}

    def status() -> dict:
        return {"state": state["name"], "elapsed": round(now()), "position": None,
                "eta_minutes": None, "options": []}

    def notify(title: str, body: str, kind: str = "update", urgent: bool = False) -> None:
        if phone is not None:
            phone.send_async(title, body, kind=kind, status=status(), urgent=urgent)
    clock = {"samples": 0}
    predictions: list[list] = []
    marks: list[list] = []
    stop_at = {"time": None}
    done = threading.Event()

    def now() -> float:
        return clock["samples"] / SAMPLE_RATE

    def reader() -> None:
        stream = capture.stdout
        while not done.is_set():
            data = stream.read(BLOCK * 2)
            if not data:
                break
            block = np.frombuffer(data[: len(data) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
            for event in tracker.feed(block):
                predictions.append([name, f"{event.time:.2f}", event.kind, event.detail])
                print(f"  [{event.time:7.1f}s] tracker: {event.kind}  {event.detail}", flush=True)
                act(event)
                if event.kind == "call_left_mac" and stop_at["time"] is None:
                    stop_at["time"] = event.time + 2.0
            clock["samples"] += len(block)
            if state["name"] == "waiting" and now() >= state["next_update"]:
                notify("עדיין ממתין", f"{int(now() // 60)} דקות בהמתנה. אין נציג עדיין.")
            if now() >= state["next_update"]:
                state["next_update"] += args.update_minutes * 60
            if stop_at["time"] is not None and now() >= stop_at["time"]:
                break
        done.set()

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()

    print(f"\nRecording {name}")
    print("Enter = live agent   r = new recorded message   m = not an agent, mute again   q = stop\n", flush=True)

    def keyboard() -> None:
        for line in sys.stdin:
            key = line.strip().lower()
            t = now()
            if key == "q":
                done.set()
                return
            if key == "m":
                event = tracker.resume_waiting()
                if event:
                    predictions.append([name, f"{t:.2f}", event.kind, event.detail])
                    print(f"  [{t:7.1f}s] you: not an agent - muted again", flush=True)
                    act(event)
                continue
            if key == "r":
                marks.append([name, f"{t:.1f}", "", "recording", "user mark (reaction delay)"])
                print(f"  [{t:7.1f}s] you: new recorded message", flush=True)
            else:
                marks.append([name, f"{t:.1f}", "", "agent", "user mark (reaction delay)"])
                print(f"  [{t:7.1f}s] you: LIVE AGENT - stopping in {AFTER_AGENT_SECONDS:.0f}s", flush=True)
                if args.probe:
                    play_voice("wait")
                stop_at["time"] = t + AFTER_AGENT_SECONDS
        # stdin closed (not a terminal): keep recording until another stop condition

    threading.Thread(target=keyboard, daemon=True).start()
    try:
        while not done.is_set():
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass

    capture.send_signal(signal.SIGINT)                 # holdtap finalizes the WAV
    try:
        capture.wait(timeout=5)
    except subprocess.TimeoutExpired:
        capture.terminate()

    append_rows(ROOT / "data" / "labels.csv", ["file", "start_s", "end_s", "label", "note"], marks)
    append_rows(ROOT / "data" / "predictions.csv", ["file", "time_s", "event", "detail"], predictions)
    print(f"\nSaved {wav.relative_to(ROOT)}  ({now():.0f}s)")
    print(f"Your marks: {len(marks)}, tracker events: {len(predictions)}")


if __name__ == "__main__":
    main()
