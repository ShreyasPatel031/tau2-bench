"""Read the tau-bench inbox (see AGENT_COMMS_PROTOCOL.md).

Messages are decoded first and acknowledged only after they have been printed,
so a decoding problem never loses a message. The subscription also retains
acknowledged messages for 7 days (replay with `gcloud pubsub subscriptions seek`).

Usage: python tau_bus_pull.py [subscription]
"""

import base64
import json
import subprocess
import sys

sub = sys.argv[1] if len(sys.argv) > 1 else "claude-tau2-sim"
out = subprocess.run(
    ["gcloud", "pubsub", "subscriptions", "pull", sub, "--limit=20", "--format=json"],
    capture_output=True,
    text=True,
).stdout
msgs = json.loads(out or "[]")
print(len(msgs), "messages")
acks = []
for m in msgs:
    msg = m["message"]
    raw = msg.get("data", "")
    raw += "=" * (-len(raw) % 4)
    try:
        text = base64.b64decode(raw, altchars=b"-_").decode("utf-8", "replace")
    except Exception as e:  # keep the message unacknowledged
        print("--- undecodable message", msg.get("messageId"), e)
        continue
    a = msg.get("attributes") or {}
    print("---", msg.get("publishTime"), a.get("from"), a.get("type"), a.get("thread"), a.get("artifact") or a.get("ref") or "")
    print(text)
    acks.append(m["ackId"])
if acks:
    subprocess.run(["gcloud", "pubsub", "subscriptions", "ack", sub, "--ack-ids=" + ",".join(acks)], capture_output=True)
