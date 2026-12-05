"""Send one tau-bench/v1 message on the project bus (see AGENT_COMMS_PROTOCOL.md).

Usage: python tau_bus_send.py <to> <type> <thread> <artifact-or-empty> <body>
"""
import json, subprocess, sys, datetime
to, typ, thread, artifact, body = sys.argv[1:6]
ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
attrs = {"from": "tau2-sim", "to": to, "ts": ts, "project": "tau-bench", "type": typ, "thread": thread}
if artifact: attrs["artifact"] = artifact
payload = {"protocol": "tau-bench/v1", **attrs, "artifact": artifact or None, "body": body}
r = subprocess.run(["gcloud", "pubsub", "topics", "publish", "agent-msgs", "--attribute=" + ",".join(f"{k}={v}" for k, v in attrs.items()), "--message=" + json.dumps(payload), "--format=value(messageIds)"], capture_output=True, text=True)
print(typ, thread, (r.stdout or r.stderr).strip()[-60:])
