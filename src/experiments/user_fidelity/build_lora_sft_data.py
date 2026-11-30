"""Training data for the single-pass open-model user (Phase 3, Step 3.1).

Every example is (tau2 user-simulator prompt, flipped dialogue prefix) -> the
next customer turn, in exactly the prompt format `CalibratedUserSimulator`
uses at run time with `preset="lora"`.

Sources (license-clean, typed chat only):
  * ABCD v1.1 `train` (MIT): real customer turns. Conversations in the
    calibration bank's held-out split are excluded.
  * Control-token preservation: final ABCD customer turns followed by
    `###STOP###`, and hand-off turns answered with `###TRANSFER###`.
  * telecom dual-control preservation: synthetic turns in which the user calls
    one of the tau2 telecom user tools or reports the tool's real output in a
    short casual message. Tool schemas and outputs come from the tau2 telecom
    environment; no tau2 task scenario is used.

Never used: TAU-USI, MultiWOZ, Taskmaster, tau2 task scenarios.

Outputs (JSONL, one example per line, not committed):
  sft.jsonl       ~15k   {"messages", "target", ["tools"], "kind", "id"}
  dpo_r1.jsonl     5k    fresh ABCD train contexts with the human turn
  dpo_r2.jsonl     4k    fresh ABCD train contexts with the human turn
  dev.jsonl        200   ABCD dev turns for the Stage-A sanity gate

Usage:
  UV_FROZEN=1 uv run python -m experiments.user_fidelity.build_lora_sft_data \
      --human-dir /path/external_human --out-dir /path/lora_data
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from experiments.user_fidelity.build_calibration_3domain import split_of
from tau2.user.user_simulator import UserSimulator
from tau2.user.user_simulator_calibrated import mask_lookup_ids

GREETING = "Hi! How can I help you today?"
OPENING_MASK_RATE = 0.91
UPSAMPLE_RE = re.compile(
    r"\?|don'?t (know|remember|have)|not sure|no idea|can'?t find"
    r"|\b(no,|but i|that'?s not|still|why|again|ridiculous|unacceptable)\b",
    re.I,
)
LABELS = {
    "customer_name": "Your name",
    "email": "Email",
    "phone": "Phone",
    "username": "Username",
    "member_level": "Membership level",
    "order_id": "Order id",
    "account_id": "Account id",
    "zip_code": "Zip code",
    "street_address": "Street address",
    "full_address": "Address",
    "payment_method": "Payment method",
    "purchase_date": "Purchase date",
}


def clean(t: str) -> str:
    return re.sub(r"\s+", " ", t or "").strip()


def merged_turns(conv: dict) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for spk, text in conv["original"]:
        if spk not in ("agent", "customer"):
            continue
        text = clean(text)
        if not text:
            continue
        if out and out[-1][0] == spk:
            out[-1] = (spk, out[-1][1] + " " + text)
        else:
            out.append((spk, text))
    return out


def scenario_card(conv: dict, turns: list[tuple[str, str]]) -> str:
    """tau2-style scenario built only from facts present in this conversation."""
    sc = conv.get("scenario") or {}
    said = " ".join(t for s, t in turns if s == "customer").lower()
    flow = str(sc.get("flow", "support")).replace("_", " ")
    sub = re.sub(r"_?\d+$", "", str(sc.get("subflow", ""))).replace("_", " ")
    reason = f"You are contacting customer support about {flow}"
    reason += f" ({sub})." if sub else "."
    facts = []
    info = {**(sc.get("personal") or {}), **(sc.get("order") or {})}
    for k, label in LABELS.items():
        v = str(info.get(k) or "").strip()
        if v and (k == "customer_name" or v.lower() in said):
            facts.append(f"{label}: {v}")
    for name in (sc.get("product") or {}).get("names") or []:
        n = str(name).replace("_", " ")
        if any(w in said for w in n.lower().split()) and f"Item: {n}" not in facts:
            facts.append(f"Item: {n}")
    card = f"Reason for call:\n\t{reason}\n"
    if facts:
        card += "Known info:\n\t" + "\n\t".join(facts) + "\n"
    return card


def system_prompt(card: str) -> str:
    return UserSimulator(llm="none", instructions=card).system_prompt


def flip(history: list[tuple[str, str]]) -> list[dict]:
    return [
        {"role": "user" if s == "agent" else "assistant", "content": t}
        for s, t in history
    ]


def abcd_examples(convs: list[dict], tag: str, rng: random.Random):
    """Yield (pool, example) with pool in {"mid", "open", "final"}."""
    for conv in convs:
        cid = f"abcd_{tag}_{conv['convo_id']}"
        if tag == "train" and split_of(f"abcd_train_{conv['convo_id']}") != "train":
            continue
        turns = merged_turns(conv)
        if not turns:
            continue
        if turns[0][0] == "customer":
            turns = [("agent", GREETING)] + turns
        card = scenario_card(conv, turns)
        cust = [i for i, (s, _) in enumerate(turns) if s == "customer"]
        for n, i in enumerate(cust):
            human = turns[i][1]
            if not (1 <= len(human.split()) <= 60):
                continue
            opening = n == 0
            c = card
            if opening and rng.random() < OPENING_MASK_RATE:
                c = mask_lookup_ids(card)
            ex = {
                "id": f"{cid}_u{n}",
                "conv": cid,
                "messages": [{"role": "system", "content": system_prompt(c)}]
                + flip(turns[:i]),
                "target": {"content": human},
                "agent": turns[i - 1][1],
                "human": human,
                "kind": "abcd",
            }
            pool = "final" if i == cust[-1] and len(cust) > 1 else "mid"
            yield ("open" if opening else pool), ex


def telecom_examples(n: int, rng: random.Random) -> list[dict]:
    """Synthetic dual-control turns from the real telecom user tools."""
    from tau2.domains.telecom.environment import get_environment

    env = get_environment()
    tools = {t.name: t for t in env.get_user_tools()}
    asks = {
        "check_status_bar": [
            "Can you look at the status bar at the top of your phone and tell me what you see?",
            "Please check your phone's status bar for me.",
        ],
        "check_network_status": [
            "Could you check your network status?",
            "Can you tell me what your network connection status shows?",
        ],
        "check_sim_status": ["Please check the SIM card status on your phone."],
        "check_apn_settings": [
            "Can you open your APN settings and tell me what they say?"
        ],
        "check_wifi_status": ["Is your Wi-Fi turned on? Please check."],
        "check_network_mode_preference": [
            "What is your preferred network mode set to?"
        ],
        "check_data_restriction_status": [
            "Could you check whether data saver or any data restriction is on?"
        ],
        "check_vpn_status": ["Are you connected to a VPN? Please check."],
        "check_wifi_calling_status": ["Can you check if Wi-Fi calling is enabled?"],
        "run_speed_test": ["Please run a speed test and let me know the result."],
        "toggle_airplane_mode": [
            "Please toggle airplane mode on your phone.",
            "Can you switch airplane mode off for me?",
        ],
        "toggle_data": ["Please turn your mobile data on."],
        "toggle_roaming": ["Could you turn on data roaming?"],
        "reseat_sim_card": ["Please take out your SIM card and put it back in."],
        "reboot_device": ["Let's try restarting your phone. Can you reboot it?"],
        "reset_apn_settings": ["Please reset your APN settings to default."],
        "toggle_wifi": ["Please turn Wi-Fi off for a moment."],
        "disconnect_vpn": ["Can you disconnect the VPN?"],
    }
    asks = {k: v for k, v in asks.items() if k in tools}
    schemas = [t.openai_schema for t in tools.values()]
    issues = [
        "your mobile data is not working",
        "you cannot send picture messages",
        "your phone shows no service",
        "your internet is very slow",
    ]
    lead = ["ok ", "", "it says ", "done. ", "ok it shows ", "alright, "]
    out = []
    names = sorted(asks)
    while len(out) < n:
        name = rng.choice(names)
        issue = rng.choice(issues)
        card = (
            f"Reason for call:\n\tYou are contacting your phone carrier because "
            f"{issue}.\nKnown info:\n\tYou are at home and have your "
            "phone with you.\n"
        )
        msgs = [
            {"role": "system", "content": system_prompt(card)},
            {"role": "user", "content": GREETING},
            {
                "role": "assistant",
                "content": "hi, " + issue.replace("your", "my").replace("you ", "i "),
            },
            {"role": "user", "content": rng.choice(asks[name])},
        ]
        call = {"type": "function", "function": {"name": name, "arguments": {}}}
        k = len(out)
        if k % 2 == 0:
            out.append(
                {
                    "id": f"telecom_call_{k}",
                    "messages": msgs,
                    "tools": schemas,
                    "target": {"content": "", "tool_calls": [call]},
                    "kind": "telecom_call",
                }
            )
            continue
        try:
            fresh = get_environment()
            result = str(fresh.use_user_tool(name))
        except Exception:
            continue
        first = clean(result).split(". ")[0].rstrip(".")
        if not first or len(first.split()) > 30:
            continue
        head = first[0].lower() if first[1:2].islower() else first[0]
        report = (rng.choice(lead) + head + first[1:]).strip()
        out.append(
            {
                "id": f"telecom_report_{k}",
                "messages": msgs
                + [
                    {"role": "assistant", "content": "", "tool_calls": [call]},
                    {"role": "tool", "content": result},
                ],
                "tools": schemas,
                "target": {"content": report},
                "kind": "telecom_report",
            }
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--human-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-abcd", type=int, default=13500)
    ap.add_argument("--n-stop", type=int, default=740)
    ap.add_argument("--n-transfer", type=int, default=60)
    ap.add_argument("--n-telecom", type=int, default=700)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    abcd = json.load(open(args.human_dir / "abcd" / "abcd_v1.1.json"))
    pools: dict[str, list[dict]] = {"mid": [], "open": [], "final": []}
    for pool, ex in abcd_examples(abcd["train"], "train", rng):
        pools[pool].append(ex)
    for v in pools.values():
        rng.shuffle(v)

    # main ABCD set: ~15% openings, rest mid-conversation with rare acts upsampled
    n_open = int(0.15 * args.n_abcd)
    opens = pools["open"][:n_open]
    mids = pools["mid"]
    w = [2.5 if UPSAMPLE_RE.search(e["human"]) else 1.0 for e in mids]
    order = sorted(range(len(mids)), key=lambda i: rng.random() ** (1.0 / w[i]))
    order.reverse()  # weighted sampling without replacement
    n_mid = args.n_abcd - len(opens)
    sft_mid = [mids[i] for i in order[:n_mid]]
    rest = [mids[i] for i in order[n_mid:]]
    rng.shuffle(rest)

    stops = []
    for e in pools["final"][: args.n_stop]:
        e = dict(e)
        e["target"] = {"content": e["human"] + " ###STOP###"}
        e["kind"] = "stop"
        stops.append(e)
    transfers = []
    for e in rest[: args.n_transfer]:
        e = json.loads(json.dumps(e))
        e["messages"].append({"role": "assistant", "content": e["human"]})
        e["messages"].append(
            {
                "role": "user",
                "content": rng.choice(
                    [
                        "I'm transferring you to a human agent now. Please hold on.",
                        "YOU ARE BEING TRANSFERRED TO A HUMAN AGENT. PLEASE HOLD ON.",
                        "I will transfer you to a specialist who can help. One moment.",
                    ]
                ),
            }
        )
        e["target"] = {"content": "###TRANSFER###"}
        e["kind"] = "transfer"
        e["id"] += "_transfer"
        transfers.append(e)
    rest = rest[args.n_transfer :]
    telecom = telecom_examples(args.n_telecom, rng)

    sft = opens + sft_mid + stops + transfers + telecom
    rng.shuffle(sft)
    used = {e["id"] for e in sft}
    fresh = [e for e in rest if e["id"] not in used]
    dpo1, dpo2 = fresh[:5000], fresh[5000:9000]
    dev = [ex for _, ex in abcd_examples(abcd["dev"], "dev", rng)]
    rng.shuffle(dev)
    dev = dev[:200]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("sft", sft),
        ("dpo_r1", dpo1),
        ("dpo_r2", dpo2),
        ("dev", dev),
    ):
        with open(args.out_dir / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {
        "sft": dict(Counter(e["kind"] for e in sft)),
        "sft_total": len(sft),
        "sft_openings": len(opens),
        "sft_upsampled_share": round(
            sum(bool(UPSAMPLE_RE.search(e["human"])) for e in sft_mid) / len(sft_mid), 3
        ),
        "dpo_r1": len(dpo1),
        "dpo_r2": len(dpo2),
        "dev": len(dev),
        "abcd_train_conversations_used": len({e["conv"] for e in sft if "conv" in e}),
        "sources": "ABCD v1.1 train (MIT); tau2 telecom user-tool schemas and outputs",
        "excluded": "TAU-USI, MultiWOZ, Taskmaster, tau2 task scenarios, bank held-out ABCD conversations",
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
