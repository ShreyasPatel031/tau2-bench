"""Build `data/calibration_3domain/`: ~15k permissive human turns, 0% TAU-USI.

Roadmap Step 0.1. One bank covering the three tau2 domains:

  airline : Taskmaster-2 flights (CC-BY-4.0) + MultiWOZ 2.2 train-booking (MIT)
  retail  : ABCD v1.1 train (MIT)
  telecom : RealUserSim technology/IT turns (ODC-BY) + SGD messaging / media /
            services dialogues (CC-BY-SA-4.0)

Each row is one (agent turn -> real user reply) with the conversation id (for
conversation-persistent personas), a scenario string reconstructed from the
corpus annotations (so a simulator can be run on the same context), surface
style features, and LLM labels `(agent_act, user_behavior)`.

Conversations are split by md5(conv_id): 90% `train` (donor bank, steering
vectors, detector training) and 10% `heldout` (secondary ruler: 200 turns per
domain are sampled from it).

Caveat recorded per row in `source`: SGD user turns are crowd paraphrases of
machine-generated outlines, not spontaneous chat; down-weight or drop by source.

Usage:
  UV_FROZEN=1 uv run python -m experiments.user_fidelity.build_calibration_3domain \
      --corpora /path/corpora --human-dir /path/external_human
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "data" / "calibration_3domain"
SGD_TELECOM = (
    "Messaging",
    "Media",
    "Music",
    "Services",
    "Alarm",
    "Calendar",
    "Payment",
    "Banks",
)


def clean(t: str) -> str:
    return re.sub(r"\s+", " ", t or "").strip()


def split_of(conv_id: str) -> str:
    return (
        "heldout"
        if int(hashlib.md5(conv_id.encode()).hexdigest(), 16) % 10 == 0
        else "train"
    )


def merge(turns: list[tuple[str, str]]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for role, text in turns:
        text = clean(text)
        if not text:
            continue
        if out and out[-1][0] == role:
            out[-1] = (role, out[-1][1] + " " + text)
        else:
            out.append((role, text))
    return out


def rows_from(conv_id, domain, source, lic, scenario, turns, per_conv, rng):
    turns = merge(turns)
    users = [t for r, t in turns if r == "user"]
    persona = {
        "n_turns": len(users),
        "starts_upper": round(
            sum(u[:1].isupper() for u in users) / max(1, len(users)), 2
        ),
        "ends_punct": round(
            sum(u.rstrip()[-1:] in ".!?" for u in users) / max(1, len(users)), 2
        ),
        "cap_I": round(
            sum(bool(re.search(r"\bI\b", u)) for u in users)
            / max(1, sum(bool(re.search(r"\b[iI]\b", u)) for u in users)),
            2,
        ),
        "polite": round(
            sum(
                bool(re.search(r"thank|please|sorry|appreciate", u.lower()))
                for u in users
            )
            / max(1, len(users)),
            2,
        ),
        "median_words": sorted(len(u.split()) for u in users)[len(users) // 2]
        if users
        else 0,
    }
    cands = []
    n_user = 0
    for i, (role, text) in enumerate(turns):
        if role != "user":
            continue
        if i > 0 and turns[i - 1][0] == "agent":
            cands.append(
                {
                    "id": f"{source}_{conv_id}_u{n_user}",
                    "conv_id": f"{source}_{conv_id}",
                    "domain": domain,
                    "source": source,
                    "license": lic,
                    "split": split_of(f"{source}_{conv_id}"),
                    "scenario": scenario[:1500],
                    "history": [
                        {"role": r, "content": t[:600]}
                        for r, t in turns[max(0, i - 8) : i]
                    ],
                    "agent": turns[i - 1][1][:800],
                    "human": text[:600],
                    "user_turn_index": n_user,
                    "persona": persona,
                }
            )
        n_user += 1
    return rng.sample(cands, min(per_conv, len(cands)))


def load_tm2(path: Path, rng, per_conv=3):
    rows = []
    for d in json.load(open(path)):
        slots = {}
        turns = []
        for u in d["utterances"]:
            role = "user" if u["speaker"] == "USER" else "agent"
            turns.append((role, u["text"]))
            if role == "user":
                for seg in u.get("segments", []):
                    for a in seg.get("annotations", []):
                        slots.setdefault(a["name"].split(".")[-1], seg["text"])
        scen = "You want to book a flight. Details you have in mind: " + "; ".join(
            f"{k}: {v}" for k, v in list(slots.items())[:14]
        )
        rows += rows_from(
            d["conversation_id"],
            "airline",
            "taskmaster2_flights",
            "CC-BY-4.0",
            scen,
            turns,
            per_conv,
            rng,
        )
    return rows


def load_mwoz(pattern: str, rng, per_conv=2):
    rows = []
    for f in sorted(glob.glob(pattern)):
        try:
            data = json.load(open(f))
        except json.JSONDecodeError:
            continue
        for d in data:
            if "train" not in d["services"]:
                continue
            slots = {}
            turns = []
            for t in d["turns"]:
                role = "user" if t["speaker"] == "USER" else "agent"
                turns.append((role, t["utterance"]))
                if role == "user":
                    for fr in t.get("frames", []):
                        for k, v in (
                            fr.get("state", {}).get("slot_values") or {}
                        ).items():
                            slots[k] = v[0] if v else ""
            scen = "You are arranging travel. Details you have in mind: " + "; ".join(
                f"{k}: {v}" for k, v in list(slots.items())[:14]
            )
            rows += rows_from(
                d["dialogue_id"],
                "airline",
                "multiwoz22_train",
                "MIT",
                scen,
                turns,
                per_conv,
                rng,
            )
    return rows


def load_abcd(path: Path, rng, per_conv=1):
    from experiments.user_fidelity.build_exhaustive_dataset import _format_abcd_scenario

    rows = []
    for d in json.load(open(path))["train"]:
        turns = [
            ("user" if s == "customer" else "agent", t)
            for s, t in d.get("original", [])
            if s != "action"
        ]
        rows += rows_from(
            str(d["convo_id"]),
            "retail",
            "abcd_train",
            "MIT",
            _format_abcd_scenario(d.get("scenario") or {}),
            turns,
            per_conv,
            rng,
        )
    return rows


def load_sgd(pattern: str, rng, per_conv=2):
    rows = []
    for f in sorted(glob.glob(pattern)):
        try:
            data = json.load(open(f))
        except json.JSONDecodeError:
            continue
        for d in data:
            if not any(s.split("_")[0] in SGD_TELECOM for s in d["services"]):
                continue
            slots = {}
            turns = []
            for t in d["turns"]:
                role = "user" if t["speaker"] == "USER" else "agent"
                turns.append((role, t["utterance"]))
                if role == "user":
                    for fr in t.get("frames", []):
                        for k, v in (
                            fr.get("state", {}).get("slot_values") or {}
                        ).items():
                            slots[k] = v[0] if v else ""
            scen = (
                f"You are using an assistant for: {', '.join(d['services'])}. Details you have in mind: "
                + "; ".join(f"{k}: {v}" for k, v in list(slots.items())[:14])
            )
            rows += rows_from(
                d["dialogue_id"],
                "telecom",
                "sgd_services",
                "CC-BY-SA-4.0",
                scen,
                turns,
                per_conv,
                rng,
            )
    return rows


def load_rus(path: Path, rng, per_conv=6):
    rows = []
    for line in open(path):
        if not line.strip():
            continue
        r = json.loads(line)
        turns = [
            ("user" if m.get("role") == "user" else "agent", m.get("content") or "")
            for m in r.get("original_messages") or []
        ]
        scen = f"User goal: {r.get('user_goal') or r.get('problem_desc') or r.get('task_description', '')}"
        rows += rows_from(
            str(r.get("test_id")),
            "telecom",
            "realusersim_technology_it",
            "ODC-BY",
            scen,
            turns,
            per_conv,
            rng,
        )
    return rows


def surface(t: str) -> dict:
    w = t.split()
    return {
        "words": len(w),
        "starts_upper": t[:1].isupper(),
        "ends_punct": t.rstrip()[-1:] in ".!?",
        "upper_ratio": round(sum(c.isupper() for c in t) / max(1, len(t)), 4),
        "has_I": bool(re.search(r"\bI\b", t)),
        "has_i": bool(re.search(r"(?<![\w@.])i\b(?=[ '’])", t)),
        "has_q": "?" in t,
        "polite": bool(re.search(r"thank|please|sorry|appreciate", t.lower())),
    }


def word_bin(n: int) -> str:
    return next(
        b
        for lim, b in (
            (1, "1"),
            (3, "2-3"),
            (7, "4-7"),
            (15, "8-15"),
            (30, "16-30"),
            (10**9, "31+"),
        )
        if n <= lim
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpora", type=Path, required=True)
    ap.add_argument("--human-dir", type=Path, required=True)
    ap.add_argument("--targets", default="airline=5000,retail=6000,telecom=4000")
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--no-label", action="store_true")
    ap.add_argument(
        "--extra-out",
        type=Path,
        default=None,
        help="write extra contexts NOT in the bank (detector training) and exit",
    )
    ap.add_argument("--extra-per-domain", type=int, default=2000)
    args = ap.parse_args()
    rng = random.Random(17)
    pools = {
        "airline": load_tm2(args.corpora / "tm2" / "flights.json", rng)
        + load_mwoz(str(args.corpora / "mwoz" / "*.json"), rng),
        "retail": load_abcd(args.human_dir / "abcd" / "abcd_v1.1.json", rng),
        "telecom": load_rus(
            args.human_dir
            / "realusersim"
            / "evaluation"
            / "test_sets"
            / "technology_it.jsonl",
            rng,
        )
        + load_sgd(str(args.corpora / "sgd" / "*.json"), rng),
    }
    targets = dict(kv.split("=") for kv in args.targets.split(","))
    rows = []
    extras: list[dict] = []
    for dom, pool in pools.items():
        rng.shuffle(pool)
        # keep every RealUserSim turn (few, most natural), fill the rest
        keep = [r for r in pool if r["source"].startswith("realusersim")]
        rest = [r for r in pool if not r["source"].startswith("realusersim")]
        rows += (keep + rest)[: int(targets[dom])]
        if args.extra_out is not None:
            extra_rows = (keep + rest)[int(targets[dom]) :]
            extra_rows = [r for r in extra_rows if r["split"] == "train"]
            extras.extend(extra_rows[: args.extra_per_domain])
    if args.extra_out is not None:
        args.extra_out.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in extras) + "\n"
        )
        print({d: sum(r["domain"] == d for r in extras) for d in pools})
        return
    for r in rows:
        r["style"] = surface(r["human"])
        r["word_bin"] = word_bin(r["style"]["words"])

    if not args.no_label:
        from experiments.user_fidelity import vertex_simple as vs
        from experiments.user_fidelity.run_v7_behavior import label_pair

        with ThreadPoolExecutor(args.workers) as pool:
            labs = list(pool.map(lambda r: label_pair(r["agent"], r["human"]), rows))
        for r, (act, beh) in zip(rows, labs):
            r["agent_act"], r["behavior"] = act, beh
        print(f"[label] spend=${vs.spend_usd():.2f}")

    OUT.mkdir(parents=True, exist_ok=True)
    import gzip

    with gzip.open(OUT / "bank.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats: dict = defaultdict(Counter)
    for r in rows:
        stats[r["domain"]][r["source"]] += 1
        stats[r["domain"] + ":split"][r["split"]] += 1
        if "behavior" in r:
            stats[r["domain"] + ":behavior"][r["behavior"]] += 1
            stats[r["domain"] + ":agent_act"][r["agent_act"]] += 1
    summary = {k: dict(v) for k, v in stats.items()}
    summary["n_rows"] = len(rows)
    summary["n_conversations"] = len({r["conv_id"] for r in rows})
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary)[:1500])


if __name__ == "__main__":
    main()
