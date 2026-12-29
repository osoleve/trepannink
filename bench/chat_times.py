"""Exploratory warm loopback comparison. Run only on dedicated synthetic traffic."""
from argparse import ArgumentParser
import hashlib
from http.client import HTTPConnection
import json
from statistics import median
import time


def query(port, text, limit):
    body = json.dumps(dict(
        model="inkling-2-mini", messages=[dict(role="user", content=text)],
        max_tokens=limit, temperature=0, seed=77, reasoning_effort="none"))
    conn = HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        start = time.perf_counter()
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        raw = response.read()
        elapsed = time.perf_counter()-start
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}")
    finally:
        conn.close()
    data = json.loads(raw)
    choice, = data["choices"]
    usage = data["usage"]
    details = usage.get("prompt_tokens_details") or {}
    content = choice["message"].get("content") or ""
    return dict(prompt=usage["prompt_tokens"], cached=details.get("cached_tokens"),
                count=usage["completion_tokens"], finish=choice["finish_reason"],
                visible_chars=len(content), visible_sha256=hashlib.sha256(content.encode()).hexdigest(), seconds=elapsed)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=int, required=True)
    p.add_argument("--candidate", type=int, required=True)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--answers", action="store_true", help="allow short questions to finish")
    args = p.parse_args()
    ports = [args.baseline, args.candidate]
    if len(set(ports)) != 2 or not 1 <= args.rounds <= 20:
        p.error("choose two local ports and 1 to 20 rounds")
    cases = [
        ("count", "Write the numbers from 1 to 40 in order, separated by commas."),
        ("story", "Tell a short story about a lighthouse keeper who finds a blue feather."),
        ("code", "Write a Python function that groups a list of words by their first letter."),
    ]
    if args.answers:
        cases = [
            ("banana", "What color is a ripe banana? One word."),
            ("arithmetic", "What is two plus two? Reply with just the number."),
            ("spelling", "Spell the word cat backwards. Answer with just the word."),
        ]
    for name, text in cases:
        times = [[], []]
        for trial in range(args.rounds+1):
            for arm in ((0, 1) if trial % 2 == 0 else (1, 0)):
                result = query(ports[arm], text, 256 if args.answers else 64)
                print(json.dumps(dict(case=name, trial=trial, arm=arm, **result)), flush=True)
                if trial:
                    times[arm].append(result["seconds"])
        print(json.dumps(dict(case=name, median_seconds=list(map(median, times)))), flush=True)


if __name__ == "__main__":
    main()
