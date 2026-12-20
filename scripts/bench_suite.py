#!/usr/bin/env python3
"""Comprehensive benchmark & correctness suite for Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2."""
import argparse
import concurrent.futures
import json
import os
import re
import sys
import time
import urllib.request
import uuid

BASE_URL = "http://127.0.0.1:8888"
MODEL = "Muse-Glimmer-1.5"
LOG_PATH = "/home/zurih/models/Muse-Glimmer-1.5/logs/tensorfold.log"

PROSE_PROMPTS = [
    ("essay_lighthouses", 101,
     "Write a vivid, thoughtful essay about how coastal lighthouses shaped maritime navigation and human solitude across the nineteenth century."),
    ("story_clockmaker", 202,
     "Write a short literary story about an aging clockmaker in Prague who discovers a small mechanical bird hidden inside a cathedral pendulum."),
    ("analysis_cities", 303,
     "Explain how public transit, walkable neighborhoods, and mixed-use zoning interact to influence urban resilience and daily life."),
    ("history_printing", 404,
     "Describe the cultural and scientific ripple effects of movable-type printing across Europe during the first century after Gutenberg."),
    ("science_oceans", 505,
     "Explain how deep-ocean thermohaline circulation redistributes heat across the planet and why scientists monitor North Atlantic salinity."),
]


def post_chat(payload, timeout=600):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    elapsed = time.perf_counter() - t0
    return json.loads(raw), elapsed


def post_chat_stream(payload, timeout=300):
    payload = dict(payload)
    payload["stream"] = True
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    t_first = None
    chunks = 0
    cid = None
    text_parts = []
    reason_parts = []
    finish = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if cid is None:
                cid = obj.get("id")
            if t_first is None:
                t_first = time.perf_counter() - t0
            chunks += 1
            ch = (obj.get("choices") or [{}])[0]
            delta = ch.get("delta") or {}
            if delta.get("content"):
                text_parts.append(delta["content"])
            if delta.get("reasoning_content"):
                reason_parts.append(delta["reasoning_content"])
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
    elapsed = time.perf_counter() - t0
    return {
        "id": cid,
        "elapsed": elapsed,
        "ttft_client": t_first or elapsed,
        "chunks": chunks,
        "content": "".join(text_parts),
        "reasoning": "".join(reason_parts),
        "finish_reason": finish,
    }


def parse_log_entries():
    entries = {}
    if not os.path.exists(LOG_PATH):
        return entries
    pat = re.compile(
        r"\[tensorfold\] done (\S+) prompt=(\d+) cached=(\d+).*?tokens=(\d+).*?finish=(\S+) "
        r"rounds=(\d+) accepted=(\d+)/(\d+) ttft=([\d.]+) decode=([\d.]+) elapsed=([\d.]+) "
        r"queued=([\d.]+) tok/s=([\d.]+)"
    )
    with open(LOG_PATH, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = pat.search(line)
            if m:
                cid = m.group(1)
                accepted = int(m.group(7))
                drafted = int(m.group(8))
                rounds = int(m.group(6))
                tokens = int(m.group(4))
                entries[cid] = {
                    "id": cid,
                    "prompt": int(m.group(2)),
                    "cached": int(m.group(3)),
                    "tokens": tokens,
                    "finish": m.group(5),
                    "rounds": rounds,
                    "accepted": accepted,
                    "drafted": drafted,
                    "acc_pct": (100.0 * accepted / drafted) if drafted > 0 else 0.0,
                    "tok_per_round": (tokens / rounds) if rounds > 0 else 0.0,
                    "acc_per_round": (accepted / rounds) if rounds > 0 else 0.0,
                    "ttft": float(m.group(9)),
                    "decode_s": float(m.group(10)),
                    "elapsed": float(m.group(11)),
                    "queued": float(m.group(12)),
                    "tok_s": float(m.group(13)),
                }
    return entries


def wait_log_entry(cid, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        e = parse_log_entries().get(cid)
        if e:
            return e
        time.sleep(0.1)
    return None


def make_filler_text(target_tokens, nonce, needle=None):
    # ~13 tokens per sentence; vary words slightly per paragraph so compression/repetition is realistic prose
    topics = [
        "Oceanographic buoys deployed across the subpolar gyre recorded gradual salinity shifts throughout the autumn survey.",
        "Archival ledgers from nineteenth-century harbor masters document timber shipments, barometric readings, and coastal fog intervals.",
        "Geologists studying basaltic plateaus mapped layered mineral veins exposed along steep canyon walls after spring snowmelt.",
        "Astronomers calibrating wide-field spectrographs compared faint absorption lines across distant globular star clusters.",
        "Botanists cataloging alpine meadows noted earlier flowering schedules among perennial sedges near retreating glacial moraines.",
        "Structural engineers inspecting suspension bridge cables measured thermal expansion across steel deck joints at dawn.",
        "Historians translating medieval portolan charts traced evolving compass rose conventions around the Mediterranean basin.",
        "Acoustic researchers monitoring deep trenches logged low-frequency whale migrations and distant submarine landslide echoes.",
    ]
    lines = [f"[Session {nonce}] Read the following technical field notes carefully.\n"]
    # Roughly ~27 tokens per line
    n_lines = max(10, int(target_tokens / 27))
    needle_at = n_lines // 2
    for i in range(n_lines):
        if needle and i == needle_at:
            lines.append(f"Note {i:04d}: The verified recovery beacon code is {needle}. Record it verbatim.\n")
        else:
            lines.append(f"Note {i:04d} ({nonce[:6]}): {topics[i % len(topics)]}\n")
    return "".join(lines)


def run_c1_prose(max_tokens=512):
    print(f"\n=== 1. C=1 Non-Greedy Prose (T=1.0, top_k=64, top_p=0.95, thinking=on, max_tokens={max_tokens}) ===")
    results = []
    for name, seed, prompt in PROSE_PROMPTS:
        nonce = uuid.uuid4().hex[:8]
        payload = {
            "model": MODEL,
            "messages": [{"role": "user", "content": f"[ref:{nonce}] {prompt}"}],
            "temperature": 1.0,
            "top_k": 64,
            "top_p": 0.95,
            "seed": seed,
            "max_tokens": max_tokens,
        }
        resp, _ = post_chat(payload)
        cid = resp["id"]
        st = wait_log_entry(cid)
        ch = resp["choices"][0]["message"]
        has_think = bool(ch.get("reasoning_content"))
        has_text = bool(ch.get("content"))
        results.append((name, seed, st, has_think, has_text))
        print(
            f"  {name:18s} seed={seed}: {st['tok_s']:5.2f} tok/s | ttft={st['ttft']:.3f}s | "
            f"toks={st['tokens']:3d} rounds={st['rounds']:3d} ({st['tok_per_round']:.2f} tok/rnd) | "
            f"acc={st['accepted']}/{st['drafted']} ({st['acc_pct']:5.1f}%) | think={has_think} text={has_text}"
        )
    avg_tok_s = sum(r[2]["tok_s"] for r in results) / len(results)
    tot_toks = sum(r[2]["tokens"] for r in results)
    tot_dec = sum(r[2]["decode_s"] for r in results)
    tot_rnd = sum(r[2]["rounds"] for r in results)
    tot_acc = sum(r[2]["accepted"] for r in results)
    tot_drf = sum(r[2]["drafted"] for r in results)
    avg_ttft = sum(r[2]["ttft"] for r in results) / len(results)
    print(
        f"  --> MEAN C=1 PROSE: {avg_tok_s:.2f} tok/s (weighted {tot_toks/tot_dec:.2f} tok/s) | "
        f"avg_ttft={avg_ttft:.3f}s | {tot_toks/tot_rnd:.2f} tok/rnd | "
        f"acc={tot_acc}/{tot_drf} ({100.0*tot_acc/max(1,tot_drf):.1f}%)"
    )
    return {
        "mean_tok_s": avg_tok_s,
        "weighted_tok_s": tot_toks / tot_dec,
        "avg_ttft": avg_ttft,
        "tok_per_round": tot_toks / tot_rnd,
        "accepted": tot_acc,
        "drafted": tot_drf,
        "acc_pct": 100.0 * tot_acc / max(1, tot_drf),
        "rounds": tot_rnd,
        "tokens": tot_toks,
    }


def run_concurrent_prose(conc, max_tokens=512):
    print(f"\n=== 2. C={conc} Concurrent Non-Greedy Prose (T=1.0, top_k=64, top_p=0.95, thinking=on, max_tokens={max_tokens}) ===")
    items = PROSE_PROMPTS[:conc]
    nonce_base = uuid.uuid4().hex[:6]

    def worker(idx):
        name, seed, prompt = items[idx]
        payload = {
            "model": MODEL,
            "messages": [{"role": "user", "content": f"[batch:{nonce_base}-{idx}] {prompt}"}],
            "temperature": 1.0,
            "top_k": 64,
            "top_p": 0.95,
            "seed": seed + 1000 * conc,
            "max_tokens": max_tokens,
        }
        resp, wall = post_chat(payload)
        return name, resp["id"], wall

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
        futs = [ex.submit(worker, i) for i in range(conc)]
        outs = [f.result() for f in futs]
    wall_total = time.perf_counter() - t0
    stats = []
    for name, cid, wall in outs:
        st = wait_log_entry(cid)
        stats.append((name, st, wall))
        print(
            f"  {name:18s}: {st['tok_s']:5.2f} tok/s | ttft={st['ttft']:.3f}s | dec={st['decode_s']:.2f}s | "
            f"toks={st['tokens']:3d} rnds={st['rounds']:3d} ({st['tok_per_round']:.2f} t/r) | "
            f"acc={st['accepted']}/{st['drafted']} ({st['acc_pct']:5.1f}%)"
        )
    tot_toks = sum(s[1]["tokens"] for s in stats)
    max_dec = max(s[1]["decode_s"] for s in stats)
    avg_stream = sum(s[1]["tok_s"] for s in stats) / len(stats)
    tot_acc = sum(s[1]["accepted"] for s in stats)
    tot_drf = sum(s[1]["drafted"] for s in stats)
    tot_rnd = sum(s[1]["rounds"] for s in stats)
    print(
        f"  --> C={conc} SUMMARY: agg_wall={tot_toks/wall_total:.2f} tok/s | agg_decode={tot_toks/max_dec:.2f} tok/s | "
        f"mean_stream={avg_stream:.2f} tok/s | {tot_toks/tot_rnd:.2f} tok/rnd | "
        f"acc={tot_acc}/{tot_drf} ({100.0*tot_acc/max(1,tot_drf):.1f}%)"
    )
    return {
        "c": conc,
        "agg_wall_tok_s": tot_toks / wall_total,
        "agg_decode_tok_s": tot_toks / max_dec,
        "mean_stream_tok_s": avg_stream,
        "tok_per_round": tot_toks / tot_rnd,
        "accepted": tot_acc,
        "drafted": tot_drf,
        "acc_pct": 100.0 * tot_acc / max(1, tot_drf),
    }


def run_prefill_and_long_ctx():
    print("\n=== 3. Prefill (Uncached 2K, 8K, 16K) & Long-Context Prose (8K, T=1.0, thinking=on) ===")
    prefill_res = {}
    for label, target_toks, gen_toks, temp in [
        ("2K_prefill", 2000, 16, 0.0),
        ("8K_prefill_prose", 8000, 256, 1.0),
        ("16K_prefill", 16000, 16, 0.0),
    ]:
        nonce = uuid.uuid4().hex[:10]
        body = make_filler_text(target_toks, nonce)
        if temp > 0:
            q = "Based on the themes in these field notes, write a thoughtful short essay connecting oceanic, geological, and historical observation."
        else:
            q = "Reply with only the word OK."
        payload = {
            "model": MODEL,
            "messages": [{"role": "user", "content": body + "\n" + q}],
            "temperature": temp,
            "max_tokens": gen_toks,
        }
        if temp > 0:
            payload["top_k"] = 64
            payload["top_p"] = 0.95
            payload["seed"] = 808
        resp, _ = post_chat(payload)
        st = wait_log_entry(resp["id"])
        uncached = st["prompt"] - st["cached"]
        pf_tps = uncached / st["ttft"] if st["ttft"] > 0 else 0.0
        prefill_res[label] = {
            "prompt": st["prompt"],
            "cached": st["cached"],
            "uncached": uncached,
            "ttft": st["ttft"],
            "prefill_tok_s": pf_tps,
            "decode_tok_s": st["tok_s"],
            "tokens": st["tokens"],
            "rounds": st["rounds"],
            "accepted": st["accepted"],
            "drafted": st["drafted"],
            "acc_pct": st["acc_pct"],
            "tok_per_round": st["tok_per_round"],
        }
        print(
            f"  {label:18s}: prompt={st['prompt']:5d} (cached={st['cached']}) | ttft={st['ttft']:6.3f}s | "
            f"prefill={pf_tps:7.1f} tok/s | decode={st['tok_s']:5.2f} tok/s ({st['tokens']} tok, "
            f"rnds={st['rounds']}, acc={st['accepted']}/{st['drafted']} {st['acc_pct']:.1f}%)"
        )
    return prefill_res


def run_sanity_checks():
    print("\n=== 4. Correctness & Sanity Checks (Greedy Math, Tool Calling, SSE, 7K Needle) ===")
    out = {}
    # 1. Greedy math
    nonce = uuid.uuid4().hex[:6]
    resp, _ = post_chat({
        "model": MODEL,
        "messages": [{"role": "user", "content": f"How many prime numbers are strictly less than 100? Give the final integer answer clearly. (id:{nonce})"}],
        "temperature": 0.0,
        "reasoning_effort": "low",
        "max_tokens": 512,
    })
    st = wait_log_entry(resp["id"])
    txt = resp["choices"][0]["message"].get("content", "")
    ok_math = "25" in txt
    out["math"] = {"ok": ok_math, "tok_s": st["tok_s"], "acc_pct": st["acc_pct"], "accepted": st["accepted"], "drafted": st["drafted"]}
    print(f"  math (primes<100)  : ok={ok_math} | {st['tok_s']:.2f} tok/s | acc={st['accepted']}/{st['drafted']} ({st['acc_pct']:.1f}%) | ans={txt.strip()[:60]!r}")

    # 2. Tool calling
    resp, _ = post_chat({
        "model": MODEL,
        "messages": [{"role": "user", "content": "What is the current weather in Tokyo? Use the get_weather tool."}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"location": {"type": "string"}},
                    "required": ["location"],
                },
            },
        }],
        "temperature": 0.0,
        "reasoning_effort": "low",
        "max_tokens": 512,
    })
    st = wait_log_entry(resp["id"])
    ch = resp["choices"][0]
    ok_tool = ch.get("finish_reason") == "tool_calls" and bool(ch["message"].get("tool_calls"))
    out["tool"] = {"ok": ok_tool, "tok_s": st["tok_s"], "acc_pct": st["acc_pct"]}
    print(f"  tool (get_weather) : ok={ok_tool} | finish={ch.get('finish_reason')} | {st['tok_s']:.2f} tok/s | acc={st['accepted']}/{st['drafted']} ({st['acc_pct']:.1f}%)")

    # 3. Streaming SSE
    sse = post_chat_stream({
        "model": MODEL,
        "messages": [{"role": "user", "content": "List the four seasons in one short sentence."}],
        "temperature": 0.0,
        "reasoning_effort": "low",
        "max_tokens": 512,
    })
    st = wait_log_entry(sse["id"])
    ok_sse = sse["chunks"] > 3 and bool(sse["content"].strip())
    out["sse"] = {"ok": ok_sse, "tok_s": st["tok_s"], "chunks": sse["chunks"], "acc_pct": st["acc_pct"]}
    print(f"  streaming SSE      : ok={ok_sse} | chunks={sse['chunks']} | {st['tok_s']:.2f} tok/s | acc={st['accepted']}/{st['drafted']} ({st['acc_pct']:.1f}%)")

    # 4. 7K Needle retrieval
    nonce = uuid.uuid4().hex[:10]
    body = make_filler_text(7200, nonce, needle="GLIMMER-7492-ALPHA")
    resp, _ = post_chat({
        "model": MODEL,
        "messages": [{"role": "user", "content": body + "\nWhat is the exact verified recovery beacon code mentioned in the notes? Reply with the exact code."}],
        "temperature": 0.0,
        "reasoning_effort": "low",
        "max_tokens": 512,
    })
    st = wait_log_entry(resp["id"])
    txt = resp["choices"][0]["message"].get("content", "")
    ok_needle = "GLIMMER-7492-ALPHA" in txt
    uncached = st["prompt"] - st["cached"]
    out["needle"] = {"ok": ok_needle, "prompt": st["prompt"], "prefill_tok_s": uncached / st["ttft"], "decode_tok_s": st["tok_s"], "acc_pct": st["acc_pct"]}
    print(f"  7K needle          : ok={ok_needle} | prompt={st['prompt']} | prefill={uncached/st['ttft']:.1f} tok/s | decode={st['tok_s']:.2f} tok/s | acc={st['accepted']}/{st['drafted']} ({st['acc_pct']:.1f}%)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["all", "c1", "conc", "prefill", "sanity"], default="all")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    report = {}
    if args.only in ("all", "c1"):
        report["c1_prose"] = run_c1_prose(512)
    if args.only in ("all", "conc"):
        report["c2_prose"] = run_concurrent_prose(2, 512)
        report["c4_prose"] = run_concurrent_prose(4, 512)
    if args.only in ("all", "prefill"):
        report["prefill_long"] = run_prefill_and_long_ctx()
    if args.only in ("all", "sanity"):
        report["sanity"] = run_sanity_checks()
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nSaved JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
