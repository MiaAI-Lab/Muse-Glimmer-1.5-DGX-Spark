#!/usr/bin/env python3
"""SHA-256 weight & tokenizer integrity manifest tool for Muse-Glimmer-1.5 on DGX Spark.

Adapted from MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/scripts/weights-integrity.py.

Modes:
  --generate   Hash target checkpoint (DERISKED=0 or DERISKED=1) and DFlash-2 drafter files
               and write a canonical JSON manifest.
  --verify     Verify local checkpoints against the saved JSON manifest.
                 --mode fast  : size + sampled head/mid/tail 1 MiB SHA-256 + full config/tokenizer/index
                 --mode full  : full-file SHA-256 scrub of every safetensors byte
"""
import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def sample_sha256(path: str, size: int) -> str:
    h = hashlib.sha256()
    chunk = 1 << 20
    with open(path, "rb") as f:
        if size <= 3 * chunk:
            h.update(f.read())
        else:
            h.update(f.read(chunk))
            f.seek(size // 2 - chunk // 2)
            h.update(f.read(chunk))
            f.seek(size - chunk)
            h.update(f.read(chunk))
    return h.hexdigest()


def full_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def resolve_paths(root: Path = ROOT) -> dict:
    cmd = (
        "set -e; source ./scripts/config.sh; "
        'printf "%s\\n%s\\n%s\\n%s\\n%s\\n" "$DERISKED" "$MODEL_DIR" "$DRAFTER_DIR" "$DRAFTS" "$STATE_DIR"'
    )
    r = subprocess.run(["bash", "-c", cmd], cwd=str(root), capture_output=True, text=True, check=True)
    lines = r.stdout.splitlines()
    return {
        "derisked": lines[0] if len(lines) > 0 else "0",
        "model_dir": lines[1] if len(lines) > 1 else "",
        "drafter_dir": lines[2] if len(lines) > 2 else "",
        "drafts": lines[3] if len(lines) > 3 else "1",
        "state_dir": lines[4] if len(lines) > 4 else "",
    }


def scan_dir(prefix: str, directory: str, mode: str) -> dict:
    files = []
    for name in ("config.json", "processor_config.json", "tokenizer.json", "model.safetensors.index.json"):
        p = os.path.join(directory, name)
        if os.path.exists(p):
            files.append((f"{prefix}/{name}", p, True))
    for p in sorted(glob.glob(os.path.join(directory, "*.safetensors"))):
        files.append((f"{prefix}/{os.path.basename(p)}", p, False))
    artifacts = {}
    for role, path, always_full in files:
        if not os.path.exists(path):
            artifacts[role] = {"path": path, "missing": True}
            continue
        st = os.stat(path)
        rec = {"path": path, "bytes": st.st_size, "sample_sha256": sample_sha256(path, st.st_size)}
        if mode == "full" or always_full:
            rec["sha256"] = full_sha256(path)
        artifacts[role] = rec
    return artifacts


def scan_all(paths: dict, mode: str) -> dict:
    arts = scan_dir("target", os.path.expanduser(paths["model_dir"]), mode)
    if paths["drafts"] == "1" and os.path.isdir(os.path.expanduser(paths["drafter_dir"])):
        arts.update(scan_dir("drafter", os.path.expanduser(paths["drafter_dir"]), mode))
    return arts


def verify_artifacts(saved: dict, live: dict, mode: str) -> list:
    errors = []
    for role, s_art in saved.items():
        l_art = live.get(role, {})
        if l_art.get("missing") or not l_art:
            errors.append(f"{role}: MISSING")
            continue
        if l_art.get("bytes") != s_art.get("bytes"):
            errors.append(f"{role}: size mismatch {l_art.get('bytes')} != {s_art.get('bytes')}")
        if l_art.get("sample_sha256") != s_art.get("sample_sha256"):
            errors.append(f"{role}: sample_sha256 mismatch")
        if (mode == "full" or s_art.get("sha256")) and l_art.get("sha256") and s_art.get("sha256"):
            if l_art["sha256"] != s_art["sha256"]:
                errors.append(f"{role}: FULL sha256 mismatch")
    return errors


def main():
    ap = argparse.ArgumentParser(description="SHA-256 weight & tokenizer integrity tool for Muse-Glimmer-1.5")
    ap.add_argument("--generate", action="store_true", help="Generate canonical JSON integrity manifest")
    ap.add_argument("--verify", action="store_true", help="Verify checkpoints against saved JSON manifest")
    ap.add_argument("--mode", choices=("fast", "full"), default="fast")
    ap.add_argument("--manifest", default="", help="Override manifest path")
    args = ap.parse_args()

    if not args.generate and not args.verify:
        args.verify = True

    paths = resolve_paths()
    tag = "derisked" if paths["derisked"] == "1" else "default"
    manifest_path = Path(args.manifest) if args.manifest else (Path(paths["state_dir"]) / f"integrity_manifest_{tag}.json")

    if args.generate:
        t0 = time.perf_counter()
        print(f"Generating {args.mode} integrity manifest ({tag})...", flush=True)
        arts = scan_all(paths, args.mode)
        canon = json.dumps(arts, sort_keys=True, separators=(",", ":"))
        gen_id = hashlib.sha256(canon.encode()).hexdigest()
        doc = {
            "format_version": 1,
            "variant": tag,
            "mode": args.mode,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "generation_id": gen_id,
            "artifacts": arts,
        }
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(doc, indent=2) + "\n")
        tmp.replace(manifest_path)
        print(f"PASS generated {manifest_path} ({len(arts)} artifacts) in {time.perf_counter()-t0:.2f}s (generation_id={gen_id[:16]})")
        return

    if not manifest_path.exists():
        print(f"FAIL missing manifest {manifest_path} (run with --generate first)", file=sys.stderr)
        sys.exit(1)

    saved = json.loads(manifest_path.read_text())
    t0 = time.perf_counter()
    live = scan_all(paths, args.mode)
    errors = verify_artifacts(saved["artifacts"], live, args.mode)
    dt = time.perf_counter() - t0
    if errors:
        print(f"FAIL integrity verification ({args.mode}, {dt:.2f}s):", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        sys.exit(1)
    print(f"PASS integrity verification ({tag}, {args.mode}, {dt:.2f}s) generation_id={saved['generation_id'][:16]}")


if __name__ == "__main__":
    main()
