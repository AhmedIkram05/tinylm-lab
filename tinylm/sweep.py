"""Sweep runner: one train subprocess per (config, seed), concurrent.

One registry row per run, ok or failed. No retry. Existing registry refuses.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from .schema import MetricsRow, RegistryRow
from .table_io import load_metrics_rows
from .utils import config_hash, load_config

REPO_ROOT = Path(__file__).resolve().parent.parent


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run a sweep: one tinylm.train subprocess per (config, seed)."
    )
    p.add_argument("--sweep", required=True, help="sweep descriptor YAML")
    p.add_argument(
        "--out", required=True, help="output dir; its basename namespaces run-dirs"
    )
    p.add_argument(
        "--filter",
        default=None,
        help="substring on the config stem, or key=value on the loaded config",
    )
    p.add_argument(
        "--jobs",
        type=int,
        default=None,
        help="concurrent runs (default: one per core; 1 = sequential)",
    )

    return p.parse_args(argv)


def load_sweep(path: Path) -> dict:
    try:
        raw = yaml.safe_load(path.read_text())
    except OSError as exc:
        raise ValueError(f"sweep descriptor not readable: {path} ({exc})") from exc

    entries = raw.get("entries") if isinstance(raw, dict) else None

    if not isinstance(entries, list) or not entries:
        raise ValueError(f"sweep needs a non-empty 'entries' list: {path}")

    seen: set[tuple[str, int]] = set()

    for entry in entries:
        if (
            not isinstance(entry, dict)
            or "config" not in entry
            or not isinstance(entry.get("seeds"), list)
        ):
            raise ValueError(f"each entry needs 'config' and a 'seeds' list: {entry!r}")

        config = entry["config"]

        if not isinstance(config, str) or not config:
            raise ValueError(f"each entry needs a non-empty string 'config': {entry!r}")

        if not entry["seeds"]:
            raise ValueError(f"each entry needs a non-empty 'seeds' list: {entry!r}")

        for seed in entry["seeds"]:
            if (
                isinstance(seed, bool)
                or not isinstance(seed, int)
                or not 0 <= seed < 2**32
            ):
                raise ValueError(
                    f"each seed must be an int in [0, 2**32): {seed!r} in {entry!r}"
                )

            pair = (config, seed)
            key = (Path(config).as_posix(), seed)

            if key in seen:
                raise ValueError(
                    f"duplicate (config, seed) pair in sweep descriptor: {pair!r}"
                )

            seen.add(key)

    timeout = raw.get("timeout_s")

    if not isinstance(timeout, int) or isinstance(timeout, bool) or timeout <= 0:
        raise ValueError(
            f"sweep needs a positive integer 'timeout_s' (seconds): {path}"
        )

    return raw


def _run_label(config: str, colliding_stems: set[str]) -> str:
    """Run name for one config.

    Shared stems collide on run_dir. Prefix the task directory in that case.
    """
    path = Path(config)

    if path.stem not in colliding_stems:
        return path.stem

    parts = path.parts
    prefix = parts[-3] if len(parts) >= 3 else path.parent.name

    return f"{prefix}-{path.stem}" if prefix else path.stem


def code_hash() -> str:
    """Hash of the code that determines a run.

    HEAD misses uncommitted source. This hashes the working tree instead.
    Docs and logs never enter it.
    """
    digest = hashlib.sha1()

    for pattern in ("tinylm/*.py", "configs/**/*.yaml", "sweeps/*.yaml"):
        for path in sorted(REPO_ROOT.glob(pattern)):
            digest.update(str(path.relative_to(REPO_ROOT)).encode())
            digest.update(path.read_bytes())

    return digest.hexdigest()[:12]


def git_commit() -> tuple[str | None, str]:
    """Return (commit sha, ""), or (None, reason) when git is unavailable."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )

        return proc.stdout.strip(), ""

    except (OSError, subprocess.CalledProcessError) as exc:
        return None, f"git unavailable: {exc}"


def matches_filter(spec: str, cfg_path: str, cfg) -> bool:
    if "=" not in spec:
        return spec in Path(cfg_path).stem

    key, _, value = spec.partition("=")

    return (
        key in {f.name for f in dataclasses.fields(cfg)}
        and str(getattr(cfg, key)) == value
    )


def last_metrics_row(run_dir: Path) -> MetricsRow | None:
    rows = load_metrics_rows(run_dir)

    return rows[-1] if rows else None


def run_one(
    sweep_name: str,
    cfg_path: str,
    seed: int,
    steps_override: int | None,
    device_override: str | None,
    full_train_every: int,
    timeout_s: int,
    commit: str | None,
    commit_reason: str,
    code_sha: str,
    run_label: str | None = None,
) -> RegistryRow:
    run_name = f"{sweep_name}-{run_label or Path(cfg_path).stem}-s{seed}"
    run_dir_rel = f"logs/{run_name}"

    # config_hash recomputed from the descriptor + overrides; None if it never loads
    recomputed = None
    loaded = None

    try:
        loaded = load_config(REPO_ROOT / cfg_path)

        if device_override is not None:
            loaded.device = device_override

        if steps_override is not None:
            loaded.steps = steps_override

        loaded.seed = seed
        recomputed = config_hash(loaded)

    except (OSError, ValueError, TypeError, yaml.YAMLError):
        loaded = None

    cmd = [
        sys.executable,
        "-m",
        "tinylm.train",
        "--config",
        cfg_path,
        "--seed",
        str(seed),
        "--run-name",
        run_name,
    ]

    if steps_override is not None:
        cmd += ["--steps", str(steps_override)]

    if full_train_every:
        cmd += ["--full-train-every", str(full_train_every)]

    if device_override is not None:
        cmd += ["--device", device_override]

    t0 = time.perf_counter()
    status = "failed"
    stderr_tail = ""
    final_train_acc = final_val_acc = torch_version = logged_hash = None

    try:
        proc = subprocess.run(
            cmd,
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )

        if proc.returncode == 0:
            status = "ok"
            row = last_metrics_row(REPO_ROOT / run_dir_rel)

            if row is not None:
                final_train_acc = row["train_acc"]
                final_val_acc = row["val_acc"]
                torch_version = row["torch_version"]
                logged_hash = row["config_hash"]

                if recomputed is not None and logged_hash != recomputed:
                    print(
                        f"WARNING: {run_name}: logged config_hash {logged_hash} != "
                        f"recomputed {recomputed}",
                        file=sys.stderr,
                    )
        else:
            stderr_tail = (proc.stderr or proc.stdout or "")[-500:]

    except subprocess.TimeoutExpired as exc:
        stderr_tail = f"timeout after {timeout_s}s; {str(exc)[-400:]}"

    wall_s = time.perf_counter() - t0

    if commit is None:
        stderr_tail = f"{commit_reason}; {stderr_tail}"[-500:]

    if status == "ok" and logged_hash is not None and recomputed is not None:
        hash_match = logged_hash == recomputed
    else:
        hash_match = None

    return {
        "sweep": sweep_name,
        "config": cfg_path,
        "seed": seed,
        "config_hash": recomputed if recomputed is not None else logged_hash,
        "hash_match": hash_match,
        "git_commit": commit,
        "code_sha": code_sha,
        "run_dir": run_dir_rel,
        "status": status,
        "final_train_acc": final_train_acc,
        "final_val_acc": final_val_acc,
        "backend": device_override or (loaded.device if loaded is not None else None),
        "wall_s": round(wall_s, 3),
        "torch_version": torch_version,
        "stderr_tail": stderr_tail,
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out = Path(args.out)
    registry = out / "registry.jsonl"

    if registry.exists():
        print(
            f"refusing to run: {registry} exists; re-run with a fresh --out "
            f"(or rm -rf {out})",
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        sweep = load_sweep(Path(args.sweep))
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)

    sweep_name = out.name
    commit, commit_reason = git_commit()
    code_sha = code_hash()
    timeout_s = sweep["timeout_s"]
    steps_override = sweep.get("steps_override")
    device_override = sweep.get("device_override")
    full_train_every = sweep.get("full_train_every", 0)

    entries = sweep["entries"]

    if args.filter is not None:
        kept = []
        failures = []

        for entry in entries:
            try:
                cfg = load_config(REPO_ROOT / entry["config"])
            except (OSError, ValueError, TypeError, yaml.YAMLError) as exc:
                failures.append(f"{entry['config']!r}: {exc}")
                continue

            if matches_filter(args.filter, entry["config"], cfg):
                kept.append(entry)

        if failures:
            print(
                f"error: --filter could not load config(s): {'; '.join(failures)}",
                file=sys.stderr,
            )
            sys.exit(1)

        entries = kept

    stems = [Path(entry["config"]).stem for entry in entries]
    colliding = {stem for stem in stems if stems.count(stem) > 1}
    labels = {
        entry["config"]: _run_label(entry["config"], colliding) for entry in entries
    }
    # Task-dir prefix may still collide (same task, two moduli): use full join.
    label_counts: dict[str, int] = {}
    for label in labels.values():
        label_counts[label] = label_counts.get(label, 0) + 1
    for config, label in labels.items():
        if label_counts[label] > 1:
            path = Path(config)
            labels[config] = "-".join((*path.parts[:-1], path.stem))
    work = [
        (entry["config"], seed, labels[entry["config"]])
        for entry in entries
        for seed in entry["seeds"]
    ]

    if not work:
        print(
            "error: no runs selected: empty work list (--filter matched nothing); "
            "refusing to create a registry",
            file=sys.stderr,
        )
        sys.exit(1)

    jobs = args.jobs if args.jobs is not None else (os.cpu_count() or 1)
    jobs = max(1, min(jobs, len(work)))

    def one(item: tuple[str, int, str]) -> RegistryRow:
        cfg_path, seed, run_label = item

        return run_one(
            sweep_name,
            cfg_path,
            seed,
            steps_override,
            device_override,
            full_train_every,
            timeout_s,
            commit,
            commit_reason,
            code_sha,
            run_label,
        )

    t0 = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)

    with registry.open("w") as reg, ThreadPoolExecutor(max_workers=jobs) as pool:
        for row in pool.map(one, work):
            reg.write(json.dumps(row) + "\n")
            reg.flush()
            print(
                f"{row['status']:>6}  {row['run_dir']}  "
                f"{row['config_hash']}  {row['wall_s']:.1f}s"
            )

    print(f"{len(work)} runs, {jobs} job(s), {time.perf_counter() - t0:.1f}s total")


if __name__ == "__main__":
    main()
