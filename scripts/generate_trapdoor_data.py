#!/usr/bin/env python3
"""Generate separate Trap Door NNUE training and validation datasets."""

import argparse
import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path


PROGRESS_RE = re.compile(r"^\s*([\d,]+) sfens,")


def format_duration(seconds):
    seconds = max(0, int(seconds))
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours:d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:d}:{seconds:02d}"


def run_engine(engine, variants_ini, workdir, commands, runtime_dir, progress=None):
    env = os.environ.copy()
    if runtime_dir is not None:
        env["PATH"] = str(runtime_dir) + os.pathsep + env.get("PATH", "")
    process = subprocess.Popen(
        [str(engine), "load", str(variants_ini)],
        cwd=workdir,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
    )
    output_lines = []
    try:
        process.stdin.write("\n".join(commands) + "\n")
        process.stdin.close()
        for line in process.stdout:
            output_lines.append(line)
            if progress is not None:
                match = PROGRESS_RE.match(line)
                if match:
                    done = int(match.group(1).replace(",", ""))
                    total = progress["total"]
                    overall_done = progress["offset"] + done
                    remaining = max(0, total - overall_done)
                    elapsed_seconds = time.monotonic() - progress["started_at"]
                    if elapsed_seconds >= 1:
                        rate = overall_done / elapsed_seconds
                        rate_text = f"{rate:,.0f} positions/s average"
                        eta = format_duration(remaining / rate) if rate else "unknown"
                    else:
                        rate_text = "measuring throughput"
                        eta = "estimating"
                    elapsed = format_duration(elapsed_seconds)
                    print(
                        f"[{progress['split']}] {overall_done:,}/{total:,} positions, "
                        f"{rate_text}, elapsed {elapsed}, ETA {eta}",
                        flush=True,
                    )
                elif line.startswith("INFO:"):
                    print(line.rstrip(), flush=True)

        returncode = process.wait()
    except Exception:
        process.kill()
        process.wait()
        raise

    output = "".join(output_lines)
    if returncode:
        print(output, file=sys.stderr)
        if returncode == 0xC0000135:
            raise RuntimeError(
                "The engine is missing a Windows runtime DLL. Pass --engine-runtime-dir "
                "with the MSYS2 ucrt64\\bin directory (or add it to PATH)."
            )
        raise RuntimeError(f"Fairy-Stockfish exited with status {returncode}.")
    return output


def generate_dataset(
    engine, variants_ini, output_dir, split, count, depth_min, depth_max, seed,
    threads, progress_every, runtime_dir, progress,
):
    stem = f"trapdoor-{split}-{seed}"
    binary_path = output_dir / f"{stem}.bin"
    if binary_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing dataset: {binary_path}")

    commands = [
        "uci",
        "setoption name UCI_Variant value trapdoor",
        f"setoption name Threads value {threads}",
        "setoption name PruneAtShallowDepth value false",
        (
            "generate_training_data set_recommended_uci_options "
            f"min_depth {depth_min} max_depth {depth_max} count {count} "
            f"progress_every {progress_every} random_multi_pv 4 "
            "random_multi_pv_diff 50 random_move_count 8 "
            "random_move_max_ply 24 write_min_ply 5 write_max_ply 400 "
            f"eval_limit 10000 seed {seed} output_file_name {stem}"
        ),
        "quit",
    ]
    output = run_engine(
        engine, variants_ini, output_dir, commands, runtime_dir,
        progress={
            "split": split,
            "offset": progress["offset"],
            "total": progress["total"],
            "started_at": progress["started_at"],
        },
    )
    variant_option = next(
        (line for line in output.splitlines() if line.startswith("option name UCI_Variant ")),
        None,
    )
    if not variant_option or "trapdoor" not in variant_option.split():
        print(output, file=sys.stderr)
        raise RuntimeError("The training engine did not load the trapdoor variant.")
    if "INFO: generate_training_data finished." not in output:
        print(output, file=sys.stderr)
        raise RuntimeError(f"Training-data generation did not finish for {split}.")
    if not binary_path.is_file() or binary_path.stat().st_size == 0:
        raise RuntimeError(f"Training-data generation produced no data: {binary_path}")

    inspection_name = f".{stem}-{uuid.uuid4().hex}.txt"
    inspection_path = output_dir / inspection_name
    try:
        output = run_engine(
            engine,
            variants_ini,
            output_dir,
            [
                "setoption name UCI_Variant value trapdoor",
                f"convert_plain targetfile {binary_path.name} output_file_name {inspection_name}",
                "quit",
            ],
            runtime_dir,
        )
        if not inspection_path.is_file():
            print(output, file=sys.stderr)
            raise RuntimeError(f"Could not inspect generated data for {split}.")

        record_count = 0
        pre_shrink_count = 0
        post_shrink_count = 0
        with inspection_path.open(encoding="utf-8", errors="replace") as data:
            for line in data:
                if line.startswith("ply "):
                    record_count += 1
                    if int(line.split()[1]) < 24:
                        pre_shrink_count += 1
                    else:
                        post_shrink_count += 1
        if record_count != count or pre_shrink_count == 0 or post_shrink_count == 0:
            raise RuntimeError(
                f"{split} data has {record_count} positions (requested {count}), "
                f"{pre_shrink_count} before ply 24 and {post_shrink_count} at/after ply 24; "
                "check generation output or increase the requested sample count."
            )
    finally:
        inspection_path = output_dir / inspection_name
        if inspection_path.exists():
            inspection_path.unlink()

    print(
        f"{split}: {record_count} positions, {pre_shrink_count} before ply 24, "
        f"{post_shrink_count} at/after ply 24, "
        f"{binary_path.stat().st_size} bytes -> {binary_path}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True, type=Path, help="Built variant-nnue-tools engine.")
    parser.add_argument(
        "--engine-runtime-dir",
        type=Path,
        help="Directory containing Windows runtime DLLs required by the engine (for example, MSYS2 ucrt64\\bin).",
    )
    parser.add_argument("--variants-ini", required=True, type=Path, help="Trap Door variants.ini.")
    parser.add_argument("--output-dir", required=True, type=Path, help="New or existing output directory.")
    parser.add_argument("--train-count", required=True, type=int, help="Training positions to generate.")
    parser.add_argument("--validation-count", required=True, type=int, help="Validation positions to generate.")
    parser.add_argument("--depth", type=int, help="Use one fixed search depth for data labels.")
    parser.add_argument("--min-depth", type=int, default=8, help="Minimum randomized search depth (default: 8).")
    parser.add_argument("--max-depth", type=int, default=10, help="Maximum randomized search depth (default: 10).")
    parser.add_argument(
        "--progress-every",
        type=int,
        default=50000,
        help="Print generator throughput and ETA every N records; use a multiple of 5000 (default: 50000).",
    )
    parser.add_argument("--threads", type=int, default=2, help="Engine threads (default: 2).")
    parser.add_argument("--seed", type=int, default=1, help="Training seed; validation uses seed + 1.")
    parser.add_argument(
        "--validation-only",
        action="store_true",
        help="Generate only the validation split, using seed + 1; useful when training data already exists.",
    )
    args = parser.parse_args()

    engine = args.engine.resolve()
    variants_ini = args.variants_ini.resolve()
    runtime_dir = args.engine_runtime_dir.resolve() if args.engine_runtime_dir else None
    output_dir = args.output_dir.resolve()
    if not engine.is_file() or not variants_ini.is_file():
        parser.error("--engine and --variants-ini must name files.")
    if runtime_dir is not None and not runtime_dir.is_dir():
        parser.error("--engine-runtime-dir must name a directory.")
    if args.train_count < 1 or args.validation_count < 1:
        parser.error("Both dataset counts must be positive.")
    if args.depth is not None:
        if args.depth < 1:
            parser.error("--depth must be positive.")
        depth_min = depth_max = args.depth
    else:
        depth_min, depth_max = args.min_depth, args.max_depth
    if depth_min < 1 or depth_max < depth_min or args.threads < 1:
        parser.error("Search depths and --threads must be positive, with max depth >= min depth.")
    if args.progress_every < 5000 or args.progress_every % 5000:
        parser.error("--progress-every must be a multiple of 5000 and at least 5000.")
    output_dir.mkdir(parents=True, exist_ok=True)

    progress = {
        "offset": 0,
        "total": args.validation_count if args.validation_only else args.train_count + args.validation_count,
        "started_at": time.monotonic(),
    }
    if not args.validation_only:
        generate_dataset(
            engine,
            variants_ini,
            output_dir,
            "train",
            args.train_count,
            depth_min,
            depth_max,
            args.seed,
            args.threads,
            args.progress_every,
            runtime_dir,
            progress,
        )
        progress["offset"] = args.train_count
    generate_dataset(
        engine,
        variants_ini,
        output_dir,
        "validation",
        args.validation_count,
        depth_min,
        depth_max,
        args.seed + 1,
        args.threads,
        args.progress_every,
        runtime_dir,
        progress,
    )


if __name__ == "__main__":
    main()
