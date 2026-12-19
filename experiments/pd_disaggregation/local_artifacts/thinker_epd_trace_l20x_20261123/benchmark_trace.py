# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Measure commit-to-first-audio latency with synchronized duplex sessions.

Run each deployment against the same WAV and append trials to one JSONL file.
Use --summarize to generate a CSV, Markdown report, and standalone PNG plot.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import io
import json
import statistics
import time
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
import pybase64 as base64
import websockets

_AUDIO_EVENTS = {"response.audio.delta", "response.output_audio.delta"}
_TEXT_EVENTS = {
    "response.text.delta",
    "response.output_text.delta",
    "response.output_audio_transcript.delta",
}


class CommitBarrier:
    """One-shot async barrier with failure propagation (Python 3.10+)."""

    def __init__(self, parties: int):
        self.remaining = parties
        self.ready = asyncio.Event()
        self.broken = False

    async def wait(self) -> None:
        self.remaining -= 1
        if self.remaining == 0:
            self.ready.set()
        await self.ready.wait()
        if self.broken:
            raise RuntimeError("A concurrent session failed before commit")

    async def abort(self) -> None:
        self.broken = True
        self.ready.set()


def read_pcm(path: Path) -> bytes:
    with wave.open(str(path)) as source:
        if source.getsampwidth() != 2 or source.getnchannels() != 1:
            raise ValueError("Input must be mono PCM16 WAV")
        rate = source.getframerate()
        samples = np.frombuffer(
            source.readframes(source.getnframes()), dtype="<i2"
        ).astype(np.float64)
    positions = np.arange(round(len(samples) * 24000 / rate)) * rate / 24000
    return (
        np.interp(positions, np.arange(len(samples)), samples)
        .round()
        .astype("<i2")
        .tobytes()
    )


async def trial(
    args: argparse.Namespace, pcm: bytes, barrier: CommitBarrier, index: int, seed: int
) -> dict:
    if not args.reuse_media:
        # Unique content identities prevent a shared encoder cache/file hit
        # from masquerading as an EPD scheduling gain. The same trial across
        # modes receives identical, deterministic one-LSB tail dither.
        tail = np.frombuffer(pcm[-128:], dtype="<i2").astype(np.int32)
        tail += np.random.default_rng(seed).integers(-1, 2, len(tail))
        pcm = pcm[:-128] + np.clip(tail, -32768, 32767).astype("<i2").tobytes()
    row = {
        "mode": args.mode,
        "session": index,
        "success": False,
        "events": [],
        "input_sha256": hashlib.sha256(pcm).hexdigest(),
        "reuse_media": args.reuse_media,
    }
    row["input_audio_seconds"] = len(pcm) / 48000
    image_payloads = []
    image_hashes = []
    for image_index, path in enumerate(args.input_images):
        with Image.open(path) as image:
            pixels = np.array(image.convert("RGB"))
        if not args.reuse_media:
            rng = np.random.default_rng(seed * 16 + image_index)
            tail = pixels[-1, -16:].astype(np.int16)
            pixels[-1, -16:] = np.clip(
                tail + rng.integers(-1, 2, tail.shape), 0, 255
            ).astype(np.uint8)
        encoded = io.BytesIO()
        Image.fromarray(pixels).save(encoded, format="PNG")
        blob = encoded.getvalue()
        image_payloads.append(
            "data:image/png;base64," + base64.b64encode(blob).decode()
        )
        image_hashes.append(hashlib.sha256(blob).hexdigest())
    row["input_image_sha256"] = image_hashes
    start = None

    async def collect() -> None:
        nonlocal start
        async with websockets.connect(args.url, max_size=64 * 1024 * 1024) as ws:
            try:
                audio_format = {"type": "audio/pcm", "rate": 24000}
                opened = time.monotonic()
                await ws.send(
                    json.dumps(
                        {
                            "type": "session.update",
                            "session": {
                                "model": args.model,
                                "modalities": ["audio", "text"],
                                "instructions": "Answer in one short English sentence.",
                                "temperature": 0,
                                "max_output_tokens": args.max_tokens,
                                "audio": {
                                    "input": {
                                        "format": audio_format,
                                        "turn_detection": None,
                                    },
                                    "output": {"format": audio_format},
                                },
                            },
                        }
                    )
                )
                while True:
                    event = json.loads(await ws.recv())
                    if event["type"] == "error":
                        raise RuntimeError(str(event.get("error")))
                    if event["type"] == "session.updated":
                        break
                row["setup_ms"] = (time.monotonic() - opened) * 1000
                if args.input_images:
                    for image_url in image_payloads:
                        content = [{"type": "input_image", "image_url": image_url}]
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "conversation.item.create",
                                    "item": {
                                        "type": "message",
                                        "role": "user",
                                        "content": content,
                                    },
                                }
                            )
                        )
                        while True:
                            event = json.loads(await ws.recv())
                            if event["type"] == "error":
                                raise RuntimeError(str(event.get("error")))
                            if event["type"] == "conversation.item.created":
                                break
                upload_start = time.monotonic()
                row["commit_ns"] = time.monotonic_ns()
                # Upload before the barrier. Primary latency starts at commit;
                # upload and session admission are measured outside it.
                await ws.send(
                    json.dumps(
                        {
                            "type": "input_audio_buffer.append",
                            "audio": base64.b64encode(pcm).decode(),
                        }
                    )
                )
                row["upload_send_ms"] = (time.monotonic() - upload_start) * 1000
                await barrier.wait()
                start = time.monotonic()
                row["commit_ns"] = time.monotonic_ns()
                await ws.send(
                    json.dumps(
                        {"type": "input_audio_buffer.commit", "create_response": True}
                    )
                )
                audio_bytes = 0
                text = []
                while True:
                    event = json.loads(await ws.recv())
                    elapsed = (time.monotonic() - start) * 1000
                    kind = event["type"]
                    row["events"].append({"type": kind, "ms": elapsed})
                    if kind == "error":
                        raise RuntimeError(str(event.get("error")))
                    if kind in _AUDIO_EVENTS and event.get("delta"):
                        row.setdefault("ttfp_ms", elapsed)
                        row.setdefault("first_audio_ns", time.monotonic_ns())
                        audio_bytes += len(base64.b64decode(event["delta"]))
                    if kind in _TEXT_EVENTS and event.get("delta"):
                        row.setdefault("ttft_ms", elapsed)
                        text.append(event["delta"])
                    if kind == "response.done":
                        status = event.get("response", {}).get("status")
                        if status not in (None, "completed"):
                            raise RuntimeError(f"Response ended with status {status}")
                        row["response_metadata"] = event.get("response", {}).get(
                            "metadata", {}
                        )
                        row["total_ms"] = elapsed
                        break
                if not audio_bytes:
                    raise RuntimeError(
                        "Response completed without a non-empty audio packet"
                    )
                row.update(audio_ms=audio_bytes / 48, text="".join(text))
                row["stats_sent_ns"] = time.monotonic_ns()
                await ws.send(json.dumps({"type": "session.stats.get"}))
                while True:
                    event = json.loads(await ws.recv())
                    if event["type"] == "error":
                        raise RuntimeError(str(event.get("error")))
                    if event["type"] == "session.stats":
                        row["stats_received_ns"] = time.monotonic_ns()
                        row["session_stats"] = event.get("stats", event)
                        break
                await ws.send(json.dumps({"type": "session.close"}))
                while True:
                    event = json.loads(await ws.recv())
                    if event["type"] in {"session.closed", "session.expired"}:
                        break
                    if event["type"] == "error":
                        raise RuntimeError(str(event.get("error")))
                row["success"] = True
            except BaseException:
                await barrier.abort()

                async def release_failed_session():
                    await ws.send(json.dumps({"type": "session.close"}))
                    while True:
                        event = json.loads(await ws.recv())
                        if event["type"] in {
                            "session.closed",
                            "session.expired",
                            "error",
                        }:
                            return

                try:
                    await asyncio.wait_for(release_failed_session(), timeout=10)
                except (
                    OSError,
                    asyncio.TimeoutError,
                    websockets.exceptions.WebSocketException,
                ):
                    pass
                raise

    try:
        await asyncio.wait_for(collect(), timeout=args.timeout)
    except (
        asyncio.TimeoutError,
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        websockets.exceptions.WebSocketException,
    ) as error:
        # A failed opener must release other sessions waiting at the barrier.
        await barrier.abort()
        row["error"] = f"{type(error).__name__}: {error}"
        if start is not None:
            row["total_ms"] = (time.monotonic() - start) * 1000
    return row


async def run(args: argparse.Namespace) -> None:
    pcm = read_pcm(args.input_wav)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as output:
        for concurrency in args.concurrency:
            for repetition in range(-args.warmup, args.repetitions):
                barrier = CommitBarrier(concurrency)
                rows = await asyncio.gather(
                    *(
                        trial(
                            args,
                            pcm,
                            barrier,
                            i,
                            args.seed_offset + concurrency * 1000000
                            + (repetition + args.warmup) * 1000
                            + i,
                        )
                        for i in range(concurrency)
                    )
                )
                for row in rows:
                    row.update(
                        concurrency=concurrency,
                        repetition=repetition,
                        warmup=repetition < 0,
                    )
                    output.write(json.dumps(row) + "\n")
                output.flush()
                successful = [row["ttfp_ms"] for row in rows if row["success"]]
                mean = statistics.mean(successful) if successful else None
                print(
                    json.dumps(
                        {
                            "mode": args.mode,
                            "concurrency": concurrency,
                            "repetition": repetition,
                            "successes": len(successful),
                            "attempts": len(rows),
                            "mean_ttfp_ms": mean,
                        }
                    ),
                    flush=True,
                )


def summarize(path: Path) -> None:
    groups = defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if not row["warmup"]:
            groups[(row["mode"], row["concurrency"])].append(row)
    summaries = []
    for (mode, concurrency), rows in sorted(groups.items()):
        good = [row for row in rows if row["success"]]
        values = [row["ttfp_ms"] for row in good]
        summaries.append(
            {
                "mode": mode,
                "concurrency": concurrency,
                "attempted": len(rows),
                "successful": len(good),
                "failed": len(rows) - len(good),
                "mean_ttfp_ms": statistics.mean(values) if values else None,
                "median_ttfp_ms": statistics.median(values) if values else None,
                "p95_ttfp_ms": float(np.percentile(values, 95)) if values else None,
                "mean_ttft_ms": statistics.mean(
                    [r["ttft_ms"] for r in good if "ttft_ms" in r]
                )
                if any("ttft_ms" in r for r in good)
                else None,
            }
        )
    if not summaries:
        raise ValueError("No measured trials to summarize")
    with path.with_suffix(".csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    lines = [
        "# Duplex concurrency and first-audio latency",
        "",
        "Primary TTFP: client commit send to first non-empty audio delta; setup/upload excluded.",
        "",
        "Failures remain in attempted counts; reported latency uses successful responses only.",
        "",
        "| Mode | Sessions | Successful / attempted | Mean TTFP (ms) | Median | p95 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in summaries:
        metrics = [
            f"{row[k]:.2f}" if row[k] is not None else "n/a"
            for k in ("mean_ttfp_ms", "median_ttfp_ms", "p95_ttfp_ms")
        ]
        lines.append(
            f"| {row['mode']} | {row['concurrency']} | {row['successful']} / {row['attempted']} | "
            f"{' | '.join(metrics)} |"
        )
    lines.extend(
        [
            "",
            "Exact environment, deployment resources, correctness gates, and transport must accompany this table.",
            "A failed or absent mode does not establish a speedup.",
            "",
        ]
    )
    path.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for mode in sorted({row["mode"] for row in summaries}):
        rows = [
            row
            for row in summaries
            if row["mode"] == mode and row["mean_ttfp_ms"] is not None
        ]
        plt.plot(
            [row["concurrency"] for row in rows],
            [row["mean_ttfp_ms"] for row in rows],
            marker="o",
            label=mode,
        )
    plt.xlabel("Concurrent duplex sessions")
    plt.ylabel("Mean commit-to-first-audio latency (ms)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path.with_suffix(".png"), dpi=180)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="ws://127.0.0.1:18960/v1/duplex")
    parser.add_argument("--model")
    parser.add_argument("--mode", default="combined")
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--input-wav", type=Path)
    parser.add_argument("--input-images", type=Path, nargs="*", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--concurrency", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32]
    )
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument(
        "--reuse-media",
        action="store_true",
        help="Allow repeated media identities for a warm-cache run",
    )
    args = parser.parse_args()
    if args.summarize:
        summarize(args.output)
    else:
        if args.model is None or args.input_wav is None:
            parser.error("--model and --input-wav are required for measurement")
        if min(args.concurrency) < 1 or args.repetitions < 1 or args.warmup < 0:
            parser.error(
                "Session counts/repetitions must be positive and warmup nonnegative"
            )
        asyncio.run(run(args))


if __name__ == "__main__":
    main()
