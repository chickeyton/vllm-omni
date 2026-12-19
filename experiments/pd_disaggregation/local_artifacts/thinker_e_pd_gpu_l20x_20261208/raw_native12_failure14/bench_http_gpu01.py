"""Compare HTTP chat SSE first-audio latency on duplex-capable model pipelines."""

import argparse
import asyncio
import base64
import hashlib
import io
import json
import statistics
import time
import wave
from pathlib import Path

import httpx
import numpy as np
from PIL import Image


class Barrier:
    def __init__(self, count):
        self.remaining = count
        self.ready = asyncio.Event()
        self.broken = False

    async def wait(self):
        self.remaining -= 1
        if self.remaining == 0:
            self.ready.set()
        await self.ready.wait()
        if self.broken:
            raise RuntimeError("A request failed before the synchronized POST")

    def abort(self):
        self.broken = True
        self.ready.set()


def read_pcm(path):
    with wave.open(str(path)) as source:
        assert source.getnchannels() == 1 and source.getsampwidth() == 2
        rate = source.getframerate()
        samples = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").astype(float)
    positions = np.arange(round(len(samples) * 24000 / rate)) * rate / 24000
    return np.interp(positions, np.arange(len(samples)), samples).round().astype("<i2").tobytes()


def prepare(args, pcm, seed):
    samples = np.frombuffer(pcm[-128:], dtype="<i2").astype(np.int32)
    samples += np.random.default_rng(seed).integers(-1, 2, len(samples))
    pcm = pcm[:-128] + np.clip(samples, -32768, 32767).astype("<i2").tobytes()
    content, image_hashes = [], []
    for index, path in enumerate(args.input_images):
        with Image.open(path) as image:
            pixels = np.array(image.convert("RGB"))
        tail = pixels[-1, -16:].astype(np.int16)
        rng = np.random.default_rng(seed * 16 + index)
        pixels[-1, -16:] = np.clip(tail + rng.integers(-1, 2, tail.shape), 0, 255).astype(np.uint8)
        encoded = io.BytesIO()
        Image.fromarray(pixels).save(encoded, format="PNG")
        blob = encoded.getvalue()
        image_hashes.append(hashlib.sha256(blob).hexdigest())
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64," + base64.b64encode(blob).decode()},
            }
        )
    encoded = io.BytesIO()
    with wave.open(encoded, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(24000)
        output.writeframes(pcm)
    content.append(
        {
            "type": "audio_url",
            "audio_url": {"url": "data:audio/wav;base64," + base64.b64encode(encoded.getvalue()).decode()},
        }
    )
    request = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": "Answer in one short English sentence."},
            {"role": "user", "content": content},
        ],
        "modalities": ["text", "audio"],
        "audio": {"format": "pcm16"},
        "temperature": 0,
        "seed": 0,
        "max_tokens": args.max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if args.thinker_only:
        request["modalities"] = ["text"]
        request.pop("audio")
    body = json.dumps(request, separators=(",", ":")).encode()
    identity = {
        "input_sha256": hashlib.sha256(pcm).hexdigest(),
        "input_image_sha256": image_hashes,
        "body_sha256": hashlib.sha256(body).hexdigest(),
        "request_bytes": len(body),
        "input_audio_seconds": len(pcm) / 48000,
    }
    return body, identity


async def trial(args, pcm, barrier, index, seed):
    body, identity = prepare(args, pcm, seed if args.fixed_media_seed is None else args.fixed_media_seed)
    row = {
        "mode": args.mode,
        "session": index,
        "seed": seed,
        "success": False,
        "api": "/v1/chat/completions",
        "thinker_only": args.thinker_only,
        **identity,
    }
    start = None

    async def collect():
        nonlocal start
        async with httpx.AsyncClient(
            timeout=args.timeout,
            trust_env=False,
            limits=httpx.Limits(max_connections=1),
        ) as client:
            response = await client.get(args.base_url + "/health")
            response.raise_for_status()
            await barrier.wait()
            start = time.monotonic_ns()
            row["post_start_ns"] = start

            async def upload():
                for offset in range(0, len(body), 256 * 1024):
                    yield body[offset : offset + 256 * 1024]
                row["upload_done_ns"] = time.monotonic_ns()

            headers = {
                "Content-Type": "application/json",
                "Content-Length": str(len(body)),
            }
            audio_bytes = 0
            audio_hash = hashlib.sha256()
            audio_chunks = []
            text = []
            done = False
            async with client.stream(
                "POST",
                args.base_url + "/v1/chat/completions",
                headers=headers,
                content=upload(),
            ) as response:
                row["http_status"] = response.status_code
                row["headers_ms"] = (time.monotonic_ns() - start) / 1e6
                if response.status_code != 200:
                    data = await response.aread()
                    raise RuntimeError(f"HTTP {response.status_code}: {data.decode(errors='replace')[:3000]}")
                data_lines = []
                async for line in response.aiter_lines():
                    if line.startswith("data:"):
                        data_lines.append(line[5:].lstrip())
                        continue
                    if line or not data_lines:
                        continue
                    data = "\n".join(data_lines)
                    data_lines.clear()
                    if data == "[DONE]":
                        done = True
                        break
                    event = json.loads(data)
                    now = time.monotonic_ns()
                    if "error" in event:
                        raise RuntimeError(str(event["error"]))
                    row.setdefault("request_id", event.get("id"))
                    if event.get("usage"):
                        row["usage"] = event["usage"]
                    for choice in event.get("choices", []):
                        delta = choice.get("delta", {})
                        audio = delta.get("audio") or {}
                        encoded = audio.get("data") if isinstance(audio, dict) else None
                        if event.get("modality") == "audio":
                            encoded = encoded or delta.get("content")
                        if encoded:
                            decoded = base64.b64decode(encoded, validate=True)
                            if decoded:
                                row.setdefault("first_audio_ns", now)
                                row.setdefault("ttfp_ms", (now - start) / 1e6)
                                audio_bytes += len(decoded)
                                audio_hash.update(decoded)
                                if getattr(args, "artifact_dir", None):
                                    audio_chunks.append(decoded)
                        elif delta.get("content"):
                            row.setdefault("first_text_ns", now)
                            row.setdefault("ttft_ms", (now - start) / 1e6)
                            text.append(delta["content"])
            if not done:
                raise RuntimeError("SSE stream ended without [DONE]")
            if args.thinker_only and "first_text_ns" not in row:
                raise RuntimeError("SSE completed without nonempty text")
            if not args.thinker_only and not audio_bytes:
                raise RuntimeError("SSE completed without nonempty audio")
            metric = "ttft" if args.thinker_only else "ttfp"
            first = row["first_text_ns" if args.thinker_only else "first_audio_ns"]
            row[metric + "_after_upload_ms"] = (first - row["upload_done_ns"]) / 1e6
            if not args.thinker_only:
                row.pop("ttft_ms", None)
            row["upload_ms"] = (row["upload_done_ns"] - start) / 1e6
            row.update(
                total_ms=(time.monotonic_ns() - start) / 1e6,
                audio_bytes=audio_bytes,
                audio_sha256=audio_hash.hexdigest(),
                completed_ns=time.monotonic_ns(),
                audio_ms=audio_bytes / 48,
                text="".join(text),
                success=True,
            )
            if getattr(args, "artifact_dir", None) and audio_bytes:
                args.artifact_dir.mkdir(parents=True, exist_ok=True)
                destination = args.artifact_dir / f"{seed}-{row['audio_sha256'][:16]}.wav"
                with wave.open(str(destination), "wb") as wav:
                    wav.setnchannels(1)
                    wav.setsampwidth(2)
                    wav.setframerate(24000)
                    wav.writeframes(b"".join(audio_chunks))
                row["audio_path"] = str(destination)

    try:
        await asyncio.wait_for(collect(), timeout=args.timeout)
    except Exception as error:
        barrier.abort()
        row["error"] = f"{type(error).__name__}: {error}"
        if start is not None:
            row["total_ms"] = (time.monotonic_ns() - start) / 1e6
    return row


async def run(args):
    pcm = read_pcm(args.input_wav)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as out:
        for c in args.concurrency:
            for rep in range(-args.warmup, args.repetitions):
                barrier = Barrier(c)
                rows = await asyncio.gather(
                    *(
                        trial(
                            args,
                            pcm,
                            barrier,
                            i,
                            args.seed_offset + c * 1000000 + (rep + args.warmup) * 1000 + i,
                        )
                        for i in range(c)
                    )
                )
                good = [x for x in rows if x["success"]]
                seconds = (
                    ((max(r["completed_ns"] for r in rows) - min(r["post_start_ns"] for r in rows)) / 1e9)
                    if len(good) == c
                    else None
                )
                for row in rows:
                    row.update(
                        concurrency=c,
                        repetition=rep,
                        warmup=rep < 0,
                        burst_seconds=seconds,
                        burst_rps=c / seconds if seconds else None,
                    )
                    out.write(json.dumps(row) + "\n")
                out.flush()
                good = [x for x in rows if x["success"]]
                print(
                    json.dumps(
                        {
                            "mode": args.mode,
                            "concurrency": c,
                            "repetition": rep,
                            "successes": len(good),
                            "attempts": c,
                            "mean_first_output_ms": statistics.mean(
                                x["ttft_ms" if args.thinker_only else "ttfp_ms"] for x in good
                            )
                            if good
                            else None,
                            "mean_after_upload_ms": statistics.mean(
                                x[("ttft" if args.thinker_only else "ttfp") + "_after_upload_ms"] for x in good
                            )
                            if good
                            else None,
                        }
                    ),
                    flush=True,
                )
                if len(good) != c:
                    raise RuntimeError("Burst failed: retain all rows; no survivor-only performance mean")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18960")
    parser.add_argument("--model", default="/workspace/models/MiniCPM-o-4_5")
    parser.add_argument("--mode", required=True)
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("--input-wav", type=Path, required=True)
    parser.add_argument("--input-images", type=Path, nargs="*", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--fixed-media-seed", type=int)
    parser.add_argument("--thinker-only", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=600)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
