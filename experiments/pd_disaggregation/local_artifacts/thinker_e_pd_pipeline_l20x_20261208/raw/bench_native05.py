"""Matched native-streaming bursts using the repository's existing eval runner."""

import argparse
import asyncio
import base64
import contextvars
import hashlib
import io
import json
import time
import wave
from pathlib import Path

import numpy as np
from PIL import Image

from vllm_omni.benchmarks.duplex import omni_duplex_eval_runner as runner
from vllm_omni.benchmarks.duplex.omni_duplex_eval_dataset import DuplexSample
from vllm_omni.clients.duplex import read_pcm16_wav

CURRENT = contextvars.ContextVar("native_trial")


class Barrier:
    def __init__(self, count):
        self.count = count
        self.event = asyncio.Event()
        self.broken = False
        self.output_remaining = count
        self.output_ready = asyncio.Event()

    async def wait(self):
        self.count -= 1
        if not self.count:
            self.event.set()
        await asyncio.wait_for(self.event.wait(), timeout=120)
        if self.broken:
            raise RuntimeError("A concurrent session failed before input")

    def note_output(self):
        self.output_remaining -= 1
        if not self.output_remaining:
            self.output_ready.set()

    async def wait_output(self):
        await asyncio.wait_for(self.output_ready.wait(), timeout=900)
        if self.broken:
            raise RuntimeError("A concurrent session failed; the whole burst is invalid")

    def abort(self):
        self.broken = True
        self.event.set()
        self.output_ready.set()


BASE_CLIENT = runner.RealtimeDuplexClient


class MeasuredClient(BASE_CLIENT):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.trial = CURRENT.get()
        self._sent_playback_cursor = {}
        self._playback_ack_lock = asyncio.Lock()
        self.trial["client"] = self
        original_add = self.events.add

        def observe(event, **kwargs):
            original_add(event, **kwargs)
            kind = event.get("type")
            benign_ack = False
            if kind == "error":
                detail = event.get("error") or {}
                code = detail.get("code", event.get("code", "unknown"))
                counts = self.trial.setdefault("protocol_error_codes", {})
                counts[code] = counts.get(code, 0) + 1
                # The repository runner explicitly forgives these ACK races.
                # They are control replies, not new text/audio or model work.
                benign_ack = code in {"playback_ack_too_late", "playback_item_not_found"}
            if (kind in {"response.created", "response.done", "response.interrupted", "error"} and not benign_ack) or (
                kind
                in {
                    "response.text.delta",
                    "response.output_text.delta",
                    "response.audio.delta",
                    "response.output_audio.delta",
                    "response.output_audio_transcript.delta",
                }
                and event.get("delta")
            ):
                self.trial["completion_activity"] = self.trial.get("completion_activity", 0) + 1
            if (
                not self.trial.get("first_output_observed")
                and event.get("type")
                in (
                    {"response.text.delta", "response.output_text.delta"}
                    if self.trial["thinker_only"]
                    else {"response.audio.delta", "response.output_audio.delta"}
                )
                and event.get("delta")
            ):
                self.trial["first_output_observed"] = True
                self.trial["barrier"].note_output()

        self.events.add = observe

    async def configure(self, *args, **kwargs):
        kwargs["temperature"] = 0.0
        updated = self.events.count("session.updated")
        await super().configure(*args, **kwargs)
        await runner.wait_for(
            lambda: self.events.count("session.updated") > updated,
            timeout_s=120,
            label="session.updated before measurement",
        )
        await self.trial["barrier"].wait()

    async def send(self, event):
        if event.get("type") == "input_audio_buffer.commit":
            self.trial["clip_committed"] = True
        if event.get("type") == "input_audio_buffer.append" and not self.trial.get("clip_committed"):
            self.trial["real_input_units"] = self.trial.get("real_input_units", 0) + 1
        if event.get("type") == "session.update":
            event = {**event, "session": {**event["session"], "max_output_tokens": 20}}
            if self.trial["thinker_only"]:
                event["session"]["modalities"] = ["text"]
                event["session"].pop("ref_audio", None)
        if event.get("type") == "input_audio_buffer.append":
            stamp = time.monotonic()
            self.trial.setdefault("append_start", stamp)
            self.trial.setdefault("appends", []).append((stamp, event.get("audio_end_ms", 0)))
        await super().send(event)
        # WebSocket send may complete without yielding. ASAP input must leave
        # the same event loop able to read server output and process ACK replies.
        if event.get("type") == "input_audio_buffer.append":
            await asyncio.sleep(0)

    async def send_playback_ack(self, response_id, played_ms):
        async with self._playback_ack_lock:
            previous = self._sent_playback_cursor.get(response_id)
            if previous is not None and played_ms <= previous:
                return
            # Cumulative ACKs over a reliable WebSocket need no identical
            # retries after a finished playback item has been retired.
            await super().send_playback_ack(response_id, played_ms)
            self._sent_playback_cursor[response_id] = played_ms
            self.trial["playback_ack_sends"] = self.trial.get("playback_ack_sends", 0) + 1

    async def get_session_stats(self, **kwargs):
        # Snapshot queries start only after every session has recorded first required output.
        await self.trial["barrier"].wait_output()
        value = await super().get_session_stats(**kwargs)
        owned = dict(value)
        self.trial["stats"] = owned
        return owned


runner.RealtimeDuplexClient = MeasuredClient


BASE_RESIDUAL_DECISION = runner._residual_unit_decided


def response_required_residual(events, start, **kwargs):
    # The baseline eval runner accepts legitimate listen-only samples. This
    # speech benchmark must keep its normal commit/drain silence running until
    # there is a nonempty audio-bearing response, as well as all normal gates.
    state = CURRENT.get()
    kinds = (
        {"response.text.delta", "response.output_text.delta"}
        if state["thinker_only"]
        else {"response.audio.delta", "response.output_audio.delta"}
    )
    if not any(event.get("type") in kinds and event.get("delta") for event in events):
        return False
    return BASE_RESIDUAL_DECISION(events, start, **kwargs)


runner._residual_unit_decided = response_required_residual
# The earlier MiniCPM long-C32 trial exhausted the default 20 s final-write
# bound. Use one frozen 60 s bound for both performance arms; timing origins,
# server settings and native model decisions are unchanged.
runner._FINAL_COMMIT_TIMEOUT_S = 60.0

BASE_CLOSE = runner._close_duplex_session


def drained_snapshot(stats, required_units, required_stage=0):
    chunks = [chunk for turn in stats.get("turns", []) for chunk in turn.get("chunks", [])]
    by_sequence = {chunk["seq"]: chunk for chunk in chunks}
    real_chunks = [by_sequence[seq] for seq in range(1, required_units + 1) if seq in by_sequence]
    # Persistent sessions may leave post-clip silence in an open listening turn.
    # Require progress on every real unit; final stability and response completion
    # are checked separately before closing. A queued unit with no stage work is
    # insufficient, even if many padding units were admitted.
    return (
        required_units > 0
        and len(real_chunks) == required_units
        and not stats.get("dropped_turns")
        and not stats.get("dropped_spans")
        and all(
            not chunk.get("truncated")
            and (
                any(
                    work.get("stage_id") == required_stage and any(length > 0 for _, length in work.get("spans", []))
                    for work in chunk.get("stage_work", [])
                )
            )
            for chunk in real_chunks
        )
    )


def native_completion_fingerprint(stats, required_units, activity):
    """Ignore idle listening work, retaining all real-unit and media changes.

    Native sessions may continue acknowledging queued silence after all real
    input and spoken responses finish. Requiring that unrelated work to stop
    measures listener shutdown rather than media-response throughput.
    """
    chunks = [chunk for turn in stats.get("turns", []) for chunk in turn.get("chunks", [])]
    by_sequence = {chunk["seq"]: chunk for chunk in chunks}
    return json.dumps(
        {
            "real_chunks": [by_sequence.get(seq) for seq in range(1, required_units + 1)],
            "audio": [
                {"epoch": turn.get("epoch"), "turn_id": turn.get("turn_id"), "audio": turn["audio"]}
                for turn in stats.get("turns", [])
                if turn.get("audio")
            ],
            "response_text_audio_activity": activity,
            "dropped_turns": stats.get("dropped_turns", 0),
            "dropped_spans": stats.get("dropped_spans", 0),
        },
        sort_keys=True,
    )


async def close_after_full_drain(client, *, timeout_s):
    state = client.trial
    await state["barrier"].wait_output()
    required = state.get("real_input_units", 0)
    # C32 long E->PD processed every real unit but some sessions exhausted the
    # old close budget while draining already queued trailing silence. Keep
    # the same strict gate and pacing; allow the slow deployment to finish.
    deadline = time.monotonic() + state["input_seconds"] + 600
    quiet_since, previous = None, None
    last_silence = 0.0
    result_snapshot = state.get("stats")
    while time.monotonic() < deadline:
        client.raise_if_reader_stopped()
        await client.acknowledge_playback()
        stats = await BASE_CLIENT.get_session_stats(client, timeout_s=10)
        if isinstance(result_snapshot, dict):
            result_snapshot.clear()
            result_snapshot.update(stats)
            state["stats"] = result_snapshot
        else:
            state["stats"] = stats
        pending = [rid for rid in client.events.response_ids if not client.events.response_is_done(rid)]
        fingerprint = native_completion_fingerprint(stats, required, state.get("completion_activity", 0))
        now = time.monotonic()
        chunks = [chunk for turn in stats.get("turns", []) for chunk in turn.get("chunks", [])]
        state["drain_progress"] = {
            "required_units": required,
            "observed_units": len({chunk["seq"] for chunk in chunks}),
            "complete_chunks": sum(bool(chunk.get("complete")) for chunk in chunks),
            "chunks": len(chunks),
            "pending_response_ids": pending,
            "quiet_seconds": now - quiet_since if quiet_since is not None else None,
        }
        if state.get("progress_path"):
            state["progress_path"].parent.mkdir(parents=True, exist_ok=True)
            state["progress_path"].write_text(json.dumps(state["drain_progress"]))
        if drained_snapshot(stats, required, state["thinker_stage"]) and not pending:
            if fingerprint != previous:
                quiet_since = now
            elif quiet_since is not None and now - quiet_since >= 5.0:
                state["full_input_drain"] = {
                    "required_real_units": required,
                    "required_stage": state["thinker_stage"],
                    "work_complete_monotonic_s": quiet_since,
                    "gate_complete_monotonic_s": now,
                    "observed_units": len({chunk["seq"] for turn in stats["turns"] for chunk in turn["chunks"]}),
                    "quiet_seconds": now - quiet_since,
                    "unfinished_responses": [],
                    "criterion": (
                        "all real native units show required Thinker/PD work; "
                        "real-unit ledger and response/text/audio stable with no open response for five seconds; "
                        "idle post-clip listen work excluded"
                    ),
                    "all_observed_chunks_final": all(
                        chunk.get("complete") for turn in stats["turns"] for chunk in turn["chunks"]
                    ),
                }
                break
        else:
            quiet_since = None
            # Native generation may need more ordinary silence units after the
            # initial runner drain. Stop feeding once everything has settled.
            if pending and now - last_silence >= 1.0:
                await client.append_silence(1000)
                last_silence = now
        previous = fingerprint
        await asyncio.sleep(1.0)
    else:
        raise TimeoutError("Whole native input did not finish and quiesce before close")
    await BASE_CLOSE(client, timeout_s=timeout_s)


runner._close_duplex_session = close_after_full_drain


def native_av_units(pcm, frames, *, unit_ms=1000):
    """Match MiniCPM's first 1,030 ms boundary, then its 1,000 ms units."""
    if unit_ms != 1000:
        raise ValueError("This comparison preserves native 1,000 ms units")
    pending = iter(frames)
    frame = next(pending, None)
    offset, sequence = 0, 0
    while offset < len(pcm):
        end = min((1030 + sequence * 1000) * 32, len(pcm))
        selected = []
        while frame is not None and frame[0] < end / 32000:
            selected.append(frame[1])
            frame = next(pending, None)
        if len(selected) > 2:
            raise ValueError("More than two camera frames fall in one native unit")
        yield pcm[offset:end], selected or None
        offset, sequence = end, sequence + 1
    if frame is not None:
        raise ValueError("Camera frame falls outside the input audio timeline")


runner.iter_av_units = native_av_units


def prepare(args, pcm, seed):
    tail = np.frombuffer(pcm[-128:], dtype="<i2").astype(np.int32)
    tail += np.random.default_rng(seed).integers(-1, 2, len(tail))
    pcm = pcm[:-128] + np.clip(tail, -32768, 32767).astype("<i2").tobytes()
    frames = []
    hashes = []
    duration = len(pcm) / 32000
    for index, path in enumerate(args.input_images):
        with Image.open(path) as source:
            pixels = np.array(source.convert("RGB"))
        values = pixels[-1, -16:].astype(np.int16)
        pixels[-1, -16:] = np.clip(
            values + np.random.default_rng(seed * 16 + index).integers(-1, 2, values.shape), 0, 255
        ).astype(np.uint8)
        output = io.BytesIO()
        Image.fromarray(pixels).save(output, format="PNG")
        blob = output.getvalue()
        frames.append((index * duration / max(1, len(args.input_images)), blob))
        hashes.append(hashlib.sha256(blob).hexdigest())
    return pcm, tuple(frames), hashes


async def trial(args, pcm, barrier, index, seed):
    state = {
        "barrier": barrier,
        "thinker_only": args.thinker_only,
        "thinker_stage": args.thinker_stage,
        "input_seconds": len(pcm) / 32000,
    }
    if args.save_audio:
        state["progress_path"] = args.artifact_dir / f"drain_{seed}.json"
    CURRENT.set(state)
    row = {"mode": args.mode, "session": index, "seed": seed, "success": False, "api": "/v1/duplex"}
    try:
        audio, frames, hashes = await asyncio.to_thread(prepare, args, pcm, seed)
        row.update(
            input_sha256=hashlib.sha256(audio).hexdigest(),
            input_image_sha256=hashes,
            input_image_times_s=[stamp for stamp, _ in frames],
        )
        reference = None if args.thinker_only else runner.PreparedReferenceAudio.from_path(args.ref_audio)
        prepared = runner.PreparedSample(
            audio,
            frames,
            len(audio) / 32000,
            reference.data_url if reference else None,
            reference.sha256 if reference else None,
        )
        sample = DuplexSample(str(seed), "RTD_Omni", "rtd", None, None)
        result = await asyncio.wait_for(
            runner.generate_sample(
                sample,
                url=args.url,
                model=args.model,
                ref_audio=reference,
                output_root=args.artifact_dir,
                pace="as-fast-as-possible",
                unit_ms=1000,
                prepared=prepared,
                defer_artifacts=True,
                instructions=args.instructions,
            ),
            timeout=args.timeout,
        )
        row.update(
            error=result.error,
            metadata=result.metadata,
            request_metrics=result.request_metrics,
            session_metrics=result.session_metrics,
            audio_bytes=result.audio_bytes,
            output_tokens=result.output_tokens,
            success=not bool(result.error),
        )
        client = state["client"]
        start = state["append_start"]
        row["append_start_s"] = start
        row["audio_sha256"] = hashlib.sha256(client.events.audio_bytes()).hexdigest()
        row["audio_ms"] = result.audio_bytes / 2 / result.audio_sample_rate * 1000
        row["response_done"] = result.metadata.get("response_done", False)
        row["unfinished_response_ids"] = result.metadata.get("unfinished_response_ids", [])
        row["session_id"] = next(
            (e.get("session", {}).get("id") for e in client.events.events if e.get("type") == "session.created"), None
        )
        if getattr(args, "save_audio", False):
            args.artifact_dir.mkdir(parents=True, exist_ok=True)
            destination = args.artifact_dir / f"{args.mode}_{seed}.wav"
            with wave.open(str(destination), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(result.audio_sample_rate)
                wav.writeframes(client.events.audio_bytes())
            row["audio_path"] = str(destination)
        events = []
        text = []
        audio_chunks = []
        for event, stamp in zip(client.events.events, client.events.event_received_at_s, strict=True):
            if stamp < start:
                continue
            kind = event.get("type")
            item = {"type": kind, "ms": (stamp - start) * 1000}
            if event.get("response_id") is not None:
                item["response_id"] = event["response_id"]
            events.append(item)
            if (
                kind in {"response.audio.delta", "response.output_audio.delta"}
                and event.get("delta")
                and base64.b64decode(event["delta"], validate=True)
            ):
                audio_chunks.append(
                    {
                        "response_id": event.get("response_id"),
                        "arrival_ms": item["ms"],
                        "duration_ms": len(base64.b64decode(event["delta"], validate=True))
                        / 2
                        / result.audio_sample_rate
                        * 1000,
                    }
                )
                row.setdefault("ttfp_ms", item["ms"])
                row.setdefault(
                    "submitted_audio_ms_at_first_output",
                    max((end for sent, end in state["appends"] if sent <= stamp), default=0),
                )
            if kind in {"response.text.delta", "response.output_text.delta", "response.output_audio_transcript.delta"}:
                if event.get("delta"):
                    row.setdefault("ttft_ms", item["ms"])
                    text.append(event["delta"])
            if kind == "response.listen":
                row.setdefault("first_listen_ms", item["ms"])
        # Playback deficit excludes the first chunk's startup delay and resets
        # between response IDs: gaps between distinct speech turns are intentional.
        playback = {}
        deficit = 0.0
        for chunk in audio_chunks:
            key = chunk["response_id"]
            first, duration = playback.get(key, (chunk["arrival_ms"], 0.0))
            deficit = max(deficit, chunk["arrival_ms"] - first - duration)
            playback[key] = (first, duration + chunk["duration_ms"])
        row["audio_chunks"] = audio_chunks
        row["max_within_response_playback_deficit_ms"] = max(0.0, deficit)
        done = [e["ms"] for e in events if e["type"] == "response.done"]
        row["total_ms"] = max(done) if done else None
        if not args.thinker_only and (not result.audio_bytes or "ttfp_ms" not in row):
            row.update(success=False, error="Native session completed without nonempty audio")
        if args.thinker_only and "ttft_ms" not in row:
            row.update(success=False, error="Native session has no text output")
        if not args.thinker_only:
            row.pop("ttft_ms", None)
        row["full_input_drain"] = state.get("full_input_drain")
        row["drain_progress"] = state.get("drain_progress")
        row["total_client_input_units"] = len(state.get("appends", []))
        row["real_client_input_units"] = state.get("real_input_units", 0)
        row["last_client_append_ms"] = max(((stamp - start) * 1000 for stamp, _ in state.get("appends", [])), default=0)
        row["post_runner_close_budget_s"] = state["input_seconds"] + 600
        row["protocol_error_codes"] = state.get("protocol_error_codes", {})
        row["playback_ack_sends"] = state.get("playback_ack_sends", 0)
        if not row["full_input_drain"]:
            row.update(success=False, error="Whole native input did not finish before close")
        if not row["response_done"] or row["unfinished_response_ids"]:
            row.update(success=False, error="Native response drain was incomplete")
        row.update(
            events=events,
            text="".join(text),
            input_seconds=len(audio) / 32000,
            timing_origin="client first input_audio_buffer.append send start",
            native_unit_ms=1000,
            first_native_unit_ms=1030,
            input_pacing="as-fast-as-possible, then normal commit/drain silence until speech completion",
            required_output_modality="audio" if not args.thinker_only else "text",
            final_commit_timeout_s=60.0,
        )
        if "stats" in state:
            stats = state["stats"]
            pieces = [piece for turn in stats.get("turns", []) for piece in turn.get("audio", [])]
            if pieces:
                first_audio = min(piece["emitted_ns"] for piece in pieces)
                stage_id = args.thinker_stage
                completed = []
                for turn in stats.get("turns", []):
                    for chunk in turn.get("chunks", []):
                        spans = [
                            span
                            for work in chunk.get("stage_work", [])
                            if work["stage_id"] == stage_id
                            for span in work["spans"]
                        ]
                        if spans and max(begin + length for begin, length in spans) <= first_audio:
                            completed.append(chunk["seq"])
                row["completed_thinker_units_at_first_audio"] = sorted(set(completed))
            import gzip

            target = args.artifact_dir / f"{args.mode}_{seed}_stats.json.gz"
            target.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(target, "wt") as stream:
                json.dump(stats, stream)
            row["stats_path"] = str(target)
    except Exception as exc:
        barrier.abort()
        row["success"] = False
        row["error"] = f"{type(exc).__name__}: {exc}"
        row["drain_progress"] = state.get("drain_progress")
        row["protocol_error_codes"] = state.get("protocol_error_codes", {})
        row["playback_ack_sends"] = state.get("playback_ack_sends", 0)
        client = state.get("client")
        if client is not None:
            row["partial_text"] = "".join(
                str(event.get("delta") or "")
                for event in client.events.events
                if event.get("type") in {"response.output_text.delta", "response.output_audio_transcript.delta"}
            )
            origin = state.get("append_start", 0)
            row["partial_events"] = [
                {"type": event.get("type"), "ms": (stamp - origin) * 1000}
                for event, stamp in zip(client.events.events, client.events.event_received_at_s, strict=True)
                if stamp >= origin
            ]
    return row


async def main(args):
    pcm = read_pcm16_wav(args.input_wav)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a") as output:
        for count in args.concurrency:
            for repetition in range(-args.warmup, args.repetitions):
                barrier = Barrier(count)
                rows = await asyncio.gather(
                    *(
                        trial(
                            args,
                            pcm,
                            barrier,
                            index,
                            args.seed_offset + count * 1000000 + (repetition + args.warmup) * 1000 + index,
                        )
                        for index in range(count)
                    )
                )
                for row in rows:
                    row.update(concurrency=count, repetition=repetition, warmup=repetition < 0)
                complete = all(r["success"] for r in rows)
                seconds = (
                    (
                        max(r["full_input_drain"]["work_complete_monotonic_s"] for r in rows)
                        - min(r["append_start_s"] for r in rows)
                    )
                    if complete
                    else None
                )
                for row in rows:
                    row.update(burst_seconds=seconds, burst_rps=count / seconds if seconds else None)
                    output.write(json.dumps(row) + "\n")
                output.flush()
                print(
                    json.dumps(
                        {
                            "mode": args.mode,
                            "concurrency": count,
                            "repetition": repetition,
                            "successes": sum(row["success"] for row in rows),
                            "attempts": count,
                        }
                    ),
                    flush=True,
                )
                if any(not row["success"] for row in rows):
                    raise RuntimeError("Native burst failed; retain raw rows and fix correctness before sweeping")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", required=True)
    parser.add_argument("--input-wav", type=Path, required=True)
    parser.add_argument("--input-images", type=Path, nargs="*", default=[])
    parser.add_argument("--ref-audio", type=Path)
    parser.add_argument("--thinker-only", action="store_true")
    parser.add_argument("--instructions", default="Streaming Omni Conversation.")
    parser.add_argument("--save-audio", action="store_true")
    parser.add_argument("--thinker-stage", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=600)
    asyncio.run(main(parser.parse_args()))
