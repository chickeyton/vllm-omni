"""Response-required diagnostic; a listen-only session is not speech validation."""

import asyncio
import contextlib
import json
import time
from pathlib import Path

import benchmark_native as benchmark

ROOT = Path("/workspace/ngngaifai/minicpm_test_20261124")
PLAN = json.loads((ROOT / "live_plan.json").read_text())
SOURCE = Path(PLAN["source"])
JOB = ROOT / PLAN["job"]
THINKER_ONLY = "thinker_only" in PLAN.get("profile", "")


class DiagnosticClient(benchmark.BASE_CLIENT):
    async def send(self, event):
        if event.get("type") == "session.update":
            event["session"]["max_output_tokens"] = 20
            if THINKER_ONLY:
                event["session"]["modalities"] = ["text"]
                event["session"].pop("ref_audio", None)
        if event.get("type") == "input_audio_buffer.append":
            self.input_started = getattr(self, "input_started", time.monotonic())
        await super().send(event)


async def main():
    model = "/workspace/models/MiniCPM-o-4_5"
    url = benchmark.runner.build_realtime_url("ws://127.0.0.1:19064/v1/duplex", model, autostart=False)
    client = DiagnosticClient(url)
    result = {"api": "/v1/duplex", "purpose": "response-required short-input correctness", "success": False}
    async with client:
        reference = None
        if not THINKER_ONLY:
            reference = benchmark.runner.PreparedReferenceAudio.from_path(Path(model) / "assets/HT_ref_audio.wav")
        await client.configure(
            model,
            ref_audio=reference.data_url if reference else None,
            instructions="Streaming Omni Conversation.",
            temperature=0,
            idle_timeout_s=180,
        )
        await benchmark.runner.wait_for(
            lambda: client.events.count("session.updated") > 0, timeout_s=30, label="session.updated"
        )

        async def maintain():
            while True:
                await client.acknowledge_playback()
                await asyncio.sleep(0.25)

        ack = asyncio.create_task(maintain())
        padding = None
        try:
            pcm = benchmark.read_pcm16_wav(SOURCE / "tests/assets/minicpmo_4_5/response_required_16k.wav")
            await client.stream_av_units(benchmark.native_av_units(pcm, ()), realtime=False)
            await client.commit()

            async def pad():
                while True:
                    await client.append_silence(1000)
                    await asyncio.sleep(1)

            padding = asyncio.create_task(pad())
            deadline = time.monotonic() + 90
            target = None
            required_types = (
                {"response.output_text.delta", "response.text.delta"}
                if THINKER_ONLY
                else {"response.output_audio.delta", "response.audio.delta"}
            )
            while time.monotonic() < deadline:
                client.raise_if_reader_stopped()
                errors = [event for event in client.events.events if event.get("type") == "error"]
                if errors:
                    raise RuntimeError(str(errors[-1]))
                for event in client.events.events:
                    if event.get("type") in required_types and event.get("delta"):
                        target = target or event.get("response_id")
                if target and client.events.response_is_done(target):
                    result["success"] = True
                    break
                await asyncio.sleep(0.05)
            if not result["success"]:
                result["error"] = "No output-bearing response completed within 90 seconds; listen-only is insufficient"
        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            for task in (ack, padding):
                if task is not None:
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, ConnectionError):
                        await task
            result["events"] = client.events.events
            result["audio_bytes"] = sum(len(client.events.audio_bytes(rid)) for rid in client.events.response_ids)
            result["text"] = "".join(
                str(e.get("delta") or "") for e in client.events.events if e.get("type") == "response.output_text.delta"
            )
            result["timed_events"] = [
                {"type": e.get("type"), "ms": (stamp - client.input_started) * 1000}
                for e, stamp in zip(client.events.events, client.events.event_received_at_s, strict=True)
                if stamp >= client.input_started
            ]
            (JOB / "response_required_probe.json").write_text(json.dumps(result, default=str))
            print(
                json.dumps(
                    {key: value for key, value in result.items() if key not in {"events", "timed_events"}}, default=str
                ),
                flush=True,
            )
            with contextlib.suppress(Exception):
                await client.close_session()


asyncio.run(main())
