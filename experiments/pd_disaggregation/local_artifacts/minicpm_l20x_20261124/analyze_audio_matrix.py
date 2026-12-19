"""Summarize complete bursts; retain failed and unfinished populations explicitly."""

import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
summary = []
paired = []
for api in ("http", "native"):
    populations = {}
    for layout in ("combined", "pd", "epd"):
        name = (
            f"http_turn_{layout}{dict(combined=28, pd=29, epd=30)[layout]}"
            if api == "http"
            else {
                "combined": "native_audio_lane/native_combined29_audio",
                "pd": "native_pd33_audio",
                "epd": "native_audio_lane/native_epd33_audio",
            }[layout]
        )
        job = ROOT / name
        raw = job / ("http_latency.jsonl" if api == "http" else "native_response_latency.jsonl")
        rows = [json.loads(line) for line in raw.read_text(encoding="utf8").splitlines()] if raw.exists() else []
        excluded = api == "native" and (job / "overlapped_short_exclusion.json").exists()
        # Keep attempted/success counts, but never promote this mixed-load run
        # into the matched performance or paired-comparison population.
        populations[layout] = [] if excluded else rows
        for workload in ("short", "long"):
            for concurrency in (1, 2, 4, 8, 16, 32):
                selected = [r for r in rows if r["mode"] == f"{layout}_{workload}" and r["concurrency"] == concurrency]
                warm = [r for r in selected if r["warmup"]]
                measured = [r for r in selected if not r["warmup"]]
                valid = [
                    r for r in measured if r["success"] and r.get("ttfp_ms") is not None and r.get("audio_bytes", 0) > 0
                ]
                accepted = (
                    not excluded
                    and len(valid) == 3 * concurrency == len(measured)
                    and len(warm) == concurrency
                    and all(r["success"] and r.get("ttfp_ms") is not None and r.get("audio_bytes", 0) > 0 for r in warm)
                )
                summary.append(
                    dict(
                        api="/v1/chat/completions" if api == "http" else "/v1/duplex",
                        session_mode="turn" if api == "http" else "duplex",
                        layout=layout,
                        deployment=name,
                        excluded_reason="overlapped correctness probe" if excluded and selected else None,
                        workload=workload,
                        concurrency=concurrency,
                        accepted=accepted,
                        measured_attempts=len(measured),
                        measured_successes=sum(r["success"] for r in measured),
                        measured_audio_responses=len(valid),
                        warmup_attempts=len(warm),
                        warmup_successes=sum(r["success"] for r in warm),
                        mean_ttfp_ms=round(statistics.mean(r["ttfp_ms"] for r in valid), 2) if accepted else None,
                        conditional_responder_mean_ms=round(statistics.mean(r["ttfp_ms"] for r in valid), 2)
                        if valid and not excluded
                        else None,
                        mean_after_upload_ms=round(statistics.mean(r["ttfp_after_upload_ms"] for r in valid), 2)
                        if accepted and api == "http"
                        else None,
                        prompt_token_counts=sorted(
                            {
                                r.get("usage", {}).get("prompt_tokens")
                                for r in measured
                                if r.get("usage", {}).get("prompt_tokens") is not None
                            }
                        ),
                        errors=sorted({str(r.get("error", ""))[:300] for r in selected if not r["success"]}),
                    )
                )
    keyed = {
        layout: {(r["mode"].split("_", 1)[1], r["concurrency"], r["repetition"], r["session"]): r for r in rows}
        for layout, rows in populations.items()
    }
    for layout in ("pd", "epd"):
        for key in sorted(keyed["combined"].keys() & keyed[layout].keys()):
            left, right = keyed["combined"][key], keyed[layout][key]
            paired.append(
                dict(
                    api=api,
                    split=layout,
                    key=key,
                    audio_identical=left.get("input_sha256") == right.get("input_sha256"),
                    http_body_identical=(left.get("body_sha256") == right.get("body_sha256"))
                    if api == "http"
                    else None,
                    images_identical=(left.get("input_image_sha256") == right.get("input_image_sha256"))
                    if api == "native"
                    else None,
                )
            )
(ROOT / "audio_matrix_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
(ROOT / "audio_matrix_paired_inputs.json").write_text(json.dumps(paired, indent=2), encoding="utf8")
with (ROOT / "audio_matrix_summary.csv").open("w", newline="", encoding="utf8") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)
lines = []
for api in ("/v1/chat/completions", "/v1/duplex"):
    lines += [
        f"### {api}: mean first-audio latency (ms)",
        "",
        "| Sessions | Short combined | Short PD | Short EPD | Long combined | Long PD | Long EPD |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for concurrency in (1, 2, 4, 8, 16, 32):
        cells = []
        for workload in ("short", "long"):
            for layout in ("combined", "pd", "epd"):
                row = next(
                    r
                    for r in summary
                    if r["api"] == api
                    and r["concurrency"] == concurrency
                    and r["workload"] == workload
                    and r["layout"] == layout
                )
                cells.append(
                    f"{row['mean_ttfp_ms']:,.2f}"
                    if row["accepted"]
                    else "Excluded: overlap"
                    if row.get("excluded_reason")
                    else "Incomplete/failed"
                    if row["measured_attempts"] or row["warmup_attempts"]
                    else "Not measured"
                )
        lines.append("| " + " | ".join([str(concurrency), *cells]) + " |")
    lines += [""]
(ROOT / "audio_matrix_tables.md").write_text("\n".join(lines), encoding="utf8")
print(
    json.dumps(
        {
            "accepted_points": sum(r["accepted"] for r in summary),
            "paired_inputs": len(paired),
            "mismatches": sum(
                not r["audio_identical"] or r["http_body_identical"] is False or r["images_identical"] is False
                for r in paired
            ),
        }
    )
)
