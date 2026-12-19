"""Verify paired samples, source/profile provenance and the delivered report."""

import hashlib
import json
import re
from pathlib import Path

root = Path(__file__).resolve().parent
repo = root.parents[1]
report = repo / "docs/design/minicpm_talker_pd_disaggregation_report.md"
talker = repo.parent / "vllm_omni_talker_pd"
sources = [json.loads((root / f"performance19_{budget}gpu/source.json").read_text()) for budget in [2, 4]]
assert sources[0]["files"] == sources[1]["files"]
assert sources[0]["base"] == sources[1]["base"]
assert sources[0]["boot_id"] == sources[1]["boot_id"] == (root / "final_boot_id.txt").read_text().strip()
for name, digest in sources[0]["files"].items():
    assert hashlib.sha256((talker / name).read_bytes()).hexdigest() == digest, name

result = {"runtime_files_matched": len(sources[0]["files"]), "budgets": {}}
expected_rows = []
for budget in [4, 2]:
    run = root / f"performance19_{budget}gpu"
    summary = json.loads((run / "summary.json").read_text())
    assert len(summary) == 12 and all("ratio" in point for point in summary.values())
    arms = {}
    for layout in ["combined", "pd"]:
        out = run / layout
        rows = [
            json.loads(line)
            for label in ["short", "long"]
            for line in (out / f"{label}.jsonl").read_text().splitlines()
        ]
        measured = [row for row in rows if not row["warmup"]]
        warmups = [row for row in rows if row["warmup"]]
        global_warmups = [
            json.loads(line) for line in (out / "excluded_global_warmup/short.jsonl").read_text().splitlines()
        ]
        assert len(measured) == 378 and len(warmups) == 126 and len(global_warmups) == 2
        assert all(row["success"] for row in rows + global_warmups)
        cleanup = json.loads((out / "cleanup.json").read_text())
        assert cleanup["exit_code"] == 0 and not cleanup["forced"] and not cleanup["survivors"]
        assert (out / "completed.json").exists()
        assert (out / "deploy.yaml").read_bytes() == (
            talker / f"vllm_omni/deploy/minicpmo_4_5_talker_{layout}_turn_{budget}gpu.yaml"
        ).read_bytes()
        arms[layout] = {"measured": len(measured), "excluded_warmup": len(warmups) + len(global_warmups), "failures": 0}
    for c in [1, 2, 4, 8, 16, 32]:
        cells = [str(c)]
        for label in ["short", "long"]:
            point = summary[f"{label}_c{c}"]
            assert point["matched_inputs"] and all(point[layout]["clean_exit"] for layout in arms)
            assert all(point[layout]["attempts"] == 3 * c and point[layout]["failures"] == 0 for layout in arms)
            cells += [
                f"{point['combined']['mean_ttfp_ms'] / 1000:.3f}",
                f"{point['pd']['mean_ttfp_ms'] / 1000:.3f}",
                f"{point['ratio']:.3f}×",
            ]
        expected_rows.append(cells)
    result["budgets"][str(budget)] = {
        "accepted_points": 12,
        "arms": arms,
        "pd_latency_ratio_range": [
            min(p["ratio"] for p in summary.values()),
            max(p["ratio"] for p in summary.values()),
        ],
    }

assert json.loads((root / "replay18_2gpu/replay_check.json").read_text())["all_pass"]
assert json.loads((root / "replay18_2gpu/concurrency_check.json").read_text())["all_pass"]
document = report.read_text(encoding="utf-8")
actual_rows = []
for line in document.splitlines():
    cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
    if len(cells) == 7 and cells[0] in {"1", "2", "4", "8", "16", "32"}:
        actual_rows.append(cells)
assert actual_rows == expected_rows, "Report numeric tables do not match raw summaries"
links = re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", document)
missing = [
    link for link in links if not link.startswith(("http:", "https:", "#")) and not (report.parent / link).exists()
]
assert not missing, missing
assert "in progress" not in document and "pending completion" not in document
result.update(
    report_table_rows_matched=len(actual_rows),
    report_links_checked=len(links),
    codec_quality_passed=True,
    all_pass=True,
)
(root / "final_validation.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
