"""Summarize only complete matched process runs; keep rejected cases visible."""
import argparse
import json
import math
import re
import statistics
from pathlib import Path

import numpy as np

CONTRASTS=[("11806 joint staging+rotation","11806_s0_r0","11806_s1_r1"),
           ("11995 encoder child","11995_e0","11995_e1"),
           ("11806 staging, rotation off","11806_s0_r0","11806_s1_r0"),
           ("11806 staging, rotation on","11806_s0_r1","11806_s1_r1"),
           ("11806 rotation, staging off","11806_s0_r0","11806_s0_r1"),
           ("11806 rotation, staging on","11806_s1_r0","11806_s1_r1")]

def values(rows,key):
    return [float(row[key]) for row in rows if isinstance(row.get(key),(int,float))
            and not isinstance(row[key],bool) and math.isfinite(row[key]) and row[key]>=0]

def distribution(data):
    return {"samples":len(data),"mean":statistics.mean(data) if data else None,
            "p99":float(np.percentile(data,99)) if data else None}

def read_arm(root,round_number,case,concurrency):
    base=root/"runs"/f"round{round_number}"/case
    assert (base/"accepted.json").exists()
    cleanup=json.loads((base/"cleanup.json").read_text())
    assert not cleanup["forced"] and not cleanup["survivors"]
    assert not json.loads((base/"mps_cleanup.json").read_text())["survivors"]
    text=(base/"server.log").read_text(errors="replace")
    workers=set(map(int,re.findall(r"StageEngineCoreProc_stage\d+_replica\d+ pid=(\d+)",text)))
    assert len(workers)==4,(case,round_number,"worker cohort changed",workers)
    assert workers<={entry["pid"] for entry in cleanup["owned"]},(case,"missing owned worker")
    result=json.loads((base/f"c{concurrency}/metrics.json").read_text())
    assert result["completed"]==120
    assert result["omni_duplex_eval"]["published"]==120
    assert result["omni_duplex_eval"]["published_with_unfinished_responses"]==0
    assert not result["omni_duplex_eval"]["artifact_errors"]
    assert len(result["duplex_session_metrics"])==120
    assert math.isclose(result["request_throughput"],120/result["duration"],rel_tol=1e-4)
    judge_status=json.loads((root/"judging_status.json").read_text()) if (root/"judging_status.json").exists() else {}
    judge_key=f"round{round_number}/{case}/c{concurrency}"
    quality=None
    if judge_status.get(judge_key,{}).get("accepted"):
        quality=json.loads((root/"judging"/f"round{round_number}"/case/f"c{concurrency}_summary.json").read_text())["pr"]
        assert quality["samples"]==120 and 0<=quality["mean_all_success"]<=1
    return {"result":result,"preemptions":json.loads((base/"preemptions.json").read_text()),
            "path":str(base/f"c{concurrency}/metrics.json"),
            "identity":json.loads((base/"runtime_identity.json").read_text()),
            "placement":json.loads((base/"placement.json").read_text()),
            "environment":json.loads((base/"environment.json").read_text()),"quality":quality}

def combine(arms):
    requests=[row for arm in arms for row in arm["result"]["duplex_request_metrics"]]
    sessions=[row for arm in arms for row in arm["result"]["duplex_session_metrics"]]
    elapsed=sum(arm["result"]["duration"] for arm in arms)
    total=sum(arm["result"]["completed"] for arm in arms)
    audio_durations=values(sessions,"stream_audio_duration_ms")
    stats=[row["server_stats"] for row in sessions if isinstance(row.get("server_stats"),dict)
           and all(key in row["server_stats"] for key in ("dropped_turns","dropped_spans"))]
    names={"append_first_audio_ms":"client_ttfp_ms","client_rtf":"client_rtf","busy_rtf":"busy_rtf"}
    summary={name:distribution(values(requests,key)) for name,key in names.items()}
    summary.update(stream_start_first_audio_ms=distribution(values(sessions,"stream_ttfp_ms")),
        sessions=total,request_rows=len(requests),timed_seconds=elapsed,paced_session_rps=total/elapsed,
        sessions_with_audio=sum(row.get("client_ttfp_ms",{}).get("count",0)>0 for row in sessions),
        output_audio_coverage_sessions=len(audio_durations),
        output_audio_seconds=sum(audio_durations)/1000 if len(audio_durations)==len(sessions) else None,
        stats_counter_coverage_sessions=len(stats),
        dropped_stats_turns=sum(row["dropped_turns"] for row in stats) if len(stats)==len(sessions) else None,
        dropped_stats_spans=sum(row["dropped_spans"] for row in stats) if len(stats)==len(sessions) else None,
        runs=[{"path":arm["path"],"rps":arm["result"]["request_throughput"],
               "append_first_audio_ms":arm["result"].get("mean_duplex_client_ttfp_ms"),
               "preemptions":arm["preemptions"]} for arm in arms])
    if all(arm["quality"] is not None for arm in arms):
        summary["quality"]={"status":"complete","samples":sum(arm["quality"]["samples"] for arm in arms),
            "mean_all_success":statistics.mean(arm["quality"]["mean_all_success"] for arm in arms),
            "per_run_means":[arm["quality"]["mean_all_success"] for arm in arms]}
    else:
        summary["quality"]={"status":"pending"}
    return summary

def change(new,old):
    return 100*(new/old-1) if new is not None and old is not None and old>0 else None

def summarize(root):
    status=json.loads((root/"suite_status.json").read_text()) if (root/"suite_status.json").exists() else {}
    report={"api":"native /v1/realtime?duplex=1 (alias /v1/duplex)","scope":"complete MiniCPM-o4.5 pipeline",
            "serving_gpu_budget":1,"comparisons":[],"case_status":status,
            "quality_evaluation":"pending; no unqualified quality-preserving speedup claim"}
    for name,control,candidate in CONTRASTS:
        rounds=[r for r in (1,2) if all(status.get(f"round{r}/{c}",{}).get("accepted") for c in (control,candidate))]
        if not rounds:
            continue
        for concurrency in (16,32):
            left=[read_arm(root,r,control,concurrency) for r in rounds]
            right=[read_arm(root,r,candidate,concurrency) for r in rounds]
            for a,b in zip(left,right,strict=True):
                assert a["placement"]["gpu_uuid"]==b["placement"]["gpu_uuid"],"different physical GPU in matched pair"
                for key in ("boot_id","source_commit","harness_sha256","owner_sha256","mps_helper_sha256"):
                    assert a["identity"][key]==b["identity"][key],(name,key)
                for key in ("HF_HOME","VIRTUAL_ENV","PYTHONPATH","CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"):
                    assert a["environment"][key]==b["environment"][key],(name,key)
            off,on=combine(left),combine(right)
            report["comparisons"].append({"name":name,"control":control,"candidate":candidate,
                "concurrency":concurrency,"rounds":rounds,"both_start_orders":len(rounds)==2,
                "off":off,"on":on,"rps_change_pct":change(on["paced_session_rps"],off["paced_session_rps"]),
                "append_first_audio_change_pct":change(on["append_first_audio_ms"]["mean"],off["append_first_audio_ms"]["mean"]),
                "stream_first_audio_change_pct":change(on["stream_start_first_audio_ms"]["mean"],off["stream_start_first_audio_ms"]["mean"]),
                "busy_rtf_change_pct":change(on["busy_rtf"]["mean"],off["busy_rtf"]["mean"])})
    if report["comparisons"] and all(p[a]["quality"]["status"]=="complete" for p in report["comparisons"] for a in ("off","on")):
        report["quality_evaluation"]="PR correction judging complete for plotted comparisons; waveform WER not evaluated"
    return report

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    result=summarize(args.root)
    args.output.write_text(json.dumps(result,indent=2))
    print({"matched_points":len(result["comparisons"]),"recorded_arms":len(result["case_status"])})
