"""Summarize only complete matched process runs; keep rejected cases visible."""
import argparse
import json
import math
import re
import statistics
import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

CONTRASTS=[
    ('CPU preprocessing, rotation off', 'combined_baseline', 'combined_cpu'),
    ('CPU preprocessing, rotation on', 'combined_rotation', 'combined_cpu_rotation'),
    ('Rotation, CPU preprocessing off', 'combined_baseline', 'combined_rotation'),
    ('Rotation, CPU preprocessing on', 'combined_cpu', 'combined_cpu_rotation'),
    ('CPU + rotation versus baseline', 'combined_baseline', 'combined_cpu_rotation')]

def values(rows,key):
    return [float(row[key]) for row in rows if isinstance(row.get(key),(int,float))
            and not isinstance(row[key],bool) and math.isfinite(row[key]) and row[key]>=0]

def distribution(data):
    return {"samples":len(data),"mean":statistics.mean(data) if data else None,
            "p99":float(np.percentile(data,99)) if data else None}

def read_arm(root,round_number,case,concurrency):
    base=root/"runs"/f"round{round_number}"/case
    point=base/f"c{concurrency}"
    assert (point/"validated.json").exists(),"point did not pass completion checks"
    assert (base/"gate_passed.json").exists()
    point_finished=(point/"validated.json").stat().st_mtime
    process_accepted=(base/"accepted.json").exists()
    if not process_accepted:
        later_error=json.loads((base/"error.json").read_text())
        assert point_finished < later_error["time"],"point was not complete before process failure"
    assert process_accepted, "accept only whole successful processes in this experiment"
    proof=json.loads((base/"features_exercised.json").read_text())
    manifest=json.loads((root/"profiles/manifest.json").read_text())
    expected=next(c for c in manifest["cases"] if c["name"]==case)
    assert proof["early_cpu_preprocessing"] == expected["early_cpu_preprocessing"]
    assert proof["local_pd_rotation"] == expected["local_pd_rotation"]
    assert proof["encoder_staging"] is False
    cleanup=json.loads((base/"cleanup.json").read_text())
    assert not cleanup["forced"] and not cleanup["survivors"]
    mps_cleanup=json.loads((base/"mps_cleanup.json").read_text())
    assert not mps_cleanup["survivors"] and not mps_cleanup.get("errors")
    text=(base/"server.log").read_text(errors="replace")
    plain=re.sub(r"\x1b\[[0-9;]*m","",text)
    zone=timezone(timedelta(hours=8))
    year=datetime.fromtimestamp(point_finished,zone).year
    for day,clock in re.findall(r"(\d\d-\d\d) (\d\d:\d\d:\d\d).*encountered a fatal error",plain):
        fatal=datetime.fromisoformat(f"{year}-{day}T{clock}+08:00").timestamp()
        assert point_finished < fatal,"worker crashed before point completion"
    workers=set(map(int,re.findall(r"StageEngineCoreProc_stage\d+_replica\d+ pid=(\d+)",text)))
    assert len(workers)==4,(case,round_number,"worker cohort changed",workers)
    placement=json.loads((base/"placement.json").read_text())
    assert workers==set(placement["workers"].values()),(case,"initial worker cohort changed")
    if process_accepted:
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
    preemption_path=base/"preemptions.json"
    preemptions=json.loads(preemption_path.read_text()) if preemption_path.exists() else {
        "before":None,"after":None,"note":"whole-process after snapshot unavailable after later failure"}
    return {"result":result,"preemptions":preemptions,"later_process_failed":not process_accepted,
            "path":str(base/f"c{concurrency}/metrics.json"),
            "identity":json.loads((base/"runtime_identity.json").read_text()),
            "placement":placement,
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
               "preemptions":arm["preemptions"],"later_process_failed":arm["later_process_failed"]} for arm in arms])
    if all(arm["quality"] is not None for arm in arms):
        summary["quality"]={"status":"complete","samples":sum(arm["quality"]["samples"] for arm in arms),
            "mean_all_success":statistics.mean(arm["quality"]["mean_all_success"] for arm in arms),
            "per_run_means":[arm["quality"]["mean_all_success"] for arm in arms]}
    else:
        summary["quality"]={"status":"pending"}
    return summary

def change(new,old):
    return 100*(new/old-1) if new is not None and old is not None and old>0 else None


def paired_busy(left,right):
    """Keep unavailable stats missing and compare the same clip/response slots."""
    off_values,on_values,coverage=[],[],[]
    for index,(a,b) in enumerate(zip(left,right,strict=True),1):
        tables=[]
        for arm in (a,b):
            table={}
            for row in arm['result']['duplex_request_metrics']:
                key=(row['sample_id'],row['request_index'])
                assert key not in table,(arm['path'],'duplicate response key',key)
                table[key]=row.get('busy_rtf')
            tables.append(table)
        off,on=tables
        valid=lambda value:isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) and value>=0
        common=sorted(key for key in off.keys() & on.keys() if valid(off[key]) and valid(on[key]))
        off_values.extend(off[key] for key in common)
        on_values.extend(on[key] for key in common)
        coverage.append({'matched_run_index':index,'paired_responses':len(common),
            'off_unavailable':[list(key) for key,value in off.items() if not valid(value)],
            'on_unavailable':[list(key) for key,value in on.items() if not valid(value)]})
    before,after=distribution(off_values),distribution(on_values)
    return {'off':before,'on':after,'change_pct':change(after['mean'],before['mean']),'coverage':coverage}
