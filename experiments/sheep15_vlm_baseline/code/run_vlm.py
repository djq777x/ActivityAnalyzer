"""Run VLM requests for Dense / Uniform / TES-V2 on Sheep15 blocks (resumable)."""
import argparse
import base64
import hashlib
import json
import os
import re
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (BEHAVIOR_DESC, BLOCK_WINDOWS, CLASSES, FRAME_DIR, FRAME_OFFSETS, K_LABEL, K_OF,
                    LOG_DIR, N_BLOCKS, RESULT_DIR, ROOT, load_config, load_sampling, load_videos,
                    valid_windows_by_video)
from vlm_parse import parse_response

UNIFIED = ("你是一名羊群行为监控分析助手。根据提供的视频片段和对应时间戳，分析指定ROI内是否存在目标行为。"
           "只依据实际观察到的图像作答，不得编造未观察时段的行为，不得把连续行为因片段切分而重复计数。"
           "输出JSON，包含是否发生（是/否/证据不足）、行为事件起止时间、可确认的事件数量、置信度、证据时间戳和不确定原因。"
           "若证据不足以确定完整视频的事件数量，明确说明无法确认。")
PROMPT_VERSION = "v1-json-fields-20261223"

write_lock = threading.Lock()


@lru_cache(maxsize=1500)
def data_uri(path):
    with open(path, "rb") as f:
        return "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()


def build_requests(videos=None, methods=("Dense", "Uniform", "TES-V2")):
    """Return list of request dicts for all selected blocks."""
    vids = load_videos()
    valid = valid_windows_by_video()
    sampling = load_sampling()
    reqs = []
    for video in sorted(vids):
        if videos and video not in videos:
            continue
        cam = vids[video]["camera"]
        for behavior in CLASSES:
            for method in methods:
                if method == "Dense":
                    budget, k = "100%", None
                    sel = set(valid[video])
                else:
                    for k in (12, 24, 48):
                        budget = K_LABEL[k]
                        ids = [w for w in sampling.get((video, behavior, method, k), []) if w in set(valid[video])]
                        sel = set(ids)
                        reqs.extend(_blocks(video, cam, behavior, method, budget, k, sel, valid[video]))
                    continue
                reqs.extend(_blocks(video, cam, behavior, method, budget, k, sel, valid[video]))
    return reqs


def _blocks(video, cam, behavior, method, budget, k, sel, valid_list):
    out = []
    for b in range(N_BLOCKS):
        ws = [w for w in sorted(sel) if w // BLOCK_WINDOWS == b and w in set(valid_list)]
        if not ws:
            continue
        rid = f"{video}|{behavior}|{method}|{budget}|b{b}"
        out.append({"id": rid, "video": video, "camera": cam, "behavior": behavior, "method": method,
                    "budget": budget, "k": k, "block": b, "block_start": b * 30.0, "block_end": (b + 1) * 30.0,
                    "windows": ws})
    return out


def build_payload(req):
    cfg = load_config()
    content = []
    frame_times = []
    missing = []
    for w in req["windows"]:
        for ki, off in enumerate(FRAME_OFFSETS):
            t = w * 5.0 + off
            path = FRAME_DIR / req["video"] / f"w{w:03d}_{ki}.jpg"
            if not path.exists():
                missing.append(str(path))
                continue
            frame_times.append(round(t, 2))
            content.append({"type": "text", "text": f"窗口{w}（{w*5}-{w*5+5}秒） 第{ki+1}帧 时间戳 {t:.1f}s"})
            content.append({"type": "image_url", "image_url": {"url": data_uri(str(path))}})
    ws_text = "、".join(f"窗口{w}（{5*w}-{5*w+5}秒）" for w in req["windows"])
    prompt = (UNIFIED + "\n\n"
              f"本次任务：视频 {req['video']}，目标行为：{BEHAVIOR_DESC[req['behavior']]}。\n"
              f"观察范围：{req['block_start']:.0f}-{req['block_end']:.0f} 秒内实际观察到的时间窗口为 {ws_text}；"
              "未列出的窗口未观察，不得推断或编造。红色多边形线为指定ROI，只分析线内区域的羊只。\n"
              "请只针对上述已观察窗口作答，严格只输出一个JSON对象，字段固定为："
              '{"是否发生":"是/否/证据不足","行为事件起止时间":[[开始秒,结束秒]],"可确认的事件数量":整数,'
              '"置信度":0到1,"证据时间戳":[时间戳],"不确定原因":""}。'
              "起止时间用视频绝对秒（从视频开头计）；证据时间戳从上面给出的帧时间戳中选取。"
              "若目标行为只在部分窗口出现，请给出对应起止时间；若只在一帧看到，起止可取该帧所在5秒窗口的起止；"
              "若画面过小、遮挡或无法看清，请填“证据不足”并说明。不要输出JSON以外的文字。")
    content.append({"type": "text", "text": prompt})
    payload = {"stream": True, "temperature": 0, "max_tokens": cfg["max_tokens"], "model": cfg["model"],
               "messages": [{"role": "user", "content": content}],
               "chat_template_kwargs": {"enable_thinking": False}}
    return payload, frame_times, missing, prompt


def call_once(payload, url, headers, timeout=240):
    t0 = time.time()
    r = requests.post(url, headers=headers, json=payload, timeout=timeout, stream=True)
    status = r.status_code
    text, usage, err = "", None, None
    if status != 200:
        body = r.text[:500]
        return status, "", None, f"HTTP_{status}:{body}", round(time.time() - t0, 3)
    try:
        for line in r.iter_lines(decode_unicode=False):
            if not line or not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            try:
                j = json.loads(data.decode("utf-8"))
            except Exception:
                continue
            if "error" in j:
                err = str(j["error"])[:300]
                break
            ch = j.get("choices") or []
            if ch and ch[0].get("delta", {}).get("content"):
                text += ch[0]["delta"]["content"]
            if j.get("usage"):
                usage = j["usage"]
    except Exception as e:
        err = f"STREAM_ERROR:{type(e).__name__}:{str(e)[:200]}"
    return status, text, usage, err, round(time.time() - t0, 3)


def run_one(req, cfg):
    url = os.environ["WORKBUDDY_VLM_CHAT_URL"]
    tok = os.environ["WORKBUDDY_VLM_AUTH_TOKEN"]
    ctx = os.environ["WORKBUDDY_VLM_CONTEXT"]
    headers = {"Authorization": "Bearer " + tok, "X-WorkBuddy-MCP-Context": ctx, "Content-Type": "application/json"}
    payload, frame_times, missing, prompt = build_payload(req)
    attempts = []
    raw, usage, status, err = "", None, None, None
    for attempt in range(1, 4):
        t0 = time.time()
        try:
            status, raw, usage, err, lat = call_once(payload, url, headers)
        except Exception as e:
            status, raw, usage, err, lat = None, "", None, f"EXCEPTION:{type(e).__name__}:{str(e)[:200]}", round(time.time() - t0, 3)
        attempts.append({"attempt": attempt, "status": status, "latency_s": lat, "error": err})
        with write_lock:
            with open(LOG_DIR / "vlm_attempts.jsonl", "a", encoding="utf-8") as fa:
                fa.write(json.dumps({"id": req["id"], "attempt": attempt, "status": status, "latency_s": lat,
                                     "error": err, "ts": datetime.now(timezone.utc).isoformat()}, ensure_ascii=False) + "\n")
        if status == 200 and raw and not err:
            break
        if status not in (None, 429, 500, 502, 503, 504) and not (err and err.startswith("EXCEPTION")):
            break
        time.sleep(2 * attempt)
    parsed = parse_response(raw) if raw else {"parse_ok": False, "presence": None, "events": [], "count": None,
                                              "confidence": None, "evidence": [], "uncertainty": "", "parse_note": "empty"}
    ok = bool(status == 200 and raw and parsed.get("parse_ok"))
    rec = dict(req)
    rec.update({"prompt_version": PROMPT_VERSION, "model": cfg["model"], "frame_times": frame_times,
                "n_frames": len(frame_times), "missing_frames": missing, "request_sha256": hashlib.sha256(
                    json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest(),
                "prompt": prompt, "attempts": attempts, "latency_s": sum(a["latency_s"] for a in attempts),
                "final_latency_s": attempts[-1]["latency_s"], "http_status": status, "error": err,
                "raw_text": raw, "usage": usage, "parsed": parsed, "parse_ok": bool(parsed.get("parse_ok")),
                "status": "ok" if ok else ("parse_failed" if status == 200 and raw else "request_failed"),
                "finished_at": datetime.now(timezone.utc).isoformat()})
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="*", default=None)
    ap.add_argument("--methods", nargs="*", default=["Dense", "Uniform", "TES-V2"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    cfg = load_config()
    reqs = build_requests(set(args.videos) if args.videos else None, tuple(args.methods))
    out_path = RESULT_DIR / "vlm_responses.jsonl"
    done = set()
    if out_path.exists():
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line)["id"])
                except Exception:
                    pass
    todo = [r for r in reqs if r["id"] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"total requests {len(reqs)} done {len(done)} todo {len(todo)} workers {args.workers}", flush=True)
    t0 = time.time()
    n_ok = 0
    with open(out_path, "a", encoding="utf-8") as fout:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(run_one, r, cfg): r for r in todo}
            for i, fut in enumerate(as_completed(futs), 1):
                try:
                    rec = fut.result()
                except Exception:
                    rec = dict(futs[fut])
                    rec.update({"status": "runner_exception", "error": traceback.format_exc()[:500], "raw_text": ""})
                with write_lock:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                n_ok += rec.get("status") == "ok"
                if i % 50 == 0 or i == len(todo):
                    el = time.time() - t0
                    print(f"[{i}/{len(todo)}] ok={n_ok} ok_rate={n_ok/i:.3f} elapsed={el:.0f}s rate={i/el:.2f}/s", flush=True)
    print("finished", flush=True)


if __name__ == "__main__":
    main()
