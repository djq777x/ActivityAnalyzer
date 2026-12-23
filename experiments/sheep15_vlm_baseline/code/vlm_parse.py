"""Tolerant parser for VLM responses (JSON or key-value text)."""
import json
import re

PRESENCE_KEYS = ["是否发生", "是否出现", "是否存在", "present", "label", "answer", "结果", "存在", "判断"]
EVENT_KEYS = ["行为事件起止时间", "事件起止时间", "行为事件区间", "行为事件", "事件时间段", "事件起止", "intervals", "events", "区间"]
COUNT_KEYS = ["可确认的事件数量", "可确认事件数量", "事件数量", "事件个数", "count", "event_no", "数量"]
CONF_KEYS = ["置信度", "confidence", "置信"]
EVI_KEYS = ["证据时间戳", "证据时间点", "证据时间", "evidence_timepoint", "evidence_timestamps", "evidence", "timestamps"]
UNC_KEYS = ["不确定原因", "不确定说明", "不确定", "uncertainty", "reason", "说明"]


def _first(d, keys):
    for k in keys:
        if k in d:
            return d[k]
    # case-insensitive / substring match
    for k, v in d.items():
        kl = str(k).lower()
        for want in keys:
            if want.lower() in kl or kl in want.lower():
                return v
    return None


def norm_presence(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return "是" if v else "否"
    s = str(v).strip()
    low = s.lower()
    if any(x in s for x in ["证据不足", "无法判断", "无法确认", "不确定", "不清楚", "不能确定", "无法确定", "看不清楚"]):
        return "证据不足"
    if any(x in low for x in ["insufficient", "uncertain", "unknown", "unclear"]):
        return "证据不足"
    if s[:1] in ("是", "有") or low in ("yes", "true", "1", "present"):
        return "是"
    if s[:1] in ("否", "无", "没") or low in ("no", "false", "0", "absent"):
        return "否"
    if "是" in s[:4]:
        return "是"
    if "否" in s[:4]:
        return "否"
    return None


def _num(x):
    try:
        return float(str(x).strip().replace("秒", "").replace("s", ""))
    except Exception:
        return None


def norm_events(v):
    out = []
    if v is None:
        return out
    if isinstance(v, dict):
        # single event object
        s = _first(v, ["start", "start_time", "开始", "开始时间", "起"])
        e = _first(v, ["end", "end_time", "结束", "结束时间", "止"])
        if s is not None and e is not None:
            a, b = _num(s), _num(e)
            if a is not None and b is not None:
                out.append((min(a, b), max(a, b)))
            return out
        for vv in v.values():
            out.extend(norm_events(vv))
        return out
    if isinstance(v, (list, tuple)):
        if len(v) == 2 and all(isinstance(x, (int, float, str)) and _num(x) is not None for x in v):
            a, b = _num(v[0]), _num(v[1])
            out.append((min(a, b), max(a, b)))
            return out
        if len(v) == 1 and isinstance(v[0], (int, float)):
            t = _num(v[0])
            if t is not None:
                out.append((t, t))
            return out
        for item in v:
            out.extend(norm_events(item))
    return out


def _find_json(text):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except Exception:
        pass
    # first balanced {...}
    start = text.find("{")
    if start >= 0:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            else:
                if c == '"':
                    in_str = True
                elif c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0:
                        cand = text[start:i + 1]
                        try:
                            return json.loads(cand)
                        except Exception:
                            try:
                                return json.loads(re.sub(r",\s*([}\]])", r"\1", cand))
                            except Exception:
                                return None
    return None


def parse_response(raw):
    raw = (raw or "").strip()
    res = {"parse_ok": False, "presence": None, "events": [], "count": None, "confidence": None,
           "evidence": [], "uncertainty": "", "parse_note": ""}
    obj = _find_json(raw)
    if isinstance(obj, list) and obj and isinstance(obj[0], dict):
        # Some responses return list of per-behavior objects; pick first/most relevant
        obj = obj[0]
    if isinstance(obj, dict):
        pv = _first(obj, PRESENCE_KEYS)
        res["presence"] = norm_presence(pv)
        if res["presence"] is None and pv is not None:
            s = str(pv).strip()
            if any(x in s for x in ["负样本", "负例", "无目标", "无该行为", "未发生", "未出现", "不存在", "negative", "background", "event", "frame"]):
                res["presence"] = "否"
            elif any(x in s for x in ["采食", "吃", "站立", "行走", "躺", "卧", "eating", "feeding", "standing", "walking", "lying"]):
                res["presence"] = "是"
            elif s in ("无", "空", "none", "null"):
                res["presence"] = "否"
        if res["presence"] is None:
            # detection-style positive event output (label/type + event_no/start/end)
            eno = _first(obj, ["event_no", "事件编号", "event_id"])
            try:
                eno_i = int(float(eno)) if eno is not None else None
            except Exception:
                eno_i = None
            has_span = _first(obj, ["start_time", "start", "开始", "开始时间"]) is not None and _first(obj, ["end_time", "end", "结束", "结束时间"]) is not None
            if (eno_i is not None and eno_i > 0) or (has_span and eno_i != 0):
                res["presence"] = "是"
            elif eno_i == 0:
                res["presence"] = "否"
        ev = _first(obj, EVENT_KEYS)
        res["events"] = norm_events(ev)
        if not res["events"]:
            sv = _first(obj, ["start_time", "start", "开始时间", "开始"])
            evv = _first(obj, ["end_time", "end", "结束时间", "结束"])
            if sv is not None and evv is not None:
                a, b = _num(sv), _num(evv)
                if a is not None and b is not None:
                    res["events"] = [(min(a, b), max(a, b))]
        cv = _first(obj, COUNT_KEYS)
        if cv is not None:
            try:
                res["count"] = int(float(cv))
            except Exception:
                res["count"] = None
        conf = _num(_first(obj, CONF_KEYS))
        res["confidence"] = max(0.0, min(1.0, conf)) if conf is not None else None
        evi = _first(obj, EVI_KEYS)
        if isinstance(evi, (list, tuple)):
            res["evidence"] = [x for x in (_num(t) for t in evi) if x is not None]
        elif evi is not None:
            nums = re.findall(r"-?\d+(?:\.\d+)?", str(evi))
            res["evidence"] = [float(x) for x in nums]
        unc = _first(obj, UNC_KEYS)
        res["uncertainty"] = str(unc) if unc is not None else ""
    if res["presence"] is None and isinstance(obj, dict):
        # malformed presence value but other fields reveal the answer
        keys = " ".join(str(k) for k in obj.keys())
        unc = str(res.get("uncertainty") or "")
        if any(x in keys for x in ["证据不足", "无法判断", "不确定"]):
            res["presence"] = "证据不足"
        elif res.get("count") == 0 and any(x in unc for x in ["没有目标", "无目标", "未见", "未出现", "未观察", "没有出现", "无该行为", "没有行为"]):
            res["presence"] = "否"
        elif any(x in keys for x in ["视频无标注", "无标注", "无法判断", "看不清"]):
            res["presence"] = "证据不足"
        elif any(x in keys for x in ["否", "未出现", "未发生", "无行为"]) and "是否" not in keys:
            res["presence"] = "否"
    if res["presence"] is None:
        # regex fallback for key-value text
        m = re.search(r"(?:是否发生|是否出现|是否|结论|判断)\s*[=：:]\s*[\"“]?\s*(是|否|证据不足|无法判断|不确定)", raw)
        if m:
            res["presence"] = norm_presence(m.group(1))
        else:
            m = re.search(r'"(?:是否发生|label|present)"\s*:\s*"\s*(是|否|证据不足|无法判断|不确定)', raw)
            if m:
                res["presence"] = norm_presence(m.group(1))
    if res["presence"] is not None:
        res["parse_ok"] = True
        res["parse_note"] = "json" if isinstance(obj, dict) else "regex"
    else:
        res["parse_note"] = "unparsed"
        # if text looks like an explicit refusal, record it
        if any(x in raw for x in ["证据不足", "无法判断", "无法确认", "不确定"]):
            res["presence"] = "证据不足"
            res["parse_note"] = "unparsed_refusal"
        res["uncertainty"] = raw[:200]
    if res["presence"] == "是" and not res["events"] and res["evidence"]:
        ev = sorted(res["evidence"])
        res["events"] = [(ev[0], ev[-1])] if len(ev) > 1 else [(ev[0], ev[0])]
    if res["count"] is None:
        res["count"] = len(res["events"]) if res["presence"] == "是" else 0
    return res
