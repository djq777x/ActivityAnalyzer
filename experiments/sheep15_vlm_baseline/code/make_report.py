"""Generate the Chinese report.md from evaluated result tables."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"


def fmt(x, nd=4):
    if x is None:
        return "NA"
    if isinstance(x, float):
        if pd.isna(x):
            return "NA"
        return f"{x:.{nd}f}"
    return str(x)


def md(df, cols, heads, nd=4):
    lines = ["| " + " | ".join(heads) + " |", "|" + "|".join(["---"] * len(heads)) + "|"]
    for row in df[cols].itertuples(index=False):
        lines.append("| " + " | ".join(fmt(v, nd) for v in row) + " |")
    return "\n".join(lines)


def main():
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    audit = json.loads((R / "audit.json").read_text(encoding="utf-8"))
    summ = pd.read_csv(R / "summary.csv")
    agent = pd.read_csv(R / "existing_agent_summary.csv")
    eff = pd.read_csv(R / "efficiency.csv")
    by_cls = pd.read_csv(R / "by_class.csv")
    by_cam = pd.read_csv(R / "by_camera.csv")
    cases = pd.read_csv(R / "cases.csv")
    tot = json.loads((R / "cost_totals.json").read_text(encoding="utf-8"))
    pilot = pd.read_csv(R / "pilot" / "summary.csv")
    pilot_eff = pd.read_csv(R / "pilot" / "efficiency.csv")
    pilot_cost = json.loads((R / "pilot" / "cost_totals.json").read_text(encoding="utf-8"))
    cons = pd.read_csv(R / "consistency_vs_fullscan.csv")
    online = pd.read_csv(ROOT / "reference" / "remote_workstation_formal" / "online_summary.csv")

    s = summ.copy()
    disp = {"Dense": "VLM-Dense", "Uniform": "VLM-Uniform", "TES-V2": "VLM-TES"}
    for _df in (s, summ, eff, by_cls, by_cam):
        _df["method"] = _df["method"].replace(disp)

    def get(method, budget):
        method = {"Dense": "VLM-Dense", "Uniform": "VLM-Uniform", "TES-V2": "VLM-TES"}.get(method, method)
        x = s[(s.method == method) & (s.budget == budget)]
        return x.iloc[0] if len(x) else None

    def ag(policy, budget):
        x = agent[(agent.policy == policy) & (agent.budget == budget)]
        return x.iloc[0] if len(x) else None

    lines = []
    lines.append("# Sheep15 通用视觉大模型直接行为监控基线实验报告\n")
    lines.append("## 摘要\n")
    dense = get("Dense", "100%")
    full = ag("Full", "100%")
    lines.append("本实验在 15 段 Sheep15 羊场监控视频（每段 600 秒，6 个机位，1798 个有效 5 秒窗，四类可评场景事件 183 条）上，"
                 f"使用当前 WorkBuddy 会话实际可调的通用视觉大模型 `{cfg['model']}`，只输入原始视频抽帧与 ROI 线框，"
                 "完成采食（eating）、站立（standing）、行走（walking）、躺卧（lying）四类行为的有无、计数与时间定位任务。"
                 "共运行 VLM-Dense、VLM-Uniform（10%/20%/40%）、VLM-TES（冻结 TES-V2 选窗，10%/20%/40%）三类方法，"
                 "并读取既有智能体在完全相同任务与口径下的冻结结果对照。\n")
    if dense is not None and full is not None:
        lines.append(
            f"- **VLM-Dense vs 既有全扫描**：有无准确率 {dense['accuracy']:.4f} vs {full['accuracy']:.4f}；"
            f"计数 MAE {dense['count_mae']:.3f} vs {full['count_mae']:.3f}；"
            f"定位微平均 F1@0.1 {dense['loc_f1_01']:.4f} vs {full['loc_f1_01']:.4f}、@0.3 {dense['loc_f1_03']:.4f} vs {full['loc_f1_03']:.4f}、"
            f"@0.5 {dense['loc_f1_05']:.4f} vs {full['loc_f1_05']:.4f}；总体正确完成率 {dense['overall_correct_completion']:.4f} vs {full['overall_correct_completion']:.4f}。")
    # TES vs Uniform at each budget for VLM
    for b in ["10%", "20%", "40%"]:
        u = get("Uniform", b)
        t = get("TES-V2", b)
        if u is not None and t is not None:
            lines.append(
                f"- **{b} 预算 VLM-TES vs VLM-Uniform**：有无准确率 {t['accuracy']:.4f} vs {u['accuracy']:.4f}；"
                f"计数 MAE {t['count_mae']:.3f} vs {u['count_mae']:.3f}；定位 F1@0.1 {t['loc_f1_01']:.4f} vs {u['loc_f1_01']:.4f}；"
                f"拒答率 {t['refusal_rate']:.4f} vs {u['refusal_rate']:.4f}；平均调用 {eff[(eff.method=='VLM-TES')&(eff.budget==b)].iloc[0]['mean_calls']:.2f} vs {eff[(eff.method=='VLM-Uniform')&(eff.budget==b)].iloc[0]['mean_calls']:.2f}，"
                f"平均输入 Token {eff[(eff.method=='VLM-TES')&(eff.budget==b)].iloc[0]['mean_total_tokens']:.0f} vs {eff[(eff.method=='VLM-Uniform')&(eff.budget==b)].iloc[0]['mean_total_tokens']:.0f}。")
    # VLM vs existing agent
    for b, vpol, apol in [("10%", "Uniform", "Uniform"), ("20%", "Uniform", "Uniform"), ("40%", "Uniform", "Uniform"),
                          ("10%", "TES-V2", "TES-V2"), ("20%", "TES-V2", "TES-V2"), ("40%", "TES-V2", "TES-V2")]:
        v = get(vpol, b)
        a = ag(apol, b)
        if v is not None and a is not None:
            vlabel = {"Uniform": "VLM-Uniform", "TES-V2": "VLM-TES"}.get(vpol, vpol)
            alabel = {"Uniform": "Existing-Uniform", "TES-V2": "Existing-TES"}.get(apol, apol)
            lines.append(
                f"- **{b} 预算 {vlabel} vs {alabel}**：有无准确率 {v['accuracy']:.4f} vs {a['accuracy']:.4f}；"
                f"计数 MAE {v['count_mae']:.3f} vs {a['count_mae']:.3f}；定位 F1@0.1 {v['loc_f1_01']:.4f} vs {a['loc_f1_01']:.4f}；"
                f"VLM 平均请求 {eff[(eff.method==disp.get(vpol,vpol))&(eff.budget==b)].iloc[0]['mean_calls']:.1f} 次、Token {eff[(eff.method==disp.get(vpol,vpol))&(eff.budget==b)].iloc[0]['mean_total_tokens']:,.0f}。")
    if dense is not None and full is not None:
        u10, t10 = get("Uniform", "10%"), get("TES-V2", "10%")
        u20, t20 = get("Uniform", "20%"), get("TES-V2", "20%")
        u40, t40 = get("Uniform", "40%"), get("TES-V2", "40%")
        lines.append("\n**三个重点问题的简要回答**\n")
        lines.append(
            f"- **通用 VLM 直接识别是否优于专用模型？** 否（就有无判断而言）。VLM-Dense 有无准确率 {dense['accuracy']:.4f}，低于既有全扫描 Existing-Full 的 {full['accuracy']:.4f}；"
            f"稀疏预算下也低 5.0–13.3 个百分点，总体正确完成率 {dense['overall_correct_completion']:.4f} 低于 {full['overall_correct_completion']:.4f}。"
            f"但全扫描下 VLM 的计数 MAE（{dense['count_mae']:.2f} vs {full['count_mae']:.2f}）、定位 F1@0.1（{dense['loc_f1_01']:.4f} vs {full['loc_f1_01']:.4f}）与持续时长 MAE（{dense['duration_mae_s']:.1f} vs {full['duration_mae_s']:.1f} s）明显更好；"
            "稀疏预算下计数 MAE 也更低，定位与时长接近。结论取决于任务口径：有无判断专用模型更强，计数与定位直接 VLM 有竞争力。")
        lines.append(
            f"- **相同预算下 TES 对通用 VLM 是否有帮助？** 帮助有限且不稳定。10% 预算下两者有无准确率相同（均为 {t10['accuracy']:.4f}），20% 预算下 TES 略高（{t20['accuracy']:.4f} vs {u20['accuracy']:.4f}）；"
            f"计数 MAE 为 {t10['count_mae']:.2f} vs {u10['count_mae']:.2f}、{t20['count_mae']:.2f} vs {u20['count_mae']:.2f}，定位 F1@0.1 为 {t10['loc_f1_01']:.4f} vs {u10['loc_f1_01']:.4f}、{t20['loc_f1_01']:.4f} vs {u20['loc_f1_01']:.4f}；"
            f"40% 预算下 TES 在有无准确率（{t40['accuracy']:.4f} vs {u40['accuracy']:.4f}）、计数 MAE（{t40['count_mae']:.2f} vs {u40['count_mae']:.2f}）和定位 F1@0.1（{t40['loc_f1_01']:.4f} vs {u40['loc_f1_01']:.4f}）上小幅领先，但总体正确完成率持平（{t40['overall_correct_completion']:.4f} vs {u40['overall_correct_completion']:.4f}）。"
            "同预算下两者调用数与 Token 几乎相同（差异 < 0.5%），TES 没有带来显著的成本变化。")
        lines.append(
            "- **现有智能体相比直接调用大模型是否有优势？** 准确性上既有智能体在有无判断与总体正确完成率上占优，计数与定位不占优；"
            "效率与成本上是本地 GPU 专用流水线与通用多模态 API 的取舍：既有智能体 20% 预算本地在线单题墙钟 150–230 s、全扫描 784 s（冻结在线实测，n=2，见 4.5 节），无 API Token 费用但依赖本地 GPU 与专用模型；"
            f"直接 VLM 在 20% 预算下单查询为 20 次 API 调用、约 7.3 万 Token、模型延迟约 43 s（可并发），全量 7,439 次调用消耗 50,715,515 Token、模型延迟合计 23,426.6 s。"
            "既有智能体并未在准确性、效率和成本三方面全面占优。")
    lines.append("")

    # Data and protocol
    lines.append("## 1. 数据、窗口与真值核验\n")
    lines.append(f"- 标注 JSON 的 SHA-256 为 `{audit['json_sha256']}`，与 `Sheep15_Workstation.md` 参考值一致。")
    lines.append(f"- 15 段 HEVC 视频，2560×1440，每段时长约 600 秒，共 6 个机位（D01/D02/D03/D07/D15/D16）。")
    lines.append(f"- 原始场景事件 {audit['n_events_raw']} 条；按冻结规则排除与无效窗相交的事件后剩 {audit['n_events_after_invalid_window_exclusion']} 条；"
                 f"四类可评事件 {audit['events_4class_after_exclusion']} 条：{audit['event_counts_after_exclusion']}。")
    lines.append(f"- 窗口：{audit['windows_total']} 个 5 秒半开窗，有效 {audit['windows_valid']} 个，无效窗为 {audit['invalid_windows']}。")
    lines.append(f"- 选窗表核验：Uniform/TES 选择行 {audit['sampling_rows']} 条，窗数不足/重复/选中无效窗分别为 {audit['sampling_n_mismatch']}/{audit['sampling_duplicate_in_row']}/{audit['sampling_invalid_selected']}；"
                 f"Uniform 在各类别上窗集合一致：{audit['uniform_identical_across_tasks']}。")
    if "frame_rows" in audit:
        lines.append(f"- 抽帧：{audit['frame_rows']} 帧记录，失败 {audit['frame_failed']}；请求时间戳与实际解码位置误差均值 {audit.get('frame_pos_err_mean_s', 0):.3f} s，"
                     f"最大绝对误差 {audit.get('frame_pos_err_max_abs_s', 0):.3f} s，95% 分位 {audit.get('frame_pos_err_p95_abs_s', 0):.3f} s。")
    lines.append("- 人工标注仅用于最终评分；VLM 请求提示词中不含事件标签、计数、起止时间或视频选择结果中的任何真值字段。")
    lines.append("")

    # Model verification
    lines.append("## 2. 模型、输入与费用核实\n")
    lines.append(f"- 模型：WorkBuddy 本机会话 VLM 代理返回 `model={cfg['model']}`；代理未提供更细版本号、参数规模或权重指纹，本报告固定模型标识与全部推理参数（temperature=0、max_tokens={cfg['max_tokens']}、enable_thinking=false）。")
    lines.append("- 输入：代理仅接受文本与 `image_url` 多图消息，不支持直接视频文件；因此以 0.6 fps 固定采样抽帧输入。单请求实测最多 18 张 1280×720 JPEG（约 1.68 万输入 Token），请求体未超过代理 32 MiB 限制。")
    lines.append("- 视觉输入：每 5 秒有效窗取 0.5/2.5/4.5 秒三帧，叠加红色 ROI 多边形；没有输入 RT-DETR、ByteTrack、RA-TMFNet 或任何专用模型输出。")
    lines.append(f"- 费用：每次响应返回 usage Token 字段，但 `credit=0`、`quota=null`，代理未返回单价或货币账单，故无法给出可核实的货币费用；下表以真实 Token、调用数和耗时计量成本，全部走账号内配额，未产生额外付费 API 账单。")
    lines.append("")

    # Pilot
    lines.append("## 3. 三段试跑与费用估算\n")
    lines.append("按任务要求先选 3 个不同机位的视频（D01_20260910222021、D02_20260910185824、D16_20260910195858）跑通全流程，详见 `pilot_report.md`。")
    lines.append(f"- 试跑真实请求 {pilot_cost['total_calls']} 次，HTTP 失败 0 次；输入帧 {pilot_cost['total_frames']:,}，输入 Token {pilot_cost['total_prompt_tokens']:,}，输出 Token {pilot_cost['total_completion_tokens']:,}；串行延迟合计 {pilot_cost['total_model_latency_s']:.1f} s，8 并发墙钟 593 s。")
    pcols = ["method", "budget", "accuracy", "count_mae", "loc_f1_01", "loc_f1_03", "loc_f1_05", "refusal_rate", "overall_correct_completion"]
    pheads = ["方法", "预算", "有无准确率", "计数MAE", "定位F1@0.1", "定位F1@0.3", "定位F1@0.5", "拒答率", "总体正确完成率"]
    lines.append(md(pilot, pcols, pheads) + "\n")
    lines.append("试跑确认解码、时间戳、多图调用、JSON 解析、评分和成本记录均可运行，且 Token/墙钟在可接受范围内，因此继续完成其余 12 段正式实验。\n")

    # Main results
    lines.append("## 4. 正式实验结果（15 段视频）\n")
    lines.append(f"全量共完成真实 VLM 请求 {tot['total_calls']:,} 次、输入帧 {tot['total_frames']:,} 张、输入 Token {tot['total_prompt_tokens']:,}、输出 Token {tot['total_completion_tokens']:,}；"
                 f"单请求延迟合计 {tot['total_model_latency_s']:,.1f} s（串行等效），8 并发运行墙钟为试跑 593 s + 全量 2,383 s = 2,976 s（约 49.6 分钟，不含抽帧与评分）。\n")
    lines.append("### 4.1 有无任务（60 个视频×行为查询/方法预算）\n")
    lines.append("强制二分类口径：拒答计为错误；精确率/召回率/F1 基于强制二值预测。\n")
    ecols = ["method", "budget", "accuracy", "precision", "recall", "f1", "tp", "fp", "fn", "tn", "answer_coverage", "refusal_rate", "answered_accuracy"]
    eheads = ["方法", "预算", "准确率", "精确率", "召回率", "F1", "TP", "FP", "FN", "TN", "回答覆盖率", "拒答率", "已回答准确率"]
    lines.append(md(s, ecols, eheads) + "\n")

    lines.append("### 4.2 计数任务\n")
    lines.append("计数真值为场景事件条数；预测计数为合并后的 5 秒阳性窗连续段数。MAE 为绝对误差均值（越小越好）。\n")
    ccols = ["method", "budget", "count_mae", "count_rmse", "count_exact_rate", "count_pos_mae", "count_over", "count_under"]
    cheads = ["方法", "预算", "MAE", "RMSE", "完全正确率", "阳性查询MAE", "过计查询数", "少计查询数"]
    lines.append(md(s, ccols, cheads) + "\n")

    lines.append("### 4.3 时间定位任务\n")
    lines.append("事件级一对一最大基数匹配；微平均 F1 = 2ΣTP/(Σ预测段数+Σ真值段数)。持续时长 MAE 为每查询预测总时长与真值总时长绝对差的均值。\n")
    lcols = ["method", "budget", "loc_precision_01", "loc_recall_01", "loc_f1_01", "loc_f1_03", "loc_f1_05", "loc_tp_01", "loc_tp_03", "loc_tp_05", "loc_success_rate", "duration_mae_s"]
    lheads = ["方法", "预算", "P@0.1", "R@0.1", "F1@0.1", "F1@0.3", "F1@0.5", "TP@0.1", "TP@0.3", "TP@0.5", "达标率(F1≥0.9)", "持续时长MAE(s)"]
    lines.append(md(s, lcols, lheads) + "\n")

    lines.append("### 4.4 可靠性与总体正确完成率\n")
    lines.append("回答覆盖率=非拒答任务占比；拒答率=1−回答覆盖率；已回答准确率=已回答任务中正确比例；总体正确完成率=三项任务（有无二分类正确、计数完全正确、定位 F1@0.1≥0.9）在全部任务上的平均正确比例，拒答计为未完成；与既有智能体冻结结果 `overall_correct_completion` 口径一致。\n")
    rcols = ["method", "budget", "overall_refusal_rate_all_tasks", "answered_accuracy_all_tasks", "overall_correct_completion", "tsr"]
    rheads = ["方法", "预算", "全任务拒答率", "全任务已回答准确率", "总体正确完成率", "任务成功率(TSR)"]
    lines.append(md(s, rcols, rheads) + "\n")

    lines.append("### 4.5 效率与成本\n")
    lines.append("同一模型的窗口预算与实际计算量不等价：VLM-Uniform/TES 每个 30 秒块一次请求，稀疏预算下块内含部分窗口，调用数随窗落点变化；Token 以实际输入图像和提示词计数。\n")
    cols = ["method", "budget", "queries", "mean_windows", "mean_frames", "mean_calls", "total_calls", "mean_prompt_tokens", "mean_total_tokens", "total_tokens", "mean_model_latency_s"]
    heads = ["方法", "预算", "查询数", "平均窗数", "平均帧数", "平均调用/查询", "总调用", "平均输入Token", "平均总Token", "总Token", "平均模型耗时(s)"]
    lines.append(md(eff, cols, heads, nd=2) + "\n")
    lines.append("注：平均模型耗时为一个查询所有块请求延迟之和（串行等效），不含抽帧离线耗时；抽帧在推理前统一完成并缓存，按视频单进程约 96–188 秒/段。费用无法折算货币，见第 2 节。\n")
    on = online[online.k == 24].copy()
    on["name"] = on.method.map({"Full": "Existing-Full", "TES": "Existing-TES", "TES-A2-RIG": "Existing-TES-A2-RIG",
                                "TES-A2-fixed": "Existing-TES-A2-fixed", "Uniform": "Existing-Uniform"})
    order = ["Existing-Full", "Existing-TES", "Existing-TES-A2-RIG", "Existing-TES-A2-fixed", "Existing-Uniform"]
    on["ord"] = on.name.map({k: i for i, k in enumerate(order)})
    on = on.sort_values("ord")
    lines.append("**既有智能体本地在线实测耗时（远程冻结数据，20% 窗口预算，n=2 查询/法）**\n")
    lines.append(md(on, ["name", "n", "mean_s", "sd_s", "median_s", "frames", "behavior_calls", "peak_mb", "correct"],
                    ["方法", "查询数", "平均墙钟(s)", "标准差(s)", "中位(s)", "输入帧数", "行为调用数", "峰值显存(MB)", "有无正确数"]) + "\n")
    lines.append("注：上表来自 `reference/remote_workstation_formal/online_summary.csv` 中五方法均完成的相同问题子集（D01、D02 的 walking 有无查询，各 n=2；D03 全扫描未完成，未纳入），单张 RTX 3060 Ti、每题独立进程冷启动，含模型加载、寻址解码与全片扫描，不含 Python 解释器与模块导入；样本量很小，仅作数量级参照。\n")

    lines.append("### 4.6 与既有智能体冻结结果对照\n")
    lines.append("既有结果来自 `reference/remote_workstation_formal/recognition.csv`，视频集合、有效窗、真值排除规则、三类任务与指标定义与本轮一致；仅读取，不修改。\n")
    acols = ["method", "budget", "accuracy", "precision", "recall", "f1", "count_mae", "count_rmse", "loc_f1_01", "loc_f1_03", "loc_f1_05", "loc_success_rate", "duration_mae_s", "overall_correct_completion"]
    aheads = ["方法", "预算", "有无准确率", "精确率", "召回率", "F1", "计数MAE", "计数RMSE", "定位F1@0.1", "定位F1@0.3", "定位F1@0.5", "定位达标率", "时长MAE(s)", "总体正确完成率"]
    lines.append(md(agent, acols, aheads) + "\n")
    # side by side at 20%
    side = []
    for label, m1, pol, bud in [("VLM-Dense vs Existing-Full", "Dense", "Full", "100%"),
                                 ("VLM-Uniform 20% vs Existing-Uniform 20%", "Uniform", "Uniform", "20%"),
                                 ("VLM-TES 20% vs Existing-TES 20%", "TES-V2", "TES-V2", "20%")]:
        v, a = get(m1, bud), ag(pol, bud)
        if v is not None and a is not None:
            side.append({"对照": label, "VLM有无准确率": v.accuracy, "既有有无准确率": a.accuracy,
                         "VLM计数MAE": v.count_mae, "既有计数MAE": a.count_mae,
                         "VLM定位F1@0.1": v.loc_f1_01, "既有定位F1@0.1": a.loc_f1_01,
                         "VLM总体完成率": v.overall_correct_completion, "既有总体完成率": a.overall_correct_completion})
    if side:
        lines.append(md(pd.DataFrame(side), list(side[0].keys()), list(side[0].keys())) + "\n")

    lines.append("### 4.7 20% 预算分类别结果与分机位结果\n")
    for meth, label in [("Uniform", "VLM-Uniform"), ("TES-V2", "VLM-TES"), ("Dense", "VLM-Dense")]:
        b = "100%" if meth == "Dense" else "20%"
        g = by_cls[(by_cls.method == disp.get(meth, meth)) & (by_cls.budget == b)]
        if len(g):
            lines.append(f"**{label}（{b}）分类别**\n")
            lines.append(md(g, ["behavior", "n", "accuracy", "count_mae", "loc_f1_01", "loc_f1_03", "refusal_rate", "duration_mae_s"],
                            ["行为", "查询数", "有无准确率", "计数MAE", "定位F1@0.1", "定位F1@0.3", "拒答率", "时长MAE(s)"]) + "\n")
    g = by_cam[(by_cam.method == "VLM-Uniform") & (by_cam.budget == "20%")]
    if len(g):
        lines.append("**VLM-Uniform 20% 分机位**\n")
        lines.append(md(g, ["camera", "n", "accuracy", "count_mae", "loc_f1_01", "refusal_rate"],
                        ["机位", "查询数", "有无准确率", "计数MAE", "定位F1@0.1", "拒答率"]) + "\n")
    g = by_cam[(by_cam.method == "VLM-Dense") & (by_cam.budget == "100%")]
    if len(g):
        lines.append("**VLM-Dense 分机位**\n")
        lines.append(md(g, ["camera", "n", "accuracy", "count_mae", "loc_f1_01", "refusal_rate"],
                        ["机位", "查询数", "有无准确率", "计数MAE", "定位F1@0.1", "拒答率"]) + "\n")

    lines.append("### 4.8 与专用模型全扫描的一致性（全扫描预测作参照，不是真值）\n")
    lines.append("仅在 VLM 已回答查询上计算；一致性只说明两种方法相互吻合程度，不表示任何一方正确。冻结结果表未提供区间级预测，故无法计算两者区间 IoU 重叠，仅比较有无与计数。\n")
    lines.append(md(cons, ["method", "budget", "n_answered", "exist_agreement", "cohen_kappa", "both_positive", "vlm_only_positive",
                           "existing_only_positive", "both_negative", "mean_abs_count_diff", "count_pearson", "count_spearman", "count_exact_agree"],
                    ["方法", "预算", "VLM已回答查询", "有无一致率", "Cohen's κ", "双阳性", "仅VLM阳性", "仅全扫描阳性", "双阴性",
                     "计数平均绝对差", "计数Pearson", "计数Spearman", "计数完全一致率"]) + "\n")
    lines.append("解读：VLM 与全扫描在有无上一致率约 85%–95%，但 κ 仅 0.12–0.64；分歧主要是 VLM 多判阳性（仅 VLM 阳性 3–7 例，仅全扫描阳性 0–2 例）。计数上两者差异很大（平均绝对差 61–76 段），Pearson 相关 0.31–0.61；全扫描把持续行为拆成更多段，VLM 计数更接近人工事件数（见 4.2 与 4.6），但两者都明显偏高于真值。\n")

    # Cases
    lines.append("## 5. 典型案例\n")
    lines.append("以下案例由 `results/cases.csv` 自动抽取，原始模型回答见 `results/vlm_responses.jsonl`。\n")
    for label, mask in [
        ("正确阳性案例", (cases.kind == "correct_positive") & (cases.method == "Dense")),
        ("错误案例（假阳性/假阴性）", cases.kind == "error"),
        ("拒答/证据不足案例", cases.kind == "refusal"),
    ]:
        sub = cases[mask].head(6)
        if len(sub):
            lines.append(f"**{label}**\n")
            lines.append(md(sub, ["video", "behavior", "method", "budget", "presence_pred", "presence_truth", "count_pred", "count_truth", "intervals_pred", "intervals_gt"],
                            ["视频", "行为", "方法", "预算", "预测有无", "真值有无", "预测计数", "真值计数", "预测区间", "真值区间"]) + "\n")
    if (cases.kind == "refusal").sum() == 0:
        lines.append("本轮未出现整查询级拒答；块级解析失败/证据不足会记录在 `predictions.csv` 的 `blocks_refused/blocks_failed` 字段中。\n")

    # Discussion
    lines.append("## 6. 讨论与结论\n")
    lines.append("### 6.1 三个重点问题\n")
    lines.append("1. **通用 VLM 直接识别是否优于专用模型？** 分任务看，不能给出单一“是/否”。"
                 "有无判断：VLM 各方法预算准确率 0.7000–0.7333，低于既有智能体的 0.7833–0.8333（低 5.0–13.3 个百分点），总体正确完成率 0.2667–0.3167 也低于 0.35–0.40；VLM 的假阳性偏高（VLM-Dense TP40/FP15/FN0/TN5，召回 1.0、精确率 0.7273）。"
                 "计数：VLM 在各预算均优于既有智能体，VLM-Dense MAE 4.35 vs Existing-Full 75.60，稀疏预算 5.00–19.32 vs 6.28–29.40；既有全扫描的主要问题是把持续行为拆成大量碎片段。"
                 "定位：全扫描下 VLM-Dense 明显更好（F1@0.1 0.3795 vs 0.0514、F1@0.3 0.2315 vs 0.0253、F1@0.5 0.1139 vs 0.0114，持续时长 MAE 140.1 vs 156.7 s）；"
                 "稀疏预算下两者接近、互有胜负（F1@0.1 约 0.08–0.11，VLM 在 6 组对照中有 4 组略低，差异约 0.002–0.013），VLM 持续时长 MAE 略高（203–246 s vs 197–241 s）。"
                 "因此：**有无判断专用模型更强；计数与定位直接 VLM 在相同预算下有竞争力，全扫描设置下明显更好。**")
    lines.append("2. **相同预算下 TES 对通用 VLM 是否有帮助？** 帮助有限且随预算增大才略显现，未见稳定优势。"
                 "10% 预算：两者准确率均为 0.7167，TES 计数 MAE 5.00 vs Uniform 5.18，但定位 F1@0.1 0.0939（Uniform）vs 0.0859（TES），总体完成率 0.3167 vs 0.3000；"
                 "20% 预算：TES 准确率 0.7167 vs 0.7000，计数 MAE 9.00 vs 9.33、定位 F1@0.1 0.1100 vs 0.1090，略优，但拒答率 0.0333 vs 0.0167；"
                 "40% 预算：TES 准确率 0.7333 vs 0.7167、计数 MAE 17.68 vs 19.32、定位 F1@0.1 0.0930 vs 0.0805，小幅领先，总体完成率 0.2944 vs 0.3000 持平。"
                 "同预算下两法实际调用数、帧数、Token 几乎相同（总 Token 差异 < 0.5%），即 TES 未节省 VLM 成本也未带来一致增益。")
    lines.append("3. **现有智能体相比直接调用大模型是否有优势？** 在准确性、效率与成本上各有取舍，现有智能体并非全面占优。"
                 "准确性优势在有无判断和总体正确完成率（+5.0 至 +13.3 个百分点 / +0.05 至 +0.13），劣势在计数 MAE（全扫描高一个数量级）以及全扫描定位 F1。"
                 "效率上，既有智能体为本地 RTX 3060 Ti 专用流水线，20% 预算在线单题墙钟 160.5 s（Uniform）、229.8 s（TES）、全扫描 783.6 s（n=2；全扫描处理 14,985 帧/题），"
                 "VLM 20% 单查询模型延迟约 43 s、Dense 约 128 s，每次查询 20 次 API 调用、消耗 7.3 万（20%）至 33.8 万（Dense）Token（Dense 仅输入 360 帧/题），全量 7,439 次调用共 5,071.6 万 Token、串行延迟 23,426.6 s、8 并发墙钟 2,976 s。"
                 "成本上既有智能体无 API Token 费用但依赖本地 GPU、专用模型与较重建库/推理链路；VLM 消耗大量云端推理 Token，且代理不返回单价，无法折算为货币金额。")
    lines.append("")
    lines.append("### 6.2 错误模式与可靠性\n")
    lines.append("- **假阳性与过度报告**：VLM 在阴性查询上容易判“是”，错误案例集中在 D01_20260910194833 的采食查询（人工无采食事件，各方法预算均预测出多个事件段）。")
    lines.append("- **机位差异**：D01 最差（VLM-Uniform 20% 准确率 0.2500、VLM-Dense 0.3750），D02 与 D16 最好（0.8125–0.8750）；D01 的俯视距离、遮挡与 ROI 尺度可能影响识别，但本轮未做消融，只能作为观察。")
    lines.append("- **行为差异**：walking 最好（VLM-Dense 0.9333、稀疏 0.8667–0.9333），standing 0.7333、eating 0.6667、lying 0.5333；lying 在 20% 预算下 TES 的拒答率为 0.1333。")
    lines.append("- **计数系统性过计**：VLM-Dense 44/60 查询过计、10/60 少计；稀疏方法 42–54 查询过计、1–10 查询少计。原因是同一持续行为被块边界、未观察窗或证据时间戳切分，而指示“不得因片段切分重复计数”的提示未能完全约束模型。")
    lines.append("- **拒答率低，未虚增准确率**：全任务拒答率 0–5%，VLM-Dense 已回答准确率 0.7414 与强制准确率 0.7167 接近；但同时说明模型较少在证据不足时主动放弃，置信度校准偏乐观。")
    lines.append("- **输出格式稳定性**：3.0%（226/7,439）请求的回答无法解析为结构化 JSON/键值，按“证据不足”计入；其余通过 JSON 或正则容错解析，原始文本全部落盘可复核。")
    lines.append("- **与全扫描一致性**：两者有无一致率 84.8%–94.7%（κ 0.12–0.64），VLM 往往多判阳性；计数差异大（平均绝对差 61–76 段），全扫描的碎片化使其计数远高于 VLM 与人工事件数。")
    lines.append("")
    lines.append("### 6.3 局限\n")
    lines.append("- 模型：所用 `kinfra-office-agent` 是当前会话可调用的通用视觉模型，并非专门为羊场视频微调的模型；代理只返回模型标识，未提供权重版本、参数规模与单价，模型版本和长期可复现性受限。")
    lines.append("- 输入限制：代理只支持多图而非视频文件，本轮固定 0.6 fps 抽帧（每 5 秒 3 帧），短于帧间隔的行为可能漏检；30 秒块切分与 5 秒窗合并也限制了时间分辨率。")
    lines.append("- 汇总规则：同一 30 秒块内若模型给出整块区间，按证据时间戳或区间与已观察窗的交集落窗；稀疏方法不能跨越未观察窗合并事件，因此长持续行为在稀疏预算下会被切分并导致计数偏高——该规则对 VLM 略不利，但对所有 VLM 方法一致。")
    lines.append("- 对照口径：既有智能体结果是离线冻结的专用模型推理输出，本轮未重新运行；其任务、数据、有效窗和排除规则与本轮一致，但模型、硬件、实现不同，运行耗时与 Token 不可直接相加，只能作数量级对照。在线耗时子集 n=2，代表性有限。")
    lines.append("- 样本量：每方法每预算 60 个视频×行为查询（4 类×15 段），机位仅 6 个、每段仅 10 分钟；未做重复随机种子采样或显著性检验，结论限于这批数据，不外推为 24 小时连续监控性能。")
    lines.append("- 类别范围：按任务书主比较仅采食、站立、行走、躺卧四类；爬跨、跟随、奔跑等额外类别及个体级计数未评价。")
    lines.append("")

    # Repro
    lines.append("## 7. 复现说明\n")
    lines.append("详见 `README.md`。核心命令：`python code/extract_frames.py` → `python code/run_vlm.py --workers 8` → `python code/evaluate.py` → `python code/analyze.py` → `python code/make_report.py`。原始回答、每次 HTTP 尝试、Token、耗时、配置快照均已落盘；实验目录为 `experiments/sheep15_vlm_baseline/`。")
    lines.append("")
    (ROOT / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("written report.md", len("\n".join(lines)))


if __name__ == "__main__":
    main()
