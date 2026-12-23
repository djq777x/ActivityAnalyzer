import json
import pandas as pd

BASE = r"C:/Users/Administrator/WorkBuddy/2026-12-23-11-48-09/experiments/sheep15_vlm_baseline"
s = pd.read_csv(BASE + "/results/pilot/summary.csv")
e = pd.read_csv(BASE + "/results/pilot/efficiency.csv")
a = pd.read_csv(BASE + "/results/pilot/existing_agent_summary.csv")
c = json.load(open(BASE + "/results/pilot/cost_totals.json", encoding="utf-8"))


def tbl(df, cols, headers):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in df[cols].itertuples(index=False):
        vals = []
        for x in row:
            if isinstance(x, float):
                vals.append("NA" if pd.isna(x) else f"{x:.4f}")
            else:
                vals.append(str(x))
        out.append("| " + " | ".join(vals) + " |")
    return "\n".join(out)


vlm_table = tbl(s, ["method", "budget", "accuracy", "precision", "recall", "f1", "count_mae", "count_rmse",
                    "loc_f1_01", "loc_f1_03", "loc_f1_05", "duration_mae_s", "answer_coverage", "refusal_rate",
                    "answered_accuracy", "overall_correct_completion"],
                ["方法", "预算", "有无准确率", "精确率", "召回率", "F1", "计数MAE", "计数RMSE", "定位F1@0.1",
                 "定位F1@0.3", "定位F1@0.5", "持续时长MAE(s)", "回答覆盖率", "拒答率", "已回答准确率", "总体正确完成率"])
agent_table = tbl(a, ["method", "budget", "accuracy", "count_mae", "loc_f1_01", "loc_f1_03", "loc_f1_05",
                      "duration_mae_s", "overall_correct_completion"],
                  ["方法", "预算", "有无准确率", "计数MAE", "定位F1@0.1", "定位F1@0.3", "定位F1@0.5",
                   "持续时长MAE(s)", "总体正确完成率"])
eff_table = tbl(e, ["method", "budget", "mean_windows", "mean_frames", "mean_calls", "total_prompt_tokens",
                    "total_completion_tokens", "mean_total_tokens", "mean_model_latency_s"],
                ["方法", "预算", "平均窗口", "平均帧", "平均调用", "输入Token", "输出Token", "平均Token", "平均模型耗时(s)"])

txt = """# 3 段视频试跑报告（正式实验前）

## 试跑范围
- 视频：D01_20260910222021（D01）、D02_20260910185824（D02）、D16_20260910195858（D16），覆盖 3 个不同机位。
- 方法：VLM-Dense（100% 全部有效窗）、VLM-Uniform（10%/20%/40%）、VLM-TES（冻结 TES-V2 选窗，10%/20%/40%）。
- 每段视频 4 行为（采食/站立/行走/躺卧）、3 任务（有无/计数/定位），3 段共 3×4×3=36 个查询/方法预算。
- 每 5 秒窗取 0.5/2.5/4.5 秒 3 帧（0.6 fps），1280×720 JPEG q85，叠加红色 ROI 多边形；每 30 秒块一次请求，按行为分别询问，统一提示词与容错 JSON 解析。

## 真实调用与费用消耗
- 实际请求 __CALLS__ 次，HTTP 失败 0 次；原始回答与每次尝试均记录在 results/vlm_responses.jsonl 与 logs/vlm_attempts.jsonl。
- 输入帧 __FRAMES__ 张，输入 Token __PT__，输出 Token __CT__，合计 __TT__。
- 单次请求延迟合计 __LAT__ 秒（串行等效）；8 并发墙钟约 593 秒（9 分 56 秒）。
- 费用：本地 WorkBuddy VLM 代理每次响应 usage.credit=0、quota=null，未返回单价或货币账单，无法核实货币费用；按账号内置配额计量。预计 15 段全量约为试跑 5 倍：约 7,400 次调用、5,400 万 Token、8 并发约 50 分钟；试跑未触发限额或支付。

## 试跑汇总（3 段视频）

__VLM__

## 试跑效率

__EFF__

## 既有智能体对照（读取远程冻结正式实验同名视频结果）

__AGENT__

## 试跑结论与继续条件
- 管线可行：视频解码、时间戳标注、ROI 叠加、多图请求、JSON 解析、拒答识别、三类任务评分和成本记录全部跑通；可直接解析率 96.1%，HTTP 成功率 100%。
- 样例上，VLM-Dense 在定位 F1@0.1（0.362 vs 既有全扫描 0.064）上明显更高；计数 MAE 更低（6.25 vs 59.92，既有工具把持续采食拆成大量碎片）；有无准确率与既有工具持平（0.833）。
- 稀疏预算下 VLM-Uniform 与 VLM-TES 各有胜负，TES 未见一致优势；两者定位 F1 明显低于 VLM-Dense。
- 试跑 Token 与墙钟在可接受范围，继续执行其余 12 段正式实验。
"""
txt = (txt.replace("__CALLS__", str(c["total_calls"])).replace("__FRAMES__", f"{c['total_frames']:,}")
       .replace("__PT__", f"{c['total_prompt_tokens']:,}").replace("__CT__", f"{c['total_completion_tokens']:,}")
       .replace("__TT__", f"{c['total_tokens']:,}").replace("__LAT__", f"{c['total_model_latency_s']:.1f}")
       .replace("__VLM__", vlm_table).replace("__EFF__", eff_table).replace("__AGENT__", agent_table))
open(BASE + "/pilot_report.md", "w", encoding="utf-8").write(txt)
print("written", len(txt))
