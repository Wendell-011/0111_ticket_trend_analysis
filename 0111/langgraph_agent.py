"""
工单分析 Agent
使用 LangGraph 构建多 Agent 工作流，分析工单数据并生成报告
"""
import json
import re
import os
from typing import TypedDict, List, Dict, Any

# 导入 matplotlib 用于生成可视化图表
import matplotlib
matplotlib.use("Agg")  # 使用非交互式后端，适合脚本运行
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# LangGraph 核心导入
from langgraph.graph import StateGraph, START, END

# ============================================================
# matplotlib 中文字体配置
# ============================================================

# Windows 系统常用中文字体列表，按优先级尝试
_CN_FONT_CANDIDATES = ["Microsoft YaHei", "SimHei", "SimSun", "KaiTi"]

def _setup_cn_font():
    """
    配置 matplotlib 中文字体
    解决中文显示为方框的问题
    """
    available_fonts = {f.name for f in fm.fontManager.ttflist}
    chosen = None
    for font_name in _CN_FONT_CANDIDATES:
        if font_name in available_fonts:
            chosen = font_name
            break
    if chosen:
        plt.rcParams["font.sans-serif"] = [chosen]
        plt.rcParams["axes.unicode_minus"] = False
        return chosen
    return None

_SETUP_FONT = _setup_cn_font()

# ============================================================
# 1. 定义状态数据结构
# ============================================================

class AgentState(TypedDict, total=False):
    """
    Agent 状态定义：在多 Agent 工作流的各节点之间传递数据
    使用 total=False 允许字段在初始化时不存在，由各 Agent 按需填充

    多 Agent 角色分工（对应图中各节点分别由一个 Agent 角色）：
      ┌───────────────────────────────────────────────────────────────┐
      │ ① DataAgent          load_data                     数据加载  │
      │ ② QualityAgent       validate_fields                 数据质量  │
      │ ③ FieldAgent    detect_and_analyze_new_fields    字段扩展  │
      │ ④ SupervisorA      supervisor_checkpoint_data    数据阶段检查│
      │ ⑤ CategoryAgent     analyze_categories           分类统计  │
      │ ⑥ TriageAgent       sort_unresolved_tickets    工单排序  │
      │ ⑦ TrendAgent        analyze_time_series            时序趋势  │
      │ ⑧ PatternAgent      analyze_recurring_issues      重复问题模式  │
      │ ⑨ SlaAgent      analyze_resolution_time_dist SLA+时效分布 │
      │ ⑩ AnomalyAgent        detect_anomalies              异常检测  │
      │ ⑪ SupervisorB  supervisor_checkpoint_analysis 分析阶段审查│
      │ ⑫ VisualAgent       generate_*_chart        可视化制图  │
      │ ⑬ ReportAgent       generate_report            报告编写  │
      │ ⑭ SupervisorC  supervisor_review_report     报告质量审查  │
      └───────────────────────────────────────────────────────────────┘
    """
    # ===== 原始数据 =====
    tickets: List[Dict[str, Any]]            # 工单列表（可通过 state 传入或从文件加载）
    fields_definition: Dict[str, Any]        # 标准字段定义（从 task5_ticket_fields.md 加载）
    report_dir: str                          # 本次输出目录（日期+顺序号的子文件夹路径）

    # ===== Supervisor 检查点日志 =====
    supervisor_log: List[Dict[str, Any]]    # 各检查点的审计记录（时间、角色、结论、警告）

    # ===== 动态字段分析结果 =====
    new_fields_analysis: Dict[str, Any]      # 上传工单中新字段（标准字段外）的检测与分析结果

    # ===== 中间分析结果 =====
    validation_result: str                   # 字段校验结果（缺失/类型错误）
    category_stats: List[Dict[str, Any]]     # 分类统计结果
    sorted_unresolved: List[Dict[str, Any]]  # 排序后的未解决工单
    chart_filename: str                      # 分类统计图文件名
    time_series_data: Dict[str, Any]         # 时序分析结果
    time_series_chart: str                 # 时序趋势图文件名
    recurring_data: Dict[str, Any]           # 反复出现问题分析结果
    resolution_data: Dict[str, Any]          # 处理时效分布分析结果
    resolution_chart: str                # 处理时效分布图文件名
    heatmap_chart: str                   # 优先级×时长交叉热力图文件名
    anomalies_data: Dict[str, Any]       # 异常检测结果

    # ===== 报告产物 =====
    report: str                            # 完整 Markdown 分析报告
    report_review: Dict[str, Any]           # 报告审查结论（章节数、覆盖度、改进建议）
    report_sections_count: int              # 报告最终章节数（供 Supervisor 核验）

# ============================================================
# 2. 多 Agent 角色定义（每个节点 = 一个独立的 Agent 角色）
# ============================================================
#
# 角色图（共 14 个 Agent，4 条职责链路）：
#   数据准备链路： DataAgent → QualityAgent → FieldAgent → SupervisorA
#   业务分析链路： CategoryAgent → TriageAgent → TrendAgent → PatternAgent → SlaAgent → AnomalyAgent → SupervisorB
#   可视化链路：  VisualAgent ×4（分类图/时序图/时效图/热力图）
#   报告链路：    ReportAgent → SupervisorC（报告审查）
# ============================================================

# ---------- [角色 ①：DataAgent] 数据准备链路第 1 步 ----------
def load_data(state: AgentState) -> AgentState:
    """
    [DataAgent · 角色①] 数据加载
    负责按优先级获取工单数据并加载字段定义基准：
      - 优先级 1：state 中已由外部（Web 上传）直接传入 tickets 列表
      - 优先级 2：回退读取 data/task5_tickets.json（命令行/默认模式）
    字段定义始终从 data/task5_ticket_fields.md 加载（作为标准字段参考基准）
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))

    # ---- 工单数据：优先使用 state 传入的（Web 上传模式），否则读取本地默认文件 ----
    state_tickets = state.get("tickets")
    if isinstance(state_tickets, list) and len(state_tickets) > 0:
        tickets = state_tickets
    else:
        with open(os.path.join(current_dir, "data", "task5_tickets.json"), "r", encoding="utf-8") as f:
            tickets = json.load(f)

    # ---- 字段定义：始终从 task5_ticket_fields.md 加载（不变基准） ----
    with open(os.path.join(current_dir, "data", "task5_ticket_fields.md"), "r", encoding="utf-8") as f:
        md_content = f.read()
    fields_def = parse_fields_markdown(md_content)

    return {
        "tickets": tickets,
        "fields_definition": fields_def,
        "validation_result": "",
        "category_stats": [],
        "sorted_unresolved": [],
        "report": "",
    }


def parse_fields_markdown(md_content: str) -> Dict[str, Any]:
    """
    解析 Markdown 格式的字段说明文档
    提取字段名、类型和描述
    """
    fields = {}
    # 匹配表格行：| field_name | type | description |
    pattern = r"\|\s*`(\w+)`\s*\|\s*(\w+)\s*\|\s*(.*?)\s*\|"
    matches = re.findall(pattern, md_content)
    
    for field_name, field_type, description in matches:
        fields[field_name] = {
            "name": field_name,
            "type": field_type,
            "description": description.strip()
        }
    
    return fields


# ---------- [角色 ②：QualityAgent] 数据准备链路第 2 步 ----------
def validate_fields(state: AgentState) -> AgentState:
    """
    [QualityAgent · 角色②] 数据质量校验
    以 task5_ticket_fields.md 为基准，做两件事：
      1) 完整性：每条工单是否都包含标准字段
      2) 类型正确性：标准字段的实际值是否与字段声明的类型匹配
    校验只对标准字段负责，新字段（扩展字段）交给 FieldAgent 单独分析
    """
    tickets = state["tickets"]
    fields_def = state["fields_definition"]
    
    missing_tickets = []
    invalid_tickets = []
    
    for idx, ticket in enumerate(tickets):
        # 检查缺失字段
        for field_name in fields_def.keys():
            if field_name not in ticket:
                missing_tickets.append(f"工单 {idx}({ticket.get('ticket_id', '?')}) 缺少字段: {field_name}")
        
        # 检查类型正确性
        for field_name, field_info in fields_def.items():
            if field_name in ticket:
                value = ticket[field_name]
                expected_type = field_info["type"]
                
                # 类型校验
                is_valid = check_type(value, expected_type)
                if not is_valid:
                    invalid_tickets.append(
                        f"工单 {ticket.get('ticket_id', '?')} 字段 {field_name} "
                        f"类型错误: 期望 {expected_type}, 实际 {type(value).__name__}"
                    )
    
    # 汇总校验结果
    result_lines = []
    if not missing_tickets and not invalid_tickets:
        result_lines.append("✅ 字段校验通过：所有工单数据完整且类型正确")
    else:
        if missing_tickets:
            result_lines.append(f"⚠️  发现 {len(missing_tickets)} 个缺失字段问题:")
            result_lines.extend([f"   - {msg}" for msg in missing_tickets[:5]])
        if invalid_tickets:
            result_lines.append(f"⚠️  发现 {len(invalid_tickets)} 个类型错误:")
            result_lines.extend([f"   - {msg}" for msg in invalid_tickets[:5]])
    
    return {"validation_result": "\n".join(result_lines)}


def check_type(value: Any, expected_type: str) -> bool:
    """
    检查值的类型是否符合预期
    """
    if expected_type == "string":
        return isinstance(value, str)
    elif expected_type == "number":
        return isinstance(value, (int, float))
    elif expected_type == "boolean":
        return isinstance(value, bool)
    elif expected_type == "array":
        return isinstance(value, list)
    elif expected_type == "object":
        return isinstance(value, dict)
    return True


# ---------- [角色 ③：FieldAgent] 数据准备链路第 3 步 ----------
def detect_and_analyze_new_fields(state: AgentState) -> AgentState:
    """
    [FieldAgent · 角色③] 动态字段扩展分析

    以 task5_ticket_fields.md 定义的标准字段为基准，完成两件事：
      A) 标准字段健康度体检（无论是否有新字段都输出）：
         - 覆盖率：每个标准字段在工单中出现的比例
         - 非空率：非空值的比例（None / "" / [] / {} 视为空）
         - 类型符合性：实际类型与字段定义声明类型是否一致
      B) 新字段（标准字段之外）的检测与深入分析：
         - 类型推断、非空率、取值概览、与核心指标相关性提示

    无论是否存在新字段，都会在报告中输出"动态字段分析"章节的详细内容，
    避免 SupervisorC 因关键字缺失而误告警。
    """
    tickets = state["tickets"]
    fields_def = state["fields_definition"]
    standard_fields = set(fields_def.keys())

    # -------- 步骤1：收集所有工单里出现过的字段全集 --------
    all_field_occurrences = {}  # field_name -> {count, non_null_count, sample_values, types}
    for t in tickets:
        for field_name, value in t.items():
            if field_name not in all_field_occurrences:
                all_field_occurrences[field_name] = {
                    "count": 0,
                    "non_null_count": 0,
                    "sample_values": [],
                    "types": set(),
                }
            entry = all_field_occurrences[field_name]
            entry["count"] += 1
            # 统计非空（None / "" / [] / {} 视为空）
            is_null = value is None or value == "" or (isinstance(value, (list, dict)) and len(value) == 0)
            if not is_null:
                entry["non_null_count"] += 1
                # 采样示例值（仅保存非空样本，最多 20 条）
                if len(entry["sample_values"]) < 20:
                    try:
                        entry["sample_values"].append(value)
                    except Exception:
                        pass
            # 类型推断：按 Python 实际类型分类聚合
            entry["types"].add(type(value).__name__)

    total_tickets = len(tickets)

    # -------- 步骤2：标准字段健康度体检（无论有无新字段都做） --------
    # 用于在报告中输出"标准字段健康度"小节
    standard_health: list[dict[str, Any]] = []
    for field_name in sorted(standard_fields):
        info = fields_def[field_name]
        declared_type = info.get("type", "unknown")
        entry = all_field_occurrences.get(field_name, {"count": 0, "non_null_count": 0, "types": set()})
        # 覆盖率：出现该字段键的工单比例
        coverage_rate = round(entry["count"] / total_tickets * 100, 1) if total_tickets else 0.0
        # 非空率：在出现键的工单中，非空值的比例
        non_null_rate = round(entry["non_null_count"] / entry["count"] * 100, 1) if entry["count"] else 0.0
        # 类型符合性：实际类型集合是否与声明类型一致
        actual_types = entry["types"]
        type_map = {"int": "number", "float": "number", "str": "string",
                    "bool": "boolean", "list": "array", "dict": "object"}
        actual_business_types = {type_map.get(t, t) for t in actual_types}
        type_match = (declared_type in actual_business_types) if actual_business_types else False
        standard_health.append({
            "field_name": field_name,
            "declared_type": declared_type,
            "description": info.get("description", ""),
            "coverage_rate": coverage_rate,
            "non_null_rate": non_null_rate,
            "actual_types": sorted(actual_types),
            "type_match": type_match,
        })

    # -------- 步骤3：筛选"新字段"（不在标准字段中） --------
    new_field_names = sorted(f for f in all_field_occurrences.keys() if f not in standard_fields)
    analysis = {
        "has_new_fields": len(new_field_names) > 0,
        "total_tickets": total_tickets,
        "standard_fields": sorted(list(standard_fields)),
        "standard_fields_count": len(standard_fields),
        "standard_health": standard_health,   # 新增：标准字段健康度体检结果
        "new_field_names": new_field_names,
        "new_fields_count": len(new_field_names),
        "fields": {},  # field_name -> 详细分析结果
    }

    for field_name in new_field_names:
        entry = all_field_occurrences[field_name]
        non_null_rate = round(entry["non_null_count"] / total_tickets * 100, 1) if total_tickets else 0

        # 从实际类型集合推断字段"业务类型"（用于报告展示）
        types_set = entry["types"]
        if not types_set:
            inferred_type = "unknown"
        elif len(types_set) == 1:
            t_name = list(types_set)[0]
            if t_name in ("int", "float"):
                inferred_type = "number"
            elif t_name == "str":
                inferred_type = "string"
            elif t_name == "bool":
                inferred_type = "boolean"
            elif t_name == "list":
                inferred_type = "array"
            elif t_name == "dict":
                inferred_type = "object"
            else:
                inferred_type = t_name
        elif types_set <= {"int", "float"}:
            inferred_type = "number"
        else:
            inferred_type = "mixed(" + ",".join(sorted(types_set)) + ")"

        # 针对数值字段计算统计量，针对字符串/布尔给出取值分布
        samples = entry["sample_values"]
        value_overview = ""
        numeric_stats = None
        category_top = None
        if inferred_type == "number":
            numeric_values = [v for v in samples if isinstance(v, (int, float)) and not isinstance(v, bool)]
            if numeric_values:
                numeric_stats = {
                    "min": min(numeric_values),
                    "max": max(numeric_values),
                    "mean": round(sum(numeric_values) / len(numeric_values), 2),
                }
                value_overview = f"数值范围 {numeric_stats['min']} ~ {numeric_stats['max']}，均值 {numeric_stats['mean']}"
        elif inferred_type == "string" or inferred_type == "boolean":
            # 统计 Top 5 高频取值
            from collections import Counter
            cnt = Counter()
            for v in samples:
                cnt[str(v)] += 1
            top_items = cnt.most_common(5)
            category_top = top_items
            value_overview = "高频取值：" + "、".join(f"{k}({c})" for k, c in top_items)
        elif inferred_type == "array":
            array_lens = [len(v) for v in samples if isinstance(v, list)]
            if array_lens:
                value_overview = f"数组长度范围 min={min(array_lens)}, max={max(array_lens)}"
        elif inferred_type == "object":
            keys_union = set()
            for v in samples:
                if isinstance(v, dict):
                    keys_union.update(v.keys())
            value_overview = f"常见键：{', '.join(sorted(keys_union)[:10])}"

        # --------- 与核心指标的简单关联提示（启发式） ---------
        linkage_tips = []
        core_fields_for_linkage = {
            "satisfaction": "满意度",
            "is_resolved": "是否解决",
            "resolution_time_hours": "处理时长",
        }
        # 只对字段类型合适的新字段做关联提示
        if inferred_type in ("number", "string", "boolean"):
            for core_field, core_label in core_fields_for_linkage.items():
                # 确保核心字段在工单里存在
                if not all(core_field in t for t in tickets):
                    continue
                # 数值 vs 数值：计算同号比例（简化版相关性方向）
                if inferred_type == "number" and isinstance(tickets[0].get(core_field), (int, float)):
                    # 对值非空的对做排序一致性检验
                    pairs = []
                    for t in tickets:
                        nv = t.get(field_name)
                        cv = t.get(core_field)
                        if isinstance(nv, (int, float)) and isinstance(cv, (int, float)) and not isinstance(nv, bool) and not isinstance(cv, bool):
                            pairs.append((nv, cv))
                    if len(pairs) >= 5:
                        # 比较排序一致性（Spearman 简化近似）
                        import math
                        n = len(pairs)
                        sx = sorted(range(n), key=lambda i: pairs[i][0])
                        sy = sorted(range(n), key=lambda i: pairs[i][1])
                        rank_x = [0] * n
                        rank_y = [0] * n
                        for r, i in enumerate(sx):
                            rank_x[i] = r
                        for r, i in enumerate(sy):
                            rank_y[i] = r
                        d_sum = sum((rx - ry) ** 2 for rx, ry in zip(rank_x, rank_y))
                        denom = n * (n * n - 1) if n > 1 else 1
                        rho = 1 - 6 * d_sum / denom if denom != 0 else 0
                        if abs(rho) >= 0.5:
                            direction = "正相关" if rho > 0 else "负相关"
                            linkage_tips.append(
                                f"与「{core_label}」呈{direction}趋势（相关系数≈{round(rho, 2)}）"
                            )
                # 分类字段 vs 核心指标：按该新字段分组比较核心指标差异
                elif inferred_type in ("string", "boolean"):
                    groups = {}
                    for t in tickets:
                        key = str(t.get(field_name, ""))
                        if key not in groups:
                            groups[key] = []
                        cv = t.get(core_field)
                        if isinstance(cv, (int, float)) and not isinstance(cv, bool):
                            groups[key].append(cv)
                        elif isinstance(cv, bool):
                            groups[key].append(1 if cv else 0)
                    # 比较各组均值差异比例
                    means = {k: sum(vs) / len(vs) for k, vs in groups.items() if vs}
                    if len(means) >= 2:
                        mx = max(means.values())
                        mn = min(means.values())
                        if mn > 0 and mx / mn >= 1.5:
                            linkage_tips.append(
                                f"不同「{field_name}」取值之间，{core_label} 差异明显（最高组是最低组的 {round(mx / mn, 1)} 倍）"
                            )

        analysis["fields"][field_name] = {
            "field_name": field_name,
            "inferred_type": inferred_type,
            "coverage_count": entry["count"],
            "non_null_count": entry["non_null_count"],
            "non_null_rate": non_null_rate,
            "value_overview": value_overview,
            "numeric_stats": numeric_stats,
            "category_top": category_top,
            "linkage_tips": linkage_tips,
        }

    return {"new_fields_analysis": analysis}


# ---------- [角色 ⑤：CategoryAgent] 业务分析链路第 1 步 ----------
def analyze_categories(state: AgentState) -> AgentState:
    """
    [CategoryAgent · 角色⑤] 分类统计
    按工单 category 维度计算：工单量、已/未解决数、平均处理时长、平均满意度、满意度达标率
    供后续分类统计图、总体概况、关键洞察等多个节点复用
    """
    tickets = state["tickets"]
    categories = {}
    
    for ticket in tickets:
        cat = ticket["category"]
        if cat not in categories:
            categories[cat] = {
                "category": cat,
                "count": 0,
                "resolved_count": 0,
                "unresolved_count": 0,
                "total_resolution_time": 0,
                "satisfaction_sum": 0
            }
        
        cat_data = categories[cat]
        cat_data["count"] += 1
        
        if ticket["is_resolved"]:
            cat_data["resolved_count"] += 1
            cat_data["total_resolution_time"] += ticket["resolution_time_hours"]
        else:
            cat_data["unresolved_count"] += 1
        
        cat_data["satisfaction_sum"] += ticket["satisfaction"]
    
    # 计算派生指标
    result = []
    for cat_data in categories.values():
        count = cat_data["count"]
        resolved = cat_data["resolved_count"]
        cat_data["avg_resolution_time"] = (
            round(cat_data["total_resolution_time"] / resolved, 1)
            if resolved > 0 else 0
        )
        cat_data["avg_satisfaction"] = round(cat_data["satisfaction_sum"] / count, 2)
        cat_data["satisfaction_rate"] = round(
            (cat_data["satisfaction_sum"] / count) / 5 * 100, 1
        )
        result.append(cat_data)
    
    # 按工单数量降序排序
    result.sort(key=lambda x: x["count"], reverse=True)
    
    return {"category_stats": result}


# ---------- [角色 ⑥：TriageAgent] 业务分析链路第 2 步 ----------
def sort_unresolved_tickets(state: AgentState) -> AgentState:
    """
    [TriageAgent · 角色⑥] 工单分级排序
    负责未解决工单的"分诊"：按处理时长（降序）+ 优先级（高→中→低）两级排序
    输出报告置顶的"待处理工单列表"，保证紧急工单优先暴露给运营/主管
    """
    tickets = state["tickets"]
    
    # 筛选未解决工单
    unresolved = [t for t in tickets if not t["is_resolved"]]
    
    # 优先级权重映射（值越大优先级越高）
    priority_weights = {"高": 3, "中": 2, "低": 1}
    
    # 排序：先按处理时长降序，再按优先级降序
    # 使用 sorted 的多级排序特性
    sorted_tickets = sorted(
        unresolved,
        key=lambda t: (
            t["resolution_time_hours"],  # 主要排序：处理时长
            priority_weights.get(t["priority"], 0)  # 次要排序：优先级
        ),
        reverse=True  # 降序排列
    )
    
    return {"sorted_unresolved": sorted_tickets}


# ---------- [角色 ⑦：TrendAgent] 业务分析链路第 3 步 ----------
def analyze_time_series(state: AgentState) -> AgentState:
    """
    [TrendAgent · 角色⑦] 时序趋势分析
    按日期统计工单趋势，识别明显上升的问题分类

    分析内容：
    1. 每日工单总数趋势
    2. 各分类每日工单数量变化
    3. 将时间跨度分为前半段和后半段，对比各分类的增长情况
    4. 识别 3-7 天内明显上升的问题分类
    """
    from collections import defaultdict

    tickets = state["tickets"]

    # 按日期+分类统计工单数量
    daily_category = defaultdict(lambda: defaultdict(int))
    daily_total = defaultdict(int)

    for t in tickets:
        date = t["created_at"][:10]  # 提取 YYYY-MM-DD
        daily_category[date][t["category"]] += 1
        daily_total[date] += 1

    # 排序日期
    dates = sorted(daily_total.keys())
    if not dates:
        return {"time_series_data": {"dates": [], "daily_total": {}, "daily_category": {}, "rising_categories": []}}

    # 将时间跨度分为前半段和后半段，对比增长情况
    mid = len(dates) // 2
    first_half = dates[:mid] if mid > 0 else [dates[0]]
    second_half = dates[mid:] if mid > 0 else dates

    # 统计各分类在前半段、后半段的出现次数
    all_categories = set()
    for date in dates:
        all_categories.update(daily_category[date].keys())

    category_trend = []
    for cat in all_categories:
        first_count = sum(daily_category[d].get(cat, 0) for d in first_half)
        second_count = sum(daily_category[d].get(cat, 0) for d in second_half)
        # 计算变化率和增长率
        if first_count > 0:
            change_pct = round((second_count - first_count) / first_count * 100, 1)
        else:
            change_pct = float('inf') if second_count > 0 else 0
        category_trend.append({
            "category": cat,
            "first_half_count": first_count,
            "second_half_count": second_count,
            "change": second_count - first_count,
            "change_pct": change_pct,
            "is_rising": second_count > first_count
        })

    # 按增长率降序排序，识别上升最明显的分类
    category_trend.sort(key=lambda x: x["change"], reverse=True)

    # 筛选明显上升的分类（后半段比前半段增加 >=2 条）
    rising_categories = [c for c in category_trend if c["change"] >= 2]

    return {"time_series_data": {
        "dates": dates,
        "daily_total": dict(daily_total),
        "daily_category": {d: dict(daily_category[d]) for d in dates},
        "category_trend": category_trend,
        "rising_categories": rising_categories,
        "first_half_dates": first_half,
        "second_half_dates": second_half
    }}


# ---------- [角色 ⑧：PatternAgent] 业务分析链路第 4 步 ----------
def analyze_recurring_issues(state: AgentState) -> AgentState:
    """
    [PatternAgent · 角色⑧] 反复出现问题模式识别

    由于数据中无客户ID字段，采用两种策略识别反复出现的问题：
    1. 文本相似度分析：使用 SequenceMatcher 计算描述间相似度，
       找出高度相似的工单对（可能来自同一客户重复提交）
    2. 关键词模式聚类：提取描述中的关键问题模式，
       识别同一类问题被多次提出的情况
    """
    from difflib import SequenceMatcher
    from collections import defaultdict

    tickets = state["tickets"]

    # ---------- 策略1：文本相似度分析 ----------
    # 对所有工单两两比较描述相似度，找出高度相似的工单对
    similar_pairs = []
    threshold = 0.45  # 相似度阈值，超过则视为可能的重复提交

    for i in range(len(tickets)):
        for j in range(i + 1, len(tickets)):
            t1, t2 = tickets[i], tickets[j]
            # 计算描述文本相似度
            sim = SequenceMatcher(None, t1["description"], t2["description"]).ratio()
            if sim >= threshold:
                similar_pairs.append({
                    "ticket_a": t1["ticket_id"],
                    "ticket_b": t2["ticket_id"],
                    "category_a": t1["category"],
                    "category_b": t2["category"],
                    "similarity": round(sim, 2),
                    "desc_a": t1["description"],
                    "desc_b": t2["description"]
                })

    # 按相似度降序排序
    similar_pairs.sort(key=lambda x: x["similarity"], reverse=True)

    # ---------- 策略2：关键词模式聚类 ----------
    # 定义业务关键词模式，识别反复出现的问题主题
    keyword_patterns = [
        {"pattern": "重复扣款", "keywords": ["重复扣", "扣了两次", "两个都扣", "多扣"]},
        {"pattern": "退款未到账", "keywords": ["退款", "钱还没退", "没退", "退给我", "什么时候退"]},
        {"pattern": "物流停滞", "keywords": ["物流", "没更新", "没发货", "没收到", "签收但"]},
        {"pattern": "支付成功订单异常", "keywords": ["支付成功", "扣款成功", "订单没", "订单显示", "订单还是"]},
        {"pattern": "客服体验差", "keywords": ["客服", "机器人", "不回答", "态度", "等了", "没人接"]},
        {"pattern": "退货运费争议", "keywords": ["运费", "垫付", "报销", "快递费"]},
    ]

    pattern_groups = []
    for p in keyword_patterns:
        matched = []
        for t in tickets:
            desc = t["description"]
            # 检查描述是否命中任一关键词
            if any(kw in desc for kw in p["keywords"]):
                matched.append({
                    "ticket_id": t["ticket_id"],
                    "category": t["category"],
                    "description": desc,
                    "created_at": t["created_at"]
                })
        if len(matched) >= 2:
            pattern_groups.append({
                "pattern": p["pattern"],
                "count": len(matched),
                "tickets": matched
            })

    # 按出现次数降序排序
    pattern_groups.sort(key=lambda x: x["count"], reverse=True)

    return {"recurring_data": {
        "similar_pairs": similar_pairs,
        "pattern_groups": pattern_groups
    }}


# ---------- [角色 ⑨：SlaAgent] 业务分析链路第 5 步 ----------
def analyze_resolution_time_distribution(state: AgentState) -> AgentState:
    """
    [SlaAgent · 角色⑨] SLA 合规检测 + 处理时效分布

    分析内容：
    1. 处理时效直方图分布（按区间分桶）
    2. 各分类处理时长箱线图统计量（min/max/median/mean）
    3. SLA 合规检测：高优先级应在 24h 内处理，中优先级 48h，低优先级 72h
    4. 超时工单列表
    """
    tickets = state["tickets"]

    sla_hours = {"高": 24, "中": 48, "低": 72}

    resolved_times = [t["resolution_time_hours"] for t in tickets if t["is_resolved"]]
    unresolved_tickets = [t for t in tickets if not t["is_resolved"]]

    bins = [(0, 6, "0-6h"), (6, 12, "6-12h"), (12, 24, "12-24h"),
            (24, 48, "24-48h"), (48, 72, "48-72h"), (72, float('inf'), ">72h")]
    distribution = []
    for low, high, label in bins:
        count = sum(1 for t in resolved_times if low <= t < high)
        distribution.append({"label": label, "count": count})

    category_times = {}
    for t in tickets:
        cat = t["category"]
        if cat not in category_times:
            category_times[cat] = []
        if t["is_resolved"]:
            category_times[cat].append(t["resolution_time_hours"])

    category_stats = []
    for cat, times in category_times.items():
        if times:
            sorted_times = sorted(times)
            n = len(sorted_times)
            median = sorted_times[n // 2] if n % 2 == 1 else (sorted_times[n//2 - 1] + sorted_times[n//2]) / 2
            category_stats.append({
                "category": cat,
                "count": len(times),
                "min": min(times),
                "max": max(times),
                "median": round(median, 1),
                "mean": round(sum(times) / n, 1)
            })
        else:
            category_stats.append({
                "category": cat,
                "count": 0, "min": "-", "max": "-", "median": "-", "mean": "-"
            })
    category_stats.sort(key=lambda x: x["count"], reverse=True)

    sla_violations = []
    for t in tickets:
        priority = t["priority"]
        sla_limit = sla_hours.get(priority, 72)
        actual_time = t["resolution_time_hours"]

        if t["is_resolved"]:
            if actual_time > sla_limit:
                sla_violations.append({
                    "ticket_id": t["ticket_id"],
                    "category": t["category"],
                    "priority": priority,
                    "sla_limit": sla_limit,
                    "actual_time": actual_time,
                    "overtime": round(actual_time - sla_limit, 1),
                    "satisfaction": t["satisfaction"],
                    "status": "已解决超时"
                })
        else:
            if actual_time > sla_limit:
                sla_violations.append({
                    "ticket_id": t["ticket_id"],
                    "category": t["category"],
                    "priority": priority,
                    "sla_limit": sla_limit,
                    "actual_time": actual_time,
                    "overtime": round(actual_time - sla_limit, 1),
                    "satisfaction": t["satisfaction"],
                    "status": "处理中超时"
                })

    sla_violations.sort(key=lambda x: x["overtime"], reverse=True)

    violation_by_cat = {}
    for v in sla_violations:
        cat = v["category"]
        if cat not in violation_by_cat:
            violation_by_cat[cat] = {"count": 0, "total_overtime": 0}
        violation_by_cat[cat]["count"] += 1
        violation_by_cat[cat]["total_overtime"] += v["overtime"]

    priority_stats = {}
    for t in tickets:
        p = t["priority"]
        if p not in priority_stats:
            priority_stats[p] = {"resolved_times": [], "unresolved_count": 0, "total": 0}
        priority_stats[p]["total"] += 1
        if t["is_resolved"]:
            priority_stats[p]["resolved_times"].append(t["resolution_time_hours"])
        else:
            priority_stats[p]["unresolved_count"] += 1

    priority_effect = []
    for p in ["高", "中", "低"]:
        if p in priority_stats:
            data = priority_stats[p]
            times = data["resolved_times"]
            avg = round(sum(times) / len(times), 1) if times else 0
            priority_effect.append({
                "priority": p,
                "total": data["total"],
                "resolved": len(times),
                "unresolved": data["unresolved_count"],
                "avg_resolution_time": avg,
                "sla_limit": sla_hours.get(p, 72)
            })

    priority_order = {"高": 0, "中": 1, "低": 2}
    priority_effect.sort(key=lambda x: priority_order.get(x["priority"], 3))

    return {"resolution_data": {
        "distribution": distribution,
        "category_time_stats": category_stats,
        "sla_hours": sla_hours,
        "sla_violations": sla_violations,
        "violation_by_category": violation_by_cat,
        "priority_effect": priority_effect
    }}


# ---------- [角色 ⑩：AnomalyAgent] 业务分析链路第 6 步 ----------
def detect_anomalies(state: AgentState) -> AgentState:
    """
    [AnomalyAgent · 角色⑩] 综合异常信号检测
    识别值得主管关注的异常信号，并提供判断依据

    检测类型：
    1. 处理超时异常：SLA 违规的工单
    2. 满意度异常：满意度显著低于平均水平的分类
    3. 优先级执行异常：高优先级工单处理时长未优于低优先级
    4. 趋势异常：突然上升的问题分类
    5. 重复问题异常：反复出现的高频问题主题
    """
    tickets = state["tickets"]
    category_stats = state.get("category_stats", [])
    time_series_data = state.get("time_series_data")
    recurring_data = state.get("recurring_data")

    anomalies = []

    total = len(tickets)
    avg_satisfaction = sum(t["satisfaction"] for t in tickets) / total if total > 0 else 0

    sla_hours = {"高": 24, "中": 48, "低": 72}
    for t in tickets:
        p = t["priority"]
        limit = sla_hours.get(p, 72)
        if t["resolution_time_hours"] > limit:
            anomalies.append({
                "type": "处理超时",
                "severity": "high" if t["resolution_time_hours"] > limit * 1.5 else "medium",
                "description": f"工单 {t['ticket_id']}（{t['category']}）{t['priority']}优先级，"
                               f"处理时长 {t['resolution_time_hours']}h，超 SLA 标准 {limit}h"
                               f"（超出 {round((t['resolution_time_hours'] - limit) / limit * 100)}%）",
                "evidence": f"SLA 标准：{p}优先级应在 {limit}h 内处理；实际：{t['resolution_time_hours']}h",
                "suggestion": "立即跟进，排查卡点原因"
            })

    for stat in category_stats:
        if stat["count"] >= 3 and stat["avg_satisfaction"] <= 2.0:
            anomalies.append({
                "type": "满意度异常",
                "severity": "high" if stat["avg_satisfaction"] <= 1.5 else "medium",
                "description": f"分类「{stat['category']}」满意度 {stat['avg_satisfaction']}/5.0，"
                               f"显著低于整体平均 {round(avg_satisfaction, 2)}/5.0",
                "evidence": f"样本量：{stat['count']} 条工单；低满意度(≤2分)占比："
                           f"{round(sum(1 for t in tickets if t['category'] == stat['category'] and t['satisfaction'] <= 2) / stat['count'] * 100)}%",
                "suggestion": "复盘该类问题的处理流程，分析客户不满根因"
            })

    priority_effect = {}
    for t in tickets:
        p = t["priority"]
        if p not in priority_effect:
            priority_effect[p] = []
        if t["is_resolved"]:
            priority_effect[p].append(t["resolution_time_hours"])

    high_avg = sum(priority_effect.get("高", [])) / len(priority_effect.get("高", [1])) if priority_effect.get("高") else float('inf')
    low_avg = sum(priority_effect.get("低", [])) / len(priority_effect.get("低", [1])) if priority_effect.get("低") else 0

    if high_avg > low_avg and priority_effect.get("高") and priority_effect.get("低"):
        anomalies.append({
            "type": "优先级执行异常",
            "severity": "high",
            "description": f"高优先级平均处理时长 {round(high_avg, 1)}h，反而长于低优先级 {round(low_avg, 1)}h",
            "evidence": f"高优先级样本 {len(priority_effect['高'])} 条；低优先级样本 {len(priority_effect['低'])} 条",
            "suggestion": "检查优先级调度机制是否生效，高优先级工单应被优先处理"
        })

    if time_series_data and time_series_data.get("rising_categories"):
        for rising in time_series_data["rising_categories"]:
            if rising["change_pct"] != float('inf') and rising["change_pct"] >= 100:
                anomalies.append({
                    "type": "趋势异常",
                    "severity": "high" if rising["change_pct"] >= 200 else "medium",
                    "description": f"分类「{rising['category']}」后半段工单增长 {rising['change_pct']}%"
                                   f"（{rising['first_half_count']}→{rising['second_half_count']}）",
                    "evidence": f"前半段 vs 后半段工单数量对比；增长 {rising['change']} 条",
                    "suggestion": "排查该类问题增长的根因，是否为系统性问题"
                })

    if recurring_data and recurring_data.get("pattern_groups"):
        top = recurring_data["pattern_groups"][0]
        if top["count"] >= 5:
            anomalies.append({
                "type": "高频重复问题",
                "severity": "high" if top["count"] >= 8 else "medium",
                "description": f"问题主题「{top['pattern']}」被反复提及 {top['count']} 次",
                "evidence": f"涉及工单：{', '.join(t['ticket_id'] for t in top['tickets'][:5])}...",
                "suggestion": "从产品或系统层面根除此类问题，避免重复工单"
            })

    severity_order = {"high": 0, "medium": 1, "low": 2}
    anomalies.sort(key=lambda x: severity_order.get(x["severity"], 3))

    severity_counts = {"high": 0, "medium": 0, "low": 0}
    for a in anomalies:
        severity_counts[a["severity"]] = severity_counts.get(a["severity"], 0) + 1

    return {"anomalies_data": {
        "anomalies": anomalies,
        "total_count": len(anomalies),
        "severity_counts": severity_counts,
        "anomaly_types": list(set(a["type"] for a in anomalies))
    }}


# ---------- [角色 ④：SupervisorA] 数据准备链路检查点 ----------
def supervisor_checkpoint_data(state: AgentState) -> AgentState:
    """
    [SupervisorA · 角色④] 数据阶段总检
    在 DataAgent + QualityAgent + FieldAgent 工作完成后执行：
      1) 校验 tickets 非空、标准字段定义加载成功
      2) 校验标准字段在工单中的平均覆盖率（≥95%视为通过）
      3) 记录警告到 supervisor_log，供下游角色参考
      4) 如发现致命问题（空数据/标准字段缺失>50%），抛出中断信号
    """
    from datetime import datetime
    warnings: list[str] = []
    errors: list[str] = []

    tickets = state.get("tickets") or []
    fields_def = state.get("fields_definition") or {}

    # 致命检查 1：工单非空
    if not tickets:
        errors.append("工单列表为空（0 条），后续分析无意义")
    # 致命检查 2：字段定义加载成功
    if not fields_def:
        errors.append("未能加载 task5_ticket_fields.md 标准字段定义，QualityAgent/FieldAgent 无法工作")

    # 质量检查：标准字段覆盖率
    if tickets and fields_def:
        total = len(tickets) * len(fields_def)
        miss = 0
        for t in tickets:
            for fn in fields_def:
                if fn not in t:
                    miss += 1
        if total > 0:
            coverage = round((total - miss) / total * 100, 2)
        else:
            coverage = 0.0
        if coverage < 95:
            warnings.append(f"标准字段覆盖率仅 {coverage}%，低于 95% 阈值，需关注缺失字段")
        if coverage < 50:
            errors.append(f"标准字段覆盖率仅 {coverage}%，已低于 50% 底线，数据可能严重损坏")

    # 新字段检查提醒（仅提示，不阻塞）
    nf = state.get("new_fields_analysis") or {}
    if nf.get("has_new_fields"):
        warnings.append(
            f"检测到 {nf.get('new_fields_count', 0)} 个非标准字段：{', '.join(nf.get('new_field_names', []))}，"
            f"FieldAgent 已给出分析，请报告章节留意"
        )

    if errors:
        # 致命错误：直接抛出，避免下游以脏数据继续运行
        raise RuntimeError(
            "[SupervisorA 拦截] 数据阶段校验失败:\n  - " + "\n  - ".join(errors)
        )

    entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "checkpoint": "SupervisorA (数据阶段)",
        "tickets_count": len(tickets),
        "standard_fields_count": len(fields_def),
        "warnings": warnings,
        "conclusion": "通过" if not warnings else "通过（有警告）",
    }
    prev_log = list(state.get("supervisor_log") or [])
    prev_log.append(entry)
    return {"supervisor_log": prev_log}


# ---------- [角色 ⑪：SupervisorB] 业务分析链路检查点 ----------
def supervisor_checkpoint_analysis(state: AgentState) -> AgentState:
    """
    [SupervisorB · 角色⑪] 分析阶段审查
    在 CategoryAgent → TriageAgent → TrendAgent → PatternAgent → SlaAgent → AnomalyAgent 全部结束后执行：
      1) 检查 6 个核心分析产物是否齐全，缺失则尝试补空结构，避免报告节点 KeyError
      2) 审查各分析结果的业务合理性（比如分类统计总数是否与工单总数一致）
      3) 输出一条分析摘要（供报告复用、也可用于 Web 顶部信息卡）
    """
    from datetime import datetime

    total = len(state.get("tickets") or [])
    warnings: list[str] = []

    # 对必须存在的 dict/list 结果，缺失就补空，保证下游 ReportAgent 无需自己做非空判断
    patch: dict[str, Any] = {}
    if not state.get("category_stats"):
        patch["category_stats"] = []
        warnings.append("分类统计结果为空，已补空列表兜底")
    if not state.get("sorted_unresolved"):
        patch["sorted_unresolved"] = []
    if not state.get("time_series_data"):
        patch["time_series_data"] = {
            "dates": [], "daily_total": {}, "daily_category": {},
            "rising_categories": [], "category_trend": [],
            "first_half_dates": [], "second_half_dates": [],
        }
        warnings.append("时序分析结果为空，已补空结构兜底")
    if not state.get("recurring_data"):
        patch["recurring_data"] = {"similar_pairs": [], "pattern_groups": []}
        warnings.append("重复问题模式为空，已补空结构兜底")
    if not state.get("resolution_data"):
        patch["resolution_data"] = {
            "distribution": [], "category_time_stats": [], "sla_hours": {},
            "sla_violations": [], "violation_by_category": {}, "priority_effect": [],
        }
        warnings.append("SLA/时效分析结果为空，已补空结构兜底")
    if not state.get("anomalies_data"):
        patch["anomalies_data"] = {
            "anomalies": [], "total_count": 0,
            "severity_counts": {"high": 0, "medium": 0, "low": 0}, "anomaly_types": [],
        }
        warnings.append("异常检测结果为空，已补空结构兜底")

    # 合理性审查：分类统计合计是否等于工单总数
    if state.get("category_stats") and total > 0:
        stat_sum = sum(s.get("count", 0) for s in state["category_stats"])
        if stat_sum != total:
            warnings.append(f"分类统计工单合计 {stat_sum} ≠ 工单总数 {total}，可能存在工单未被分类")

    entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "checkpoint": "SupervisorB (分析阶段)",
        "patch_count": len(patch),
        "warnings": warnings,
        "conclusion": "通过" if not warnings else "通过（有警告+补齐）",
    }
    prev_log = list(state.get("supervisor_log") or [])
    prev_log.append(entry)
    patch["supervisor_log"] = prev_log
    return patch


# ---------- [角色 ⑫：VisualAgent] 可视化链路（制图 4 步） ----------
def generate_chart(state: AgentState) -> AgentState:
    """
    [VisualAgent · 图1] 分类统计双 Y 轴组合图
    左 Y 轴：堆叠柱状图（已解决 + 未解决工单数量）
    右 Y 轴：折线图（平均满意度评分）
    """
    category_stats = state["category_stats"]
    
    # 提取数据
    categories = [s["category"] for s in category_stats]
    resolved_counts = [s["resolved_count"] for s in category_stats]
    unresolved_counts = [s["unresolved_count"] for s in category_stats]
    avg_satisfaction = [s["avg_satisfaction"] for s in category_stats]
    
    # 创建图表和主坐标轴
    fig, ax1 = plt.subplots(figsize=(10, 5.5))
    x = range(len(categories))
    bar_width = 0.55
    
    # 左 Y 轴：堆叠柱状图（已解决 + 未解决）
    ax1.bar(x, resolved_counts, bar_width, label="已解决", color="#4CAF50", alpha=0.85)
    ax1.bar(x, unresolved_counts, bar_width, bottom=resolved_counts,
            label="未解决", color="#F44336", alpha=0.85)
    
    # 在柱子顶部标注总工单数
    for i, (r, u) in enumerate(zip(resolved_counts, unresolved_counts)):
        ax1.text(i, r + u + 0.3, str(r + u), ha="center", va="bottom", fontsize=10, fontweight="bold")
    
    # 左 Y 轴样式设置
    ax1.set_xlabel("问题分类", fontsize=12)
    ax1.set_ylabel("工单数量", fontsize=12, color="#333333")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(categories, fontsize=10)
    ax1.tick_params(axis="y", labelcolor="#333333")
    ax1.set_ylim(0, max(r + u for r, u in zip(resolved_counts, unresolved_counts)) * 1.25)
    
    # 右 Y 轴：平均满意度折线图
    ax2 = ax1.twinx()
    ax2.plot(x, avg_satisfaction, color="#FF9800", marker="o", markersize=8,
             linewidth=2.5, label="平均满意度")
    
    # 在每个数据点上方标注满意度数值
    for i, sat in enumerate(avg_satisfaction):
        ax2.text(i, sat + 0.15, f"{sat}", ha="center", va="bottom",
                 fontsize=9, color="#FF9800", fontweight="bold")
    
    # 右 Y 轴样式设置
    ax2.set_ylabel("平均满意度 (1-5)", fontsize=12, color="#FF9800")
    ax2.tick_params(axis="y", labelcolor="#FF9800")
    ax2.set_ylim(0, 5.5)
    
    # 添加满意度达标参考线（3分）
    ax2.axhline(y=3, color="#FF9800", linestyle="--", alpha=0.4, linewidth=1)
    ax2.text(len(categories) - 0.5, 3.05, "达标线 3.0", fontsize=8, color="#FF9800", alpha=0.7)
    
    # 合并图例
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=10)
    
    # 标题和网格
    plt.title("各分类工单数量与满意度分析", fontsize=14, fontweight="bold", pad=15)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)
    
    # 调整布局并保存
    plt.tight_layout()
    # 图表统一存放到 report_dir/charts/ 子目录
    _base_dir = state.get("report_dir", os.path.join(os.path.dirname(os.path.abspath(__file__)), "report"))
    _charts_dir = os.path.join(_base_dir, "charts")
    os.makedirs(_charts_dir, exist_ok=True)
    chart_path = os.path.join(_charts_dir, "分类统计图.png")
    fig.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    
    return {"chart_filename": "charts/" + os.path.basename(chart_path)}


def generate_time_series_chart(state: AgentState) -> AgentState:
    """
    [VisualAgent · 图2] 时序趋势堆叠面积图
    展示各分类的每日工单数量变化趋势，从 state["time_series_data"] 读取数据
    """
    time_series_data = state["time_series_data"]
    dates = time_series_data["dates"]
    daily_category = time_series_data["daily_category"]

    # 收集所有分类
    all_cats = set()
    for d in dates:
        all_cats.update(daily_category[d].keys())
    all_cats = sorted(all_cats)

    # 为每个分类准备每日数据序列
    cat_data = {}
    for cat in all_cats:
        cat_data[cat] = [daily_category[d].get(cat, 0) for d in dates]

    # 简化日期标签（只保留月-日）
    date_labels = [d[5:] for d in dates]

    # 创建图表
    fig, ax = plt.subplots(figsize=(11, 5.5))

    # 配色方案
    colors = ["#3498db", "#e74c3c", "#2ecc71", "#f39c12", "#9b59b6", "#1abc9c", "#e67e22"]

    # 绘制堆叠面积图
    x = range(len(dates))
    bottom = [0] * len(dates)
    for i, cat in enumerate(all_cats):
        values = cat_data[cat]
        ax.fill_between(x, bottom, [b + v for b, v in zip(bottom, values)],
                        alpha=0.7, label=cat, color=colors[i % len(colors)])
        # 在面积上方标注每日数值（仅当值>0时）
        for j, v in enumerate(values):
            if v > 0:
                ax.text(j, bottom[j] + v / 2, str(v), ha="center", va="center", fontsize=7, color="white", fontweight="bold")
        bottom = [b + v for b, v in zip(bottom, values)]

    # 标注每日总数
    for j, total in enumerate(time_series_data["daily_total"].get(d, 0) for d in dates):
        ax.text(j, total + 0.3, str(total), ha="center", va="bottom", fontsize=9, fontweight="bold", color="#333")

    # 标记前后半段分界线
    mid = len(dates) // 2
    if mid > 0 and mid < len(dates):
        ax.axvline(x=mid - 0.5, color="#e74c3c", linestyle="--", alpha=0.6, linewidth=1.5)
        ax.text(mid - 0.5, max(bottom) * 0.95, "← 前半段 | 后半段 →", fontsize=8, color="#e74c3c", ha="center")

    # 坐标轴设置
    ax.set_xlabel("日期", fontsize=12)
    ax.set_ylabel("工单数量", fontsize=12)
    ax.set_xticks(list(x))
    ax.set_xticklabels(date_labels, fontsize=9, rotation=30)
    ax.set_ylim(0, max(bottom) * 1.2)

    # 图例和标题
    ax.legend(loc="upper left", fontsize=9, ncol=3)
    plt.title("每日工单数量时序趋势（按分类堆叠）", fontsize=14, fontweight="bold", pad=15)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    # 调整布局并保存
    plt.tight_layout()
    # 图表统一存放到 report_dir/charts/ 子目录
    _base_dir = state.get("report_dir", os.path.join(os.path.dirname(os.path.abspath(__file__)), "report"))
    _charts_dir = os.path.join(_base_dir, "charts")
    os.makedirs(_charts_dir, exist_ok=True)
    chart_path = os.path.join(_charts_dir, "时序趋势图.png")
    fig.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {"time_series_chart": "charts/" + os.path.basename(chart_path)}


def generate_resolution_time_chart(state: AgentState) -> AgentState:
    """
    [VisualAgent · 图3] 处理时效分布图
    包含两部分：上方处理时长直方图、下方各分类箱线图
    从 state["resolution_data"] 读取数据
    """
    resolution_data = state["resolution_data"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), gridspec_kw={'height_ratios': [1, 1.5]})

    dist = resolution_data["distribution"]
    labels = [d["label"] for d in dist]
    counts = [d["count"] for d in dist]
    bar_colors = ["#2ECC71", "#27AE60", "#F1C40F", "#E67E22", "#E74C3C", "#8B0000"]
    bars = ax1.bar(labels, counts, color=bar_colors[:len(dist)], edgecolor="white", linewidth=1.2)
    for bar, count in zip(bars, counts):
        if count > 0:
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                    str(count), ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax1.set_xlabel("处理时长区间", fontsize=11)
    ax1.set_ylabel("工单数量", fontsize=11)
    ax1.set_title("处理时效分布", fontsize=13, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.3)

    cat_stats = resolution_data["category_time_stats"]
    cat_names = [cs["category"] for cs in cat_stats]
    medians = [cs["median"] if cs["median"] != "-" else 0 for cs in cat_stats]
    means = [cs["mean"] if cs["mean"] != "-" else 0 for cs in cat_stats]
    mins = [cs["min"] if cs["min"] != "-" else 0 for cs in cat_stats]
    maxs = [cs["max"] if cs["max"] != "-" else 0 for cs in cat_stats]

    x = range(len(cat_names))
    box_colors = ["#3498DB", "#E74C3C", "#2ECC71", "#F39C12", "#9B59B6", "#1ABC9C"]
    for i in range(len(cat_names)):
        bp_data = [mins[i], means[i], medians[i], means[i], maxs[i]]
        bp = ax2.boxplot([bp_data], positions=[i], widths=0.5, patch_artist=True,
                         boxprops=dict(facecolor=box_colors[i % len(box_colors)], alpha=0.7),
                         medianprops=dict(color="white", linewidth=2))
        ax2.text(i, maxs[i] + 1, f"max:{maxs[i]}h", ha="center", va="bottom", fontsize=7, color="#555")
        if mins[i] > 0:
            ax2.text(i, mins[i] - 1, f"min:{mins[i]}h", ha="center", va="top", fontsize=7, color="#555")

    for i, cs in enumerate(cat_stats):
        count = cs["count"] if cs["count"] > 0 else 1
        ax2.text(i, -3, f"n={count}", ha="center", va="top", fontsize=8, color="#666")

    ax2.set_xticks(list(x))
    ax2.set_xticklabels(cat_names, fontsize=10)
    ax2.set_ylabel("处理时长 (小时)", fontsize=11)
    ax2.set_title("各分类处理时长箱线图", fontsize=13, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.3)

    plt.tight_layout()
    # 图表统一存放到 report_dir/charts/ 子目录
    _base_dir = state.get("report_dir", os.path.join(os.path.dirname(os.path.abspath(__file__)), "report"))
    _charts_dir = os.path.join(_base_dir, "charts")
    os.makedirs(_charts_dir, exist_ok=True)
    chart_path = os.path.join(_charts_dir, "处理时效分布图.png")
    fig.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {"resolution_chart": "charts/" + os.path.basename(chart_path)}


def generate_heatmap(state: AgentState) -> AgentState:
    """
    [VisualAgent · 图4] 优先级×处理时长交叉热力图
    展示不同优先级工单在各时长区间的分布密度，从 state["tickets"] 读取数据
    """
    import numpy as np

    tickets = state["tickets"]

    priorities = ["高", "中", "低"]
    time_bins = [(0, 6, "0-6h"), (6, 12, "6-12h"), (12, 24, "12-24h"),
                 (24, 48, "24-48h"), (48, 72, "48-72h"), (72, float('inf'), ">72h")]

    matrix = np.zeros((len(priorities), len(time_bins)))
    for t in tickets:
        p_idx = priorities.index(t["priority"]) if t["priority"] in priorities else -1
        if p_idx < 0:
            continue
        for b_idx, (low, high, _) in enumerate(time_bins):
            if low <= t["resolution_time_hours"] < high:
                matrix[p_idx][b_idx] += 1
                break

    fig, ax = plt.subplots(figsize=(9, 4.5))
    im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto")

    for i in range(len(priorities)):
        for j in range(len(time_bins)):
            val = int(matrix[i][j])
            if val > 0:
                text_color = "white" if val >= 3 else "#333"
                ax.text(j, i, str(val), ha="center", va="center", fontsize=11,
                        fontweight="bold", color=text_color)

    ax.set_xticks(range(len(time_bins)))
    ax.set_xticklabels([b[2] for b in time_bins], fontsize=10)
    ax.set_yticks(range(len(priorities)))
    ax.set_yticklabels(priorities, fontsize=11, fontweight="bold")

    sla_boundaries = [
        (2, 0, "高优先级SLA\n(24h)"),
        (4, 1, "中优先级SLA\n(48h)"),
        (5, 2, "低优先级SLA\n(72h)"),
    ]
    for bin_idx, row_idx, label in sla_boundaries:
        ax.annotate(label, xy=(bin_idx + 0.5, row_idx), fontsize=7,
                   color="#e74c3c", fontweight="bold", ha="left", va="center")

    plt.colorbar(im, ax=ax, label="工单数量")
    ax.set_xlabel("处理时长区间", fontsize=12)
    ax.set_ylabel("优先级", fontsize=12)
    ax.set_title("优先级 × 处理时长 交叉热力图", fontsize=14, fontweight="bold", pad=15)

    plt.tight_layout()
    # 图表统一存放到 report_dir/charts/ 子目录
    _base_dir = state.get("report_dir", os.path.join(os.path.dirname(os.path.abspath(__file__)), "report"))
    _charts_dir = os.path.join(_base_dir, "charts")
    os.makedirs(_charts_dir, exist_ok=True)
    chart_path = os.path.join(_charts_dir, "优先级时长热力图.png")
    fig.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {"heatmap_chart": "charts/" + os.path.basename(chart_path)}


# ---------- [角色 ⑬：ReportAgent] 报告链路第 1 步 ----------
def generate_report(state: AgentState) -> AgentState:
    """
    [ReportAgent · 角色⑬] 报告编写
    汇总所有分析结果，输出完整的 Markdown 报告，内容包括：
      1. 总体概况  2. 未解决工单列表（置顶）  3. 数据质量校验  4. 动态字段分析
      5. 分类统计 + 图  6. 时序趋势 + 图  7. SLA/时效分布 + 图  8. 异常检测
      9. 反复问题/优先级热力图  10. 关键洞察与建议（综合 Supervisor 审查意见）
    """
    tickets = state["tickets"]
    validation_result = state["validation_result"]
    category_stats = state["category_stats"]
    sorted_unresolved = state["sorted_unresolved"]
    chart_filename = state.get("chart_filename")  # 可视化图表文件名（可能为空）
    time_series_data = state.get("time_series_data")  # 时序分析结果（可能为空）
    time_series_chart = state.get("time_series_chart")  # 时序趋势图文件名（可能为空）
    recurring_data = state.get("recurring_data")  # 反复出现问题分析结果（可能为空）
    resolution_data = state.get("resolution_data")  # 处理时效分布分析结果（可能为空）
    resolution_chart = state.get("resolution_chart")  # 处理时效分布图文件名（可能为空）
    heatmap_chart = state.get("heatmap_chart")  # 优先级×时长热力图文件名（可能为空）
    anomalies_data = state.get("anomalies_data")  # 异常检测结果（可能为空）
    new_fields_analysis = state.get("new_fields_analysis")  # 动态字段检测结果（可能为空）
    
    total = len(tickets)
    resolved = sum(1 for t in tickets if t["is_resolved"])
    unresolved = total - resolved
    resolution_rate = round(resolved / total * 100, 1) if total > 0 else 0
    
    # 计算整体指标
    avg_satisfaction = round(
        sum(t["satisfaction"] for t in tickets) / total, 2
    )
    low_satisfaction_count = sum(1 for t in tickets if t["satisfaction"] <= 2)
    
    # 构建报告
    report_sections = []
    
    # 报告标题
    report_sections.append("# 工单数据分析报告\n")
    
    # 1. 未解决工单汇总（优先展示，置顶）
    report_sections.append("## ⚠️ 一、未解决工单汇总（优先级排序）\n")
    report_sections.append("> 以下工单按 **处理时长从长到短**、**优先级从高到低** 排序\n")
    
    if sorted_unresolved:
        report_sections.append(f"### 待处理工单列表（共 {len(sorted_unresolved)} 条）\n")
        report_sections.append("| 序号 | 工单ID | 分类 | 优先级 | 处理时长(h) | 满意度 | 问题描述 |")
        report_sections.append("|------|--------|------|--------|-------------|--------|----------|")
        for idx, t in enumerate(sorted_unresolved, 1):
            desc_short = t["description"][:30] + ("..." if len(t["description"]) > 30 else "")
            report_sections.append(
                f"| {idx} | {t['ticket_id']} | {t['category']} | "
                f"{t['priority']} | {t['resolution_time_hours']} | "
                f"{t['satisfaction']}/5 | {desc_short} |"
            )
        report_sections.append("")
        
        # 紧急程度说明
        critical_count = sum(1 for t in sorted_unresolved if t["resolution_time_hours"] >= 72)
        high_priority = sum(1 for t in sorted_unresolved if t["priority"] == "高")
        report_sections.append(f"**紧急程度分析：**")
        report_sections.append(f"- 🚨 超 72 小时未处理工单：**{critical_count}** 条")
        report_sections.append(f"- 🔥 高优先级未解决工单：**{high_priority}** 条")
        report_sections.append("")
    else:
        report_sections.append("✅ 所有工单均已解决，无待处理事项！\n")
    
    # 2. 总体概况
    report_sections.append("## 📊 二、总体概况\n")
    report_sections.append(f"| 指标 | 数值 |")
    report_sections.append(f"|------|------|")
    report_sections.append(f"| 工单总数 | {total} |")
    report_sections.append(f"| 已解决 | {resolved} |")
    report_sections.append(f"| 未解决 | {unresolved} |")
    report_sections.append(f"| 解决率 | {resolution_rate}% |")
    report_sections.append(f"| 平均满意度 | {avg_satisfaction} / 5.0 |")
    report_sections.append(f"| 低满意度工单(≤2分) | {low_satisfaction_count} 条 ({round(low_satisfaction_count/total*100,1)}%) |")
    report_sections.append("")
    
    # 3. 字段校验结果
    report_sections.append("## ✅ 三、数据质量校验\n")
    report_sections.append(validation_result)
    report_sections.append("")

    # ===== 3.5 动态字段分析（标准字段健康度 + 新增字段说明，无论是否有新字段都输出） =====
    report_sections.append("## 🧩 四、动态字段分析\n")
    if not new_fields_analysis:
        report_sections.append("> ⚠️ 动态字段分析模块未运行，未检测字段扩展情况。\n")
    else:
        nf = new_fields_analysis
        standard_fields = nf.get("standard_fields", [])
        standard_count = nf.get("standard_fields_count", len(standard_fields))
        total_tickets_nf = nf.get("total_tickets", 0)
        new_count = nf.get("new_fields_count", 0)

        # ---- 4.1 总结性说明 ----
        if new_count == 0:
            report_sections.append(
                f"> ✅ **本次上传工单字段与标准字段（task5_ticket_fields.md）完全一致，无新增字段。**\n"
                f"> 共检测 {total_tickets_nf} 条工单 × {standard_count} 个标准字段，覆盖率与非空率详见下表。\n"
            )
        else:
            report_sections.append(
                f"> ⚠️ **检测到 {new_count} 个标准字段之外的新增字段**，已由 FieldAgent 自动识别并给出说明：\n"
            )
            report_sections.append(f"- 标准字段（task5_ticket_fields.md，共 {standard_count} 个）：" + "、".join(standard_fields) + "\n")
            report_sections.append(f"- 新增字段列表：" + "、".join(nf.get("new_field_names", [])) + "\n")
        report_sections.append("")

        # ---- 4.2 标准字段健康度体检表（无论有无新字段都输出） ----
        standard_health = nf.get("standard_health") or []
        if standard_health:
            report_sections.append("### 4.1 标准字段健康度体检\n")
            report_sections.append("| 字段名 | 声明类型 | 覆盖率 | 非空率 | 实际类型 | 类型符合 |")
            report_sections.append("|--------|----------|--------|--------|----------|----------|")
            for h in standard_health:
                cov = f"{h.get('coverage_rate', 0)}%"
                nn = f"{h.get('non_null_rate', 0)}%"
                actual = "/".join(h.get("actual_types", [])) or "-"
                match = "✅" if h.get("type_match") else "❌"
                report_sections.append(
                    f"| {h.get('field_name','')} | {h.get('declared_type','')} | "
                    f"{cov} | {nn} | {actual} | {match} |"
                )
            report_sections.append("")
            # 统计不符合的字段，给出提示
            mismatch = [h["field_name"] for h in standard_health if not h.get("type_match")]
            low_coverage = [h["field_name"] for h in standard_health if h.get("coverage_rate", 0) < 100]
            if mismatch:
                report_sections.append(
                    f"- ⚠️ 类型不符合字段：{', '.join(mismatch)}（建议核对 task5_ticket_fields.md 声明类型）\n"
                )
            if low_coverage:
                report_sections.append(
                    f"- ⚠️ 覆盖率未达 100% 的字段：{', '.join(low_coverage)}（部分工单缺失这些字段）\n"
                )
            if not mismatch and not low_coverage:
                report_sections.append(
                    "- ✅ 所有标准字段覆盖率 100% 且类型完全符合，数据质量优秀。\n"
                )
            report_sections.append("")

        # ---- 4.3 新增字段详解（仅当有新字段时输出） ----
        if new_count > 0:
            report_sections.append("### 4.2 新增字段详解\n")
            report_sections.append("| 字段名 | 推断类型 | 覆盖率 | 非空率 | 取值概览 | 关联提示 |")
            report_sections.append("|--------|----------|--------|--------|----------|----------|")
            for field_name, info in nf.get("fields", {}).items():
                coverage = f"{info.get('coverage_count', 0)}/{total_tickets_nf}"
                non_null_rate = f"{info.get('non_null_rate', 0)}%"
                overview = info.get("value_overview", "") or "-"
                linkage = "；".join(info.get("linkage_tips", [])) or "-"
                report_sections.append(
                    f"| {field_name} | {info.get('inferred_type', 'unknown')} | "
                    f"{coverage} | {non_null_rate} | {overview} | {linkage} |"
                )
            report_sections.append("")
            report_sections.append(
                "### 📌 新字段说明与建议\n"
                "- 以上字段未出现在标准字段文档（task5_ticket_fields.md）中，本次分析已纳入统计。\n"
                "- 若该字段为业务新增且长期有效，建议同步更新 task5_ticket_fields.md 以便后续版本规范校验。\n"
                "- 若为冗余或错误导入字段，建议在数据入库阶段予以清洗剔除。\n"
            )
            report_sections.append("")

    # 5. 分类统计分析（原第四节，因为插入了动态字段，序号+1）
    report_sections.append("## 📈 五、分类统计分析\n")
    
    # 插入可视化图表（如果已生成）
    if chart_filename:
        report_sections.append(f"![各分类工单数量与满意度分析]({chart_filename})")
        report_sections.append(f"*图：左轴为工单数量（绿色=已解决，红色=未解决），右轴为平均满意度（橙线）*\n")
    
    report_sections.append("| 分类 | 数量 | 占比 | 已解决 | 未解决 | 平均处理时长(h) | 平均满意度 | 满意度达标率 |")
    report_sections.append("|------|------|------|--------|--------|----------------|------------|-------------|")
    for stat in category_stats:
        pct = round(stat["count"] / total * 100, 1)
        report_sections.append(
            f"| {stat['category']} | {stat['count']} | {pct}% | "
            f"{stat['resolved_count']} | {stat['unresolved_count']} | "
            f"{stat['avg_resolution_time']} | {stat['avg_satisfaction']} | "
            f"{stat['satisfaction_rate']}% |"
        )
    report_sections.append("")

    # 5. 时序趋势分析
    if time_series_data:
        report_sections.append("## 📅 五、时序趋势分析\n")
        dates = time_series_data["dates"]
        report_sections.append(f"**数据时间跨度**：{dates[0]} 至 {dates[-1]}（共 {len(dates)} 天）\n")

        # 每日工单数量表
        report_sections.append("### 每日工单数量统计\n")
        report_sections.append("| 日期 | 工单总数 | 主要分类 |")
        report_sections.append("|------|----------|----------|")
        for d in dates:
            day_total = time_series_data["daily_total"].get(d, 0)
            day_cats = time_series_data["daily_category"].get(d, {})
            # 取当日数量最多的分类
            if day_cats:
                top_cat = max(day_cats, key=day_cats.get)
                cat_str = f"{top_cat}({day_cats[top_cat]})"
            else:
                cat_str = "-"
            report_sections.append(f"| {d[5:]} | {day_total} | {cat_str} |")
        report_sections.append("")

        # 上升分类分析
        report_sections.append("### 前后半段对比：明显上升的问题分类\n")
        first_half_str = f"{time_series_data['first_half_dates'][0][5:]}~{time_series_data['first_half_dates'][-1][5:]}"
        second_half_str = f"{time_series_data['second_half_dates'][0][5:]}~{time_series_data['second_half_dates'][-1][5:]}"
        report_sections.append(f"> 对比前半段（{first_half_str}）与后半段（{second_half_str}）\n")

        rising = time_series_data["rising_categories"]
        if rising:
            report_sections.append("| 分类 | 前半段 | 后半段 | 增量 | 增长率 |")
            report_sections.append("|------|--------|--------|------|--------|")
            for c in rising:
                pct_str = f"+{c['change_pct']}%" if c["change_pct"] != float('inf') else "新增"
                report_sections.append(f"| {c['category']} | {c['first_half_count']} | {c['second_half_count']} | +{c['change']} | {pct_str} |")
            report_sections.append("")
            # 上升分类说明
            top_rising = rising[0]
            report_sections.append(f"⚠️ **{top_rising['category']}** 类问题上升最明显："
                                   f"前半段 {top_rising['first_half_count']} 条 → 后半段 {top_rising['second_half_count']} 条"
                                   f"（增加 {top_rising['change']} 条）。建议排查该类问题的根因。\n")
        else:
            report_sections.append("无明显上升的分类。\n")

        # 时序趋势图
        if time_series_chart:
            report_sections.append(f"![每日工单数量时序趋势]({time_series_chart})")
            report_sections.append("*图：每日工单数量时序趋势（按分类堆叠，红色虚线为前后半段分界）*\n")

    # 6. 反复出现问题分析
    if recurring_data:
        report_sections.append("## 🔁 六、反复出现问题分析\n")
        report_sections.append("> 由于数据中无客户ID字段，采用文本相似度分析和关键词模式聚类两种策略识别反复出现的问题\n")

        # 6.1 文本相似度分析
        report_sections.append("### 6.1 高相似度工单对（可能为重复提交）\n")
        similar_pairs = recurring_data["similar_pairs"]
        if similar_pairs:
            report_sections.append(f"共发现 **{len(similar_pairs)}** 对相似度较高的工单（阈值 0.45）：\n")
            report_sections.append("| 工单A | 工单B | 相似度 | 描述A | 描述B |")
            report_sections.append("|-------|-------|--------|-------|-------|")
            for p in similar_pairs[:10]:  # 最多展示10对
                desc_a = p["desc_a"][:25] + ("..." if len(p["desc_a"]) > 25 else "")
                desc_b = p["desc_b"][:25] + ("..." if len(p["desc_b"]) > 25 else "")
                report_sections.append(f"| {p['ticket_a']} | {p['ticket_b']} | {p['similarity']} | {desc_a} | {desc_b} |")
            if len(similar_pairs) > 10:
                report_sections.append(f"\n*（仅展示前 10 对，共 {len(similar_pairs)} 对）*")
            report_sections.append("")
        else:
            report_sections.append("未发现高相似度的工单对。\n")

        # 6.2 关键词模式聚类
        report_sections.append("### 6.2 反复出现的问题主题\n")
        pattern_groups = recurring_data["pattern_groups"]
        if pattern_groups:
            for pg in pattern_groups:
                ticket_ids = ", ".join(t["ticket_id"] for t in pg["tickets"])
                report_sections.append(f"**📌 {pg['pattern']}**（出现 {pg['count']} 次）")
                report_sections.append(f"- 涉及工单：{ticket_ids}")
                report_sections.append("")
        else:
            report_sections.append("未发现反复出现的问题主题。\n")

    # 7. 处理时效分布与 SLA 合规检测
    if resolution_data:
        report_sections.append("## ⏱️ 七、处理时效分布与 SLA 合规检测\n")

        report_sections.append("### 7.1 处理时长区间分布\n")
        report_sections.append("| 时长区间 | 工单数量 | 占比 |")
        report_sections.append("|----------|----------|------|")
        dist_total = sum(d["count"] for d in resolution_data["distribution"]) or 1
        for d in resolution_data["distribution"]:
            pct = round(d["count"] / dist_total * 100, 1)
            report_sections.append(f"| {d['label']} | {d['count']} | {pct}% |")
        report_sections.append("")

        sla = resolution_data["sla_hours"]
        report_sections.append(f"**SLA 标准**：高优先级 ≤ {sla['高']}h | 中优先级 ≤ {sla['中']}h | 低优先级 ≤ {sla['低']}h\n")

        violations = resolution_data["sla_violations"]
        if violations:
            report_sections.append(f"### 7.2 SLA 违规工单（共 {len(violations)} 条）\n")
            report_sections.append("| 工单ID | 分类 | 优先级 | SLA标准 | 实际时长 | 超出 | 状态 |")
            report_sections.append("|--------|------|--------|---------|----------|------|------|")
            for v in violations:
                pct = round(v["overtime"] / v["sla_limit"] * 100)
                report_sections.append(f"| {v['ticket_id']} | {v['category']} | {v['priority']} | "
                                       f"{v['sla_limit']}h | {v['actual_time']}h | +{v['overtime']}h ({pct}%) | {v['status']} |")
            report_sections.append("")
        else:
            report_sections.append("✅ 所有工单均符合 SLA 标准！\n")

        pe = resolution_data["priority_effect"]
        if pe:
            report_sections.append("### 7.3 优先级执行效果验证\n")
            report_sections.append("| 优先级 | SLA标准 | 总数 | 已解决 | 未解决 | 平均处理时长 | 是否达标 |")
            report_sections.append("|--------|---------|------|--------|--------|-------------|----------|")
            for p in pe:
                pass_mark = "✅" if p["avg_resolution_time"] <= p["sla_limit"] else "❌"
                report_sections.append(f"| {p['priority']} | {p['sla_limit']}h | {p['total']} | {p['resolved']} | "
                                       f"{p['unresolved']} | {p['avg_resolution_time']}h | {pass_mark} |")
            report_sections.append("")

        if heatmap_chart:
            report_sections.append(f"![优先级×处理时长交叉热力图]({heatmap_chart})")
            report_sections.append("*图：不同优先级工单在各时长区间的分布密度，红色越深表示工单越密集*\n")

        if resolution_chart:
            report_sections.append(f"![处理时效分布图]({resolution_chart})")
            report_sections.append("*上：处理时长区间分布直方图；下：各分类处理时长箱线图*\n")

    # 8. 异常检测汇总
    if anomalies_data:
        report_sections.append("## 🚨 八、异常检测汇总\n")
        anom = anomalies_data
        sev = anom["severity_counts"]
        report_sections.append(f"**检测到异常信号：共 {anom['total_count']} 条**"
                               f"（高危 {sev['high']} 条 / 中危 {sev['medium']} 条）\n")

        if anom["anomalies"]:
            current_type = ""
            for a in anom["anomalies"]:
                sev_icon = "🔴" if a["severity"] == "high" else "🟡"
                if a["type"] != current_type:
                    current_type = a["type"]
                    report_sections.append(f"### {sev_icon} {a['type']}异常\n")
                report_sections.append(f"- **{a['description']}**")
                report_sections.append(f"  - 判断依据：{a['evidence']}")
                report_sections.append(f"  - 建议：{a['suggestion']}")
                report_sections.append("")
        else:
            report_sections.append("✅ 未检测到异常信号，系统运行正常！\n")

    # 9. 分析维度说明
    report_sections.append("## 📐 九、分析维度说明\n")
    report_sections.append("本报告从以下多个维度对工单数据进行分析，各维度对管理决策的价值如下：\n")
    report_sections.append("| 维度 | 分析内容 | 决策价值 |")
    report_sections.append("|------|----------|----------|")
    report_sections.append("| **时间趋势** | 每日工单数量变化、前后半段对比 | 发现工单量激增的时间点，预判工作量 |")
    report_sections.append("| **类型分布** | 各分类工单占比、解决率、满意度 | 识别高风险问题领域，合理分配资源 |")
    report_sections.append("| **严重程度** | 优先级分布、SLA合规、处理超时 | 确保重要问题优先处理，监控服务质量 |")
    report_sections.append("| **时效分布** | 处理时长区间、箱线图统计 | 评估团队处理效率，识别效率瓶颈 |")
    report_sections.append("| **关联关系** | 相似工单、重复问题主题 | 发现系统性根因，减少重复工单 |")
    report_sections.append("| **异常信号** | 超时/满意度/趋势异常检测 | 主动发现潜在风险，防患于未然 |")
    report_sections.append("")

    # 10. 关键洞察
    report_sections.append("## 💡 十、关键洞察与建议\n")

    top_category = max(category_stats, key=lambda x: x["unresolved_count"]) if category_stats else None
    worst_satisfaction = min(category_stats, key=lambda x: x["avg_satisfaction"]) if category_stats else None

    insights = []
    if sorted_unresolved:
        insights.append(f"1. **待处理工单紧急**：当前有 {len(sorted_unresolved)} 条未解决工单，"
                       f"其中 {critical_count} 条超过 72 小时未处理，建议优先跟进。")

    if top_category and top_category["unresolved_count"] > 0:
        insights.append(f"2. **{top_category['category']}** 类问题未解决工单最多"
                       f"（{top_category['unresolved_count']} 条），需加强该类问题的处理能力。")

    if worst_satisfaction:
        insights.append(f"3. **{worst_satisfaction['category']}** 类满意度最低"
                       f"（{worst_satisfaction['avg_satisfaction']}/5.0），建议重点优化服务流程。")

    if low_satisfaction_count > total * 0.25:
        insights.append(f"4. **整体满意度偏低**：有 {low_satisfaction_count} 条工单给出了 1-2 分评价"
                       f"（占比 {round(low_satisfaction_count/total*100,1)}%），客户体验亟需改善。")

    if time_series_data and time_series_data["rising_categories"]:
        top_rise = time_series_data["rising_categories"][0]
        insights.append(f"5. **趋势预警**：{top_rise['category']} 类问题在后半周期明显上升"
                       f"（增加 {top_rise['change']} 条），建议排查根因防止持续恶化。")

    if recurring_data:
        if recurring_data["similar_pairs"]:
            insights.append(f"6. **疑似重复提交**：发现 {len(recurring_data['similar_pairs'])} 对高相似度工单，"
                           f"可能存在客户重复提交，建议合并处理并主动联系客户。")
        top_pattern = recurring_data["pattern_groups"][0] if recurring_data["pattern_groups"] else None
        if top_pattern:
            insights.append(f"7. **高频问题主题**：「{top_pattern['pattern']}」被反复提及 {top_pattern['count']} 次，"
                           f"建议从系统层面根除此类问题。")

    if resolution_data and resolution_data["sla_violations"]:
        v = resolution_data["sla_violations"]
        insights.append(f"8. **SLA 合规风险**：共 {len(v)} 条工单超出 SLA 标准，"
                       f"其中最长超出 {v[0]['overtime']}h（工单 {v[0]['ticket_id']}），建议关注。")

    if anomalies_data and anomalies_data["anomalies"]:
        high_count = anomalies_data["severity_counts"]["high"]
        insights.append(f"9. **异常信号汇总**：检测到 {anomalies_data['total_count']} 条异常"
                       f"（高危 {high_count} 条），请参见第八节详细列表。")

    if insights:
        report_sections.extend(insights)
    else:
        report_sections.append("暂无明显风险点，系统运行良好。")

    report_sections.append("")

    # 统计最终章节数（以"## "开头的标题为一级章节）
    section_count = sum(1 for ln in report_sections if ln.lstrip().startswith("## "))
    return {
        "report": "\n".join(report_sections),
        "report_sections_count": section_count,
    }


# ---------- [角色 ⑭：SupervisorC] 报告链路检查点（最终审查） ----------
def supervisor_review_report(state: AgentState) -> AgentState:
    """
    [SupervisorC · 角色⑭] 最终报告审查
    在 ReportAgent 写完报告后执行，保证最终交付物的完整性：
      1) 检查最终报告非空，一级章节数合理（至少 8 节）
      2) 检查核心关键字段（未解决工单/分类统计/SLA/异常/动态字段）是否在报告中出现
      3) 检查图片文件是否存在于 report_dir 中（若提供）
      4) 汇总 supervisor_log 到报告末尾，方便最终读者追溯质量检查链路
    """
    from datetime import datetime
    report = state.get("report") or ""
    sections_count = state.get("report_sections_count") or 0
    warnings: list[str] = []
    issues: list[str] = []

    # 1) 报告非空 & 章节达标
    if len(report.strip()) < 1000:
        issues.append(f"报告字符数 {len(report)}，疑似内容过短")
    if sections_count < 8:
        warnings.append(f"一级章节数 {sections_count}（建议 ≥ 8），可能有章节缺失")

    # 2) 关键字段覆盖检查（核心章节标题出现率）
    required_keywords = [
        "未解决工单", "分类统计", "时序", "SLA", "异常", "动态字段", "关键洞察",
    ]
    missing_sections = [kw for kw in required_keywords if kw not in report]
    if missing_sections:
        warnings.append("报告中缺少以下关键字段/章节：" + "、".join(missing_sections))

    # 3) 图片文件存在性（若 report_dir 提供）
    report_dir = state.get("report_dir")
    if report_dir:
        expected = ["分类统计图.png", "时序趋势图.png", "处理时效分布图.png", "优先级时长热力图.png"]
        missing_charts = [f for f in expected if not os.path.isfile(os.path.join(report_dir, "charts", f))]
        if missing_charts:
            warnings.append(f"报告目录缺少图表文件：{', '.join(missing_charts)}")

    # 4) 汇总 supervisor_log 追加到报告末尾
    sup_log = list(state.get("supervisor_log") or [])
    sup_log_lines = []
    if sup_log:
        sup_log_lines.append("\n## 🧭 附录：多 Agent 质量审查日志\n")
        sup_log_lines.append(
            "下表汇总了 SupervisorA（数据阶段）、SupervisorB（分析阶段）、SupervisorC（报告阶段）的检查记录。\n"
        )
        sup_log_lines.append("| 检查点 | 时间 | 结论 | 警告 |")
        sup_log_lines.append("|--------|------|------|------|")
        for e in sup_log:
            ws = "；".join(e.get("warnings") or []) or "无"
            sup_log_lines.append(
                f"| {e.get('checkpoint','')} | {e.get('timestamp','')} | {e.get('conclusion','')} | {ws} |"
            )
        sup_log_lines.append("")

    # 本次 SupervisorC 的审查结果项写入日志
    this_entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "checkpoint": "SupervisorC (报告阶段)",
        "sections_count": sections_count,
        "report_chars": len(report),
        "warnings": warnings + (
            [f"严重问题：{i}" for i in issues] if issues else []
        ),
        "conclusion":
            "通过（已完成最终审查）" if not issues and not warnings
            else "通过（含改进建议）" if not issues
            else "未通过",
    }
    sup_log.append(this_entry)
    # 最终结论再追加一行到附录
    ws = "；".join(this_entry["warnings"]) or "无"
    sup_log_lines.append(
        f"| {this_entry['checkpoint']} | {this_entry['timestamp']} | {this_entry['conclusion']} | {ws} |"
    )
    sup_log_lines.append("")

    # 章节未达标的补充说明（也直接注入报告末尾，用户能一眼看到）
    appendix_patches = list(sup_log_lines)
    if warnings or issues:
        appendix_patches.append("### 📌 Supervisor 审查改进建议")
        appendix_patches.extend([f"- ⚠️ {w}" for w in warnings])
        appendix_patches.extend([f"- ❌ {i}" for i in issues])
        appendix_patches.append("")

    review_data = {
        "warnings": warnings,
        "issues": issues,
        "sections_count": sections_count,
        "pass": not issues,
    }
    return {
        "report": report + "\n".join(appendix_patches),
        "report_review": review_data,
        "supervisor_log": sup_log,
    }


# ============================================================
# 3. 构建 LangGraph（多 Agent 角色总编排）
# ============================================================

def build_graph():
    """
    构建 LangGraph 工作流图（共 14 个 Agent 角色）。

    执行顺序 / 链路分区：
      [START]
        → DataAgent(load_data)
        → QualityAgent(validate_fields)
        → FieldAgent(detect_and_analyze_new_fields)
        → [SupervisorA: 数据阶段总检]
        → CategoryAgent → TriageAgent → TrendAgent → PatternAgent → SlaAgent → AnomalyAgent
        → [SupervisorB: 分析阶段审查 + 缺项补齐]
        → VisualAgent(×4: 分类图/时序图/时效图/热力图)
        → ReportAgent(generate_report)
        → [SupervisorC: 最终报告审查 + 附录注入]
      [END]
    """
    # 创建状态图
    workflow = StateGraph(AgentState)

    # ---- 分区 1：数据准备链路 ----
    workflow.add_node("DataAgent", load_data)
    workflow.add_node("QualityAgent", validate_fields)
    workflow.add_node("FieldAgent", detect_and_analyze_new_fields)
    workflow.add_node("SupervisorA", supervisor_checkpoint_data)

    # ---- 分区 2：业务分析链路 ----
    workflow.add_node("CategoryAgent", analyze_categories)
    workflow.add_node("TriageAgent", sort_unresolved_tickets)
    workflow.add_node("TrendAgent", analyze_time_series)
    workflow.add_node("PatternAgent", analyze_recurring_issues)
    workflow.add_node("SlaAgent", analyze_resolution_time_distribution)
    workflow.add_node("AnomalyAgent", detect_anomalies)
    workflow.add_node("SupervisorB", supervisor_checkpoint_analysis)

    # ---- 分区 3：可视化链路 ----
    workflow.add_node("VisualChart1", generate_chart)
    workflow.add_node("VisualChart2", generate_time_series_chart)
    workflow.add_node("VisualChart3", generate_resolution_time_chart)
    workflow.add_node("VisualChart4", generate_heatmap)

    # ---- 分区 4：报告链路 ----
    workflow.add_node("ReportAgent", generate_report)
    workflow.add_node("SupervisorC", supervisor_review_report)

    # ===== 连接边：按编排顺序串联 =====
    # 数据准备链路
    workflow.add_edge(START, "DataAgent")
    workflow.add_edge("DataAgent", "QualityAgent")
    workflow.add_edge("QualityAgent", "FieldAgent")
    workflow.add_edge("FieldAgent", "SupervisorA")
    # 业务分析链路
    workflow.add_edge("SupervisorA", "CategoryAgent")
    workflow.add_edge("CategoryAgent", "TriageAgent")
    workflow.add_edge("TriageAgent", "TrendAgent")
    workflow.add_edge("TrendAgent", "PatternAgent")
    workflow.add_edge("PatternAgent", "SlaAgent")
    workflow.add_edge("SlaAgent", "AnomalyAgent")
    workflow.add_edge("AnomalyAgent", "SupervisorB")
    # 可视化链路（依次出 4 张图）
    workflow.add_edge("SupervisorB", "VisualChart1")
    workflow.add_edge("VisualChart1", "VisualChart2")
    workflow.add_edge("VisualChart2", "VisualChart3")
    workflow.add_edge("VisualChart3", "VisualChart4")
    # 报告链路
    workflow.add_edge("VisualChart4", "ReportAgent")
    workflow.add_edge("ReportAgent", "SupervisorC")
    workflow.add_edge("SupervisorC", END)

    return workflow.compile()


def generate_pdf_report(html_content, output_path, **kwargs):
    """
    将分析报告转换为 PDF 文件

    使用 fpdf2（纯 Python）生成 PDF，支持中文显示
    从分析数据直接生成 PDF，无需 HTML 中间转换

    Args:
        html_content: HTML 报告字符串（兼容参数，实际使用 data 参数）
        output_path: PDF 输出路径
        **kwargs: 分析数据参数（tickets, category_stats, sorted_unresolved 等）
    Returns:
        bool: 是否成功生成
    """
    try:
        from fpdf import FPDF
        import os

        tickets = kwargs.get('tickets', [])
        category_stats = kwargs.get('category_stats', [])
        sorted_unresolved = kwargs.get('sorted_unresolved', [])
        time_series_data = kwargs.get('time_series_data')
        recurring_data = kwargs.get('recurring_data')
        resolution_data = kwargs.get('resolution_data')
        anomalies_data = kwargs.get('anomalies_data')
        chart_path = kwargs.get('chart_path')
        time_series_chart_path = kwargs.get('time_series_chart_path')
        resolution_chart_path = kwargs.get('resolution_chart_path')
        heatmap_chart_path = kwargs.get('heatmap_chart_path')

        pdf = FPDF()
        pdf.add_page()

        font_path = 'C:\\Windows\\Fonts\\simhei.ttf'
        if os.path.exists(font_path):
            pdf.add_font('SimHei', '', font_path)
            pdf.add_font('SimHei', 'B', font_path)
            font_name = 'SimHei'
        else:
            font_path = 'C:\\Windows\\Fonts\\msyh.ttc'
            if os.path.exists(font_path):
                pdf.add_font('MSYaHei', '', font_path)
                pdf.add_font('MSYaHei', 'B', font_path)
                font_name = 'MSYaHei'
            else:
                return False

        pdf.set_font(font_name, 'B', 22)
        pdf.cell(0, 20, text="工单数据分析报告", new_x="LMARGIN", new_y="NEXT", align='C')
        pdf.ln(10)

        total = len(tickets)
        resolved = sum(1 for t in tickets if t["is_resolved"])
        unresolved = total - resolved
        resolution_rate = round(resolved / total * 100, 1) if total > 0 else 0

        pdf.set_font(font_name, '', 12)
        pdf.cell(0, 8, text=f"工单总数: {total} | 已解决: {resolved} | 解决率: {resolution_rate}%",
                new_x="LMARGIN", new_y="NEXT", align='C')
        pdf.ln(15)

        pdf.set_font(font_name, 'B', 16)
        pdf.cell(0, 10, text="一、未解决工单汇总", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(5)

        if sorted_unresolved:
            pdf.set_font(font_name, 'B', 10)
            headers = ['序号', '工单ID', '分类', '优先级', '时长(h)', '满意度', '问题描述']
            widths = [15, 25, 25, 20, 20, 20, 65]

            for i, (header, width) in enumerate(zip(headers, widths)):
                pdf.cell(width, 10, text=header, border=1, align='C')
            pdf.ln()

            pdf.set_font(font_name, '', 9)
            for idx, t in enumerate(sorted_unresolved, 1):
                desc_short = t["description"][:30] + ("..." if len(t["description"]) > 30 else "")
                row_data = [str(idx), t['ticket_id'], t['category'], t['priority'],
                           str(t['resolution_time_hours']), f"{t['satisfaction']}/5", desc_short]
                for data, width in zip(row_data, widths):
                    pdf.cell(width, 8, text=data, border=1, align='C')
                pdf.ln()

            pdf.ln(5)
            critical_count = sum(1 for t in sorted_unresolved if t["resolution_time_hours"] >= 72)
            pdf.set_font(font_name, '', 10)
            pdf.cell(0, 8, text=f"紧急程度: 超72小时未处理工单: {critical_count} 条 | 高优先级未解决: {sum(1 for t in sorted_unresolved if t['priority']=='高')} 条",
                    new_x="LMARGIN", new_y="NEXT")

        pdf.add_page()
        pdf.set_font(font_name, 'B', 16)
        pdf.cell(0, 10, text="二、分类统计分析", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(5)

        if category_stats:
            pdf.set_font(font_name, 'B', 9)
            headers = ['分类', '数量', '占比', '已解决', '未解决', '平均时长', '满意度', '达标率']
            widths = [28, 18, 18, 18, 18, 25, 20, 20]

            for header, width in zip(headers, widths):
                pdf.cell(width, 10, text=header, border=1, align='C')
            pdf.ln()

            pdf.set_font(font_name, '', 8)
            for stat in category_stats:
                pct = round(stat["count"] / total * 100, 1)
                row_data = [stat['category'], str(stat['count']), f"{pct}%",
                           str(stat['resolved_count']), str(stat['unresolved_count']),
                           f"{stat['avg_resolution_time']}h", str(stat['avg_satisfaction']),
                           f"{stat['satisfaction_rate']}%"]
                for data, width in zip(row_data, widths):
                    pdf.cell(width, 8, text=data, border=1, align='C')
                pdf.ln()

        if chart_path and os.path.exists(chart_path):
            pdf.ln(5)
            pdf.set_font(font_name, '', 9)
            pdf.cell(0, 5, text="各分类工单数量与满意度分析", new_x="LMARGIN", new_y="NEXT", align='C')
            pdf.image(chart_path, x=15, w=180)

        if time_series_data:
            pdf.add_page()
            pdf.set_font(font_name, 'B', 16)
            pdf.cell(0, 10, text="三、时序趋势分析", new_x="LMARGIN", new_y="NEXT")
            pdf.ln(5)

            ts_dates = time_series_data.get("dates", [])
            if ts_dates:
                pdf.set_font(font_name, '', 10)
                pdf.cell(0, 8, text=f"数据时间跨度: {ts_dates[0]} 至 {ts_dates[-1]} (共 {len(ts_dates)} 天)",
                        new_x="LMARGIN", new_y="NEXT")
                pdf.ln(3)

                pdf.set_font(font_name, 'B', 9)
                headers = ['日期', '工单总数', '主要分类']
                widths = [40, 30, 50]
                for header, width in zip(headers, widths):
                    pdf.cell(width, 10, text=header, border=1, align='C')
                pdf.ln()

                pdf.set_font(font_name, '', 9)
                for d in ts_dates:
                    day_total = time_series_data["daily_total"].get(d, 0)
                    day_cats = time_series_data["daily_category"].get(d, {})
                    if day_cats:
                        top_cat = max(day_cats, key=day_cats.get)
                        cat_str = f"{top_cat}({day_cats[top_cat]})"
                    else:
                        cat_str = "-"
                    pdf.cell(widths[0], 8, text=d[5:], border=1, align='C')
                    pdf.cell(widths[1], 8, text=str(day_total), border=1, align='C')
                    pdf.cell(widths[2], 8, text=cat_str, border=1, align='C')
                    pdf.ln()

                rising = time_series_data.get("rising_categories", [])
                if rising:
                    pdf.ln(5)
                    pdf.set_font(font_name, 'B', 10)
                    pdf.cell(0, 8, text="前后半段对比: 明显上升的问题分类", new_x="LMARGIN", new_y="NEXT")
                    pdf.ln(3)

                    pdf.set_font(font_name, 'B', 9)
                    headers = ['分类', '前半段', '后半段', '增量', '增长率']
                    widths = [35, 25, 25, 25, 30]
                    for header, width in zip(headers, widths):
                        pdf.cell(width, 10, text=header, border=1, align='C')
                    pdf.ln()

                    pdf.set_font(font_name, '', 9)
                    for c in rising:
                        pct_str = f"+{c['change_pct']}%" if c.get("change_pct") != float('inf') else "新增"
                        pdf.cell(widths[0], 8, text=c['category'], border=1, align='C')
                        pdf.cell(widths[1], 8, text=str(c['first_half_count']), border=1, align='C')
                        pdf.cell(widths[2], 8, text=str(c['second_half_count']), border=1, align='C')
                        pdf.cell(widths[3], 8, text=f"+{c['change']}", border=1, align='C')
                        pdf.cell(widths[4], 8, text=pct_str, border=1, align='C')
                        pdf.ln()

            if time_series_chart_path and os.path.exists(time_series_chart_path):
                pdf.ln(5)
                pdf.set_font(font_name, '', 9)
                pdf.cell(0, 5, text="每日工单数量时序趋势", new_x="LMARGIN", new_y="NEXT", align='C')
                pdf.image(time_series_chart_path, x=15, w=180)

        if resolution_data:
            pdf.add_page()
            pdf.set_font(font_name, 'B', 16)
            pdf.cell(0, 10, text="四、处理时效分布与 SLA 合规检测", new_x="LMARGIN", new_y="NEXT")
            pdf.ln(5)

            time_dist = resolution_data.get("distribution", [])
            if time_dist:
                pdf.set_font(font_name, 'B', 10)
                pdf.cell(0, 8, text="处理时长区间分布", new_x="LMARGIN", new_y="NEXT")
                pdf.ln(3)

                pdf.set_font(font_name, 'B', 9)
                headers = ['时长区间', '工单数量', '占比']
                widths = [50, 30, 30]
                for header, width in zip(headers, widths):
                    pdf.cell(width, 10, text=header, border=1, align='C')
                pdf.ln()

                pdf.set_font(font_name, '', 9)
                total_resolved = sum(1 for t in tickets if t["is_resolved"])
                for item in time_dist:
                    interval = item["label"]
                    count = item["count"]
                    pct = round(count / total_resolved * 100, 1) if total_resolved > 0 else 0
                    pdf.cell(widths[0], 8, text=interval, border=1, align='C')
                    pdf.cell(widths[1], 8, text=str(count), border=1, align='C')
                    pdf.cell(widths[2], 8, text=f"{pct}%", border=1, align='C')
                    pdf.ln()

            pdf.ln(5)
            pdf.set_font(font_name, '', 9)
            pdf.cell(0, 8, text="SLA 标准: 高优先级 <= 24h | 中优先级 <= 48h | 低优先级 <= 72h",
                    new_x="LMARGIN", new_y="NEXT")
            pdf.ln(3)

            sla_violations = resolution_data.get("sla_violations", [])
            if sla_violations:
                pdf.set_font(font_name, 'B', 10)
                pdf.cell(0, 8, text=f"SLA 违规工单 (共 {len(sla_violations)} 条)", new_x="LMARGIN", new_y="NEXT")
                pdf.ln(3)

                pdf.set_font(font_name, 'B', 8)
                headers = ['工单ID', '分类', '优先级', 'SLA', '实际时长', '超出']
                widths = [25, 28, 22, 18, 25, 35]
                for header, width in zip(headers, widths):
                    pdf.cell(width, 10, text=header, border=1, align='C')
                pdf.ln()

                pdf.set_font(font_name, '', 8)
                for v in sla_violations[:20]:
                    pdf.cell(widths[0], 7, text=v['ticket_id'], border=1, align='C')
                    pdf.cell(widths[1], 7, text=v['category'], border=1, align='C')
                    pdf.cell(widths[2], 7, text=v['priority'], border=1, align='C')
                    pdf.cell(widths[3], 7, text=f"{v['sla_limit']}h", border=1, align='C')
                    pdf.cell(widths[4], 7, text=f"{v['actual_time']}h", border=1, align='C')
                    pdf.cell(widths[5], 7, text=f"+{v['overtime']}h", border=1, align='C')
                    pdf.ln()

            if resolution_chart_path and os.path.exists(resolution_chart_path):
                pdf.ln(5)
                pdf.set_font(font_name, '', 9)
                pdf.cell(0, 5, text="处理时效分布图", new_x="LMARGIN", new_y="NEXT", align='C')
                pdf.image(resolution_chart_path, x=15, w=180)

            if heatmap_chart_path and os.path.exists(heatmap_chart_path):
                pdf.ln(5)
                pdf.set_font(font_name, '', 9)
                pdf.cell(0, 5, text="优先级x处理时长交叉热力图", new_x="LMARGIN", new_y="NEXT", align='C')
                pdf.image(heatmap_chart_path, x=15, w=180)

        if anomalies_data and anomalies_data.get("anomalies"):
            pdf.add_page()
            pdf.set_font(font_name, 'B', 16)
            pdf.cell(0, 10, text="五、异常检测汇总", new_x="LMARGIN", new_y="NEXT")
            pdf.ln(5)

            total_count = anomalies_data.get("total_count", 0)
            severity = anomalies_data.get("severity_counts", {})
            high_count = severity.get("high", 0)
            medium_count = severity.get("medium", 0)

            pdf.set_font(font_name, '', 10)
            pdf.cell(0, 8, text=f"检测到异常信号: 共 {total_count} 条 (高危 {high_count} 条 / 中危 {medium_count} 条)",
                    new_x="LMARGIN", new_y="NEXT")
            pdf.ln(5)

            anomalies = anomalies_data.get("anomalies", [])
            if anomalies:
                current_type = None
                for a in anomalies:
                    if a["type"] != current_type:
                        current_type = a["type"]
                        pdf.set_font(font_name, 'B', 11)
                        severity_icon = "●" if a.get("severity") == "high" else "○"
                        pdf.cell(0, 8, text=f"{severity_icon} {current_type}", new_x="LMARGIN", new_y="NEXT")
                        pdf.ln(2)

                    pdf.set_font(font_name, '', 9)
                    pdf.multi_cell(0, 6, text=f"- {a['description']}")
                    pdf.ln(1)
                    pdf.set_font(font_name, '', 9)
                    pdf.set_text_color(100, 100, 100)
                    evidence = a.get('evidence', 'N/A')
                    pdf.multi_cell(0, 6, text=evidence)
                    pdf.ln(1)
                    pdf.set_text_color(0, 0, 0)
                    pdf.set_font(font_name, '', 9)
                    pdf.set_text_color(100, 100, 100)
                    suggestion = a.get('suggestion', 'N/A')
                    pdf.multi_cell(0, 6, text=suggestion)
                    pdf.ln(1)
                    pdf.set_text_color(0, 0, 0)
                    pdf.ln(3)

        pdf.add_page()
        pdf.set_font(font_name, 'B', 16)
        pdf.cell(0, 10, text="六、关键洞察与建议", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(5)

        insights = []
        if sorted_unresolved:
            critical_count = sum(1 for t in sorted_unresolved if t["resolution_time_hours"] >= 72)
            insights.append(f"1. 待处理工单紧急: 当前有 {len(sorted_unresolved)} 条未解决工单，其中 {critical_count} 条超过 72 小时未处理，建议优先跟进。")

        if category_stats:
            top_category = max(category_stats, key=lambda x: x["unresolved_count"])
            if top_category["unresolved_count"] > 0:
                insights.append(f"2. {top_category['category']} 类问题未解决工单最多({top_category['unresolved_count']} 条)，需加强该类问题的处理能力。")

            worst_satisfaction = min(category_stats, key=lambda x: x["avg_satisfaction"])
            insights.append(f"3. {worst_satisfaction['category']} 类满意度最低({worst_satisfaction['avg_satisfaction']}/5.0)，建议重点优化服务流程。")

        low_satisfaction_count = sum(1 for t in tickets if t["satisfaction"] <= 2)
        if low_satisfaction_count > total * 0.25:
            insights.append(f"4. 整体满意度偏低: 有 {low_satisfaction_count} 条工单给出了 1-2 分评价(占比 {round(low_satisfaction_count/total*100,1)}%)，客户体验亟需改善。")

        if time_series_data and time_series_data.get("rising_categories"):
            top_rise = time_series_data["rising_categories"][0]
            insights.append(f"5. 趋势预警: {top_rise['category']} 类问题在后半周期明显上升(增加 {top_rise['change']} 条)，建议排查根因防止持续恶化。")

        if recurring_data and recurring_data.get("similar_pairs"):
            insights.append(f"6. 疑似重复提交: 发现 {len(recurring_data['similar_pairs'])} 对高相似度工单，可能存在客户重复提交，建议合并处理并主动联系客户。")

        if recurring_data and recurring_data.get("pattern_groups"):
            top_pattern = recurring_data["pattern_groups"][0]
            insights.append(f"7. 高频问题主题: {top_pattern['pattern']}被反复提及 {top_pattern['count']} 次，建议从系统层面根除此类问题。")

        if resolution_data and resolution_data.get("sla_violations"):
            insights.append(f"8. SLA 合规风险: 共 {len(resolution_data['sla_violations'])} 条工单超出 SLA 标准，建议关注。")

        if anomalies_data and anomalies_data.get("anomalies"):
            high_anomly_count = anomalies_data["severity_counts"]["high"]
            insights.append(f"9. 异常信号汇总: 检测到 {anomalies_data['total_count']} 条异常(高危 {high_anomly_count} 条)，请参见异常检测章节。")

        pdf.set_font(font_name, '', 10)
        for insight in insights:
            pdf.multi_cell(0, 7, text=insight)
            pdf.ln(1)
            pdf.set_font(font_name, '', 10)
            pdf.ln(1)

        pdf.output(output_path)
        return True

    except ImportError:
        print("   ⚠️ 未安装 fpdf2 库，请运行: pip install fpdf2")
        return False
    except Exception as e:
        print(f"   ⚠️ PDF 生成出错: {e}")
        import traceback
        traceback.print_exc()
        return False


# ============================================================
# 4. 主函数
# ============================================================

def main():
    """
    主入口函数
    """
    print("=" * 60)
    print("📋 工单数据分析 Agent")
    print("=" * 60)
    print("\n正在初始化 LangGraph 工作流...")

    # 先创建本次输出目录（日期+顺序号），传入图中供各节点使用
    current_dir = os.path.dirname(os.path.abspath(__file__))
    from datetime import datetime
    date_str = datetime.now().strftime("%Y%m%d")
    report_base = os.path.join(current_dir, "report")
    os.makedirs(report_base, exist_ok=True)
    seq = 1
    while os.path.exists(os.path.join(report_base, f"{date_str}_{seq:02d}")):
        seq += 1
    report_dir = os.path.join(report_base, f"{date_str}_{seq:02d}")
    os.makedirs(report_dir, exist_ok=True)
    print(f"   ✅ 本次输出目录: {report_dir}")

    # 构建并运行图，将 report_dir 通过初始 state 传入
    app = build_graph()

    # 执行工作流
    print("执行数据分析流程...\n")
    result = app.invoke({"report_dir": report_dir})

    # 输出报告
    print(result["report"])

    # 将报告保存为文件
    report_path = os.path.join(report_dir, "工单分析报告.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(result["report"])

    # 输出可视化图表保存路径
    category_chart_path = None
    time_series_chart_path = None
    resolution_chart_path = None
    heatmap_chart_path = None
    if result.get("chart_filename"):
        category_chart_path = os.path.join(report_dir, result["chart_filename"])
        print(f"\n📊 分类统计图已保存至: {category_chart_path}")
    if result.get("time_series_chart"):
        time_series_chart_path = os.path.join(report_dir, result["time_series_chart"])
        print(f"📈 时序趋势图已保存至: {time_series_chart_path}")
    if result.get("resolution_chart"):
        resolution_chart_path = os.path.join(report_dir, result["resolution_chart"])
        print(f"⏱️ 处理时效分布图已保存至: {resolution_chart_path}")
    if result.get("heatmap_chart"):
        heatmap_chart_path = os.path.join(report_dir, result["heatmap_chart"])
        print(f"🔥 优先级×时长热力图已保存至: {heatmap_chart_path}")

    print(f"\n📄 分析报告已保存至: {report_path}")
    print("=" * 60)

    # 保存 HTML 报告
    html_report_path = os.path.join(report_dir, "工单分析报告.html")
    html_report = (
        "<html><head><meta charset='utf-8'></head><body>"
        "<pre style='font-family:Helvetica,Arial,sans-serif;font-size:11px;white-space:pre-wrap;'>"
        + result["report"]
        + "</pre></body></html>"
    )
    with open(html_report_path, "w", encoding="utf-8") as f:
        f.write(html_report)

    print("\n💡 提示：Markdown 报告已保存，HTML 报告已生成。")
    print(f"📌 Markdown 文件: {report_path}")
    print(f"📌 HTML 文件: {html_report_path}")
    print("\n✅ 所有报告生成完毕！")


if __name__ == "__main__":
    main()
