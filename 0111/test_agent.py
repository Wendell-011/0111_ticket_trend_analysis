"""
工单分析脚本 - 分析 task5_tickets.json 并生成报告
独立运行，无需 LangGraph 依赖
"""
import os
import sys
import json
import re
import base64

# 导入 matplotlib 用于生成可视化图表
import matplotlib
matplotlib.use("Agg")  # 使用非交互式后端，适合脚本运行
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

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
    # 获取系统已安装字体名称集合
    available_fonts = {f.name for f in fm.fontManager.ttflist}
    
    # 按优先级查找第一个可用的中文字体
    chosen = None
    for font_name in _CN_FONT_CANDIDATES:
        if font_name in available_fonts:
            chosen = font_name
            break
    
    # 应用字体配置
    if chosen:
        plt.rcParams["font.sans-serif"] = [chosen]
        plt.rcParams["axes.unicode_minus"] = False  # 正常显示负号
        return chosen
    return None

# 模块加载时即配置中文字体
_SETUP_FONT = _setup_cn_font()



# ============================================================
# 数据加载
# ============================================================

def load_tickets():
    """加载工单数据"""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(current_dir, "data", "task5_tickets.json"), "r", encoding="utf-8") as f:
        tickets = json.load(f)
    return tickets


def load_field_definitions():
    """加载字段定义"""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(current_dir, "data", "task5_ticket_fields.md"), "r", encoding="utf-8") as f:
        md_content = f.read()
    
    # 解析 Markdown 表格
    fields = {}
    pattern = r"\|\s*`(\w+)`\s*\|\s*(\w+)\s*\|\s*(.*?)\s*\|"
    matches = re.findall(pattern, md_content)
    
    for field_name, field_type, description in matches:
        fields[field_name] = {
            "name": field_name,
            "type": field_type,
            "description": description.strip()
        }
    
    return fields


# ============================================================
# 字段校验
# ============================================================

def check_type(value, expected_type):
    """检查值的类型"""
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


def validate_fields(tickets, fields_def):
    """校验工单数据完整性和类型"""
    missing = []
    invalid = []
    
    for idx, ticket in enumerate(tickets):
        for field_name in fields_def.keys():
            if field_name not in ticket:
                missing.append(f"工单 {idx}({ticket.get('ticket_id', '?')}) 缺少字段: {field_name}")
        
        for field_name, field_info in fields_def.items():
            if field_name in ticket:
                value = ticket[field_name]
                expected_type = field_info["type"]
                if not check_type(value, expected_type):
                    invalid.append(
                        f"工单 {ticket.get('ticket_id', '?')} 字段 {field_name} "
                        f"类型错误: 期望 {expected_type}, 实际 {type(value).__name__}"
                    )
    
    result = []
    if not missing and not invalid:
        result.append("✅ 字段校验通过：所有工单数据完整且类型正确")
    else:
        if missing:
            result.append(f"⚠️  发现 {len(missing)} 个缺失字段问题:")
            result.extend([f"   - {m}" for m in missing[:10]])
        if invalid:
            result.append(f"⚠️  发现 {len(invalid)} 个类型错误:")
            result.extend([f"   - {m}" for m in invalid[:10]])
    
    return "\n".join(result)


# ============================================================
# 分类统计
# ============================================================

def analyze_categories(tickets):
    """按分类统计工单指标"""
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
    
    result.sort(key=lambda x: x["count"], reverse=True)
    return result


# ============================================================
# 未解决工单排序
# ============================================================

def sort_unresolved_tickets(tickets):
    """
    筛选并排序未解决工单
    排序规则：
    1. 处理时长降序（等待越久越优先）
    2. 优先级降序（高 > 中 > 低）
    """
    unresolved = [t for t in tickets if not t["is_resolved"]]
    priority_weights = {"高": 3, "中": 2, "低": 1}
    
    sorted_tickets = sorted(
        unresolved,
        key=lambda t: (
            t["resolution_time_hours"],
            priority_weights.get(t["priority"], 0)
        ),
        reverse=True
    )
    
    return sorted_tickets


# ============================================================
# 时序分析
# ============================================================

def analyze_time_series(tickets):
    """
    时序分析：按日期统计工单趋势，识别明显上升的问题分类
    
    分析内容：
    1. 每日工单总数趋势
    2. 各分类每日工单数量变化
    3. 将时间跨度分为前半段和后半段，对比各分类的增长情况
    4. 识别 3-7 天内明显上升的问题分类
    """
    from collections import defaultdict
    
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
        return {"dates": [], "daily_total": {}, "daily_category": {}, "rising_categories": []}
    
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
    
    return {
        "dates": dates,
        "daily_total": dict(daily_total),
        "daily_category": {d: dict(daily_category[d]) for d in dates},
        "category_trend": category_trend,
        "rising_categories": rising_categories,
        "first_half_dates": first_half,
        "second_half_dates": second_half
    }


# ============================================================
# 反复出现问题分析
# ============================================================

def analyze_recurring_issues(tickets):
    """
    分析反复出现的问题
    
    由于数据中无客户ID字段，采用两种策略识别反复出现的问题：
    1. 文本相似度分析：使用 SequenceMatcher 计算描述间相似度，
       找出高度相似的工单对（可能来自同一客户重复提交）
    2. 关键词模式聚类：提取描述中的关键问题模式，
       识别同一类问题被多次提出的情况
    """
    from difflib import SequenceMatcher
    from collections import defaultdict
    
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
    
    return {
        "similar_pairs": similar_pairs,
        "pattern_groups": pattern_groups
    }


# ============================================================
# 处理时效分布分析 + SLA 合规检测
# ============================================================

def analyze_resolution_time_distribution(tickets):
    """
    分析工单处理时效的分布情况，检测 SLA 合规性
    
    分析内容：
    1. 处理时效直方图分布（按区间分桶）
    2. 各分类处理时长箱线图统计量（min/max/median/mean）
    3. SLA 合规检测：高优先级应在 24h 内处理，中优先级 48h，低优先级 72h
    4. 超时工单列表
    """
    # SLA 标准配置
    sla_hours = {"高": 24, "中": 48, "低": 72}
    
    # 收集所有已解决工单的处理时长
    resolved_times = [t["resolution_time_hours"] for t in tickets if t["is_resolved"]]
    unresolved_tickets = [t for t in tickets if not t["is_resolved"]]
    
    # 1. 时效分布（按区间分桶）
    bins = [(0, 6, "0-6h"), (6, 12, "6-12h"), (12, 24, "12-24h"),
            (24, 48, "24-48h"), (48, 72, "48-72h"), (72, float('inf'), ">72h")]
    distribution = []
    for low, high, label in bins:
        # 统计该区间的工单分类分布
        cat_counts = {}
        for t in tickets:
            if t["is_resolved"] and low <= t["resolution_time_hours"] < high:
                cat = t["category"]
                cat_counts[cat] = cat_counts.get(cat, 0) + 1
        count = sum(cat_counts.values())
        # 取出现次数最多的分类
        top_cat = ""
        if cat_counts:
            sorted_cats = sorted(cat_counts.items(), key=lambda x: x[1], reverse=True)
            top_cat = sorted_cats[0][0]
            top_count = sorted_cats[0][1]
            if top_count > 1:
                top_cat = f"{top_cat}({top_count})"
        distribution.append({"label": label, "count": count, "top_category": top_cat})
    
    # 2. 各分类处理时长统计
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
    
    # 3. SLA 合规检测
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
    
    # 按分类统计 SLA 违规
    violation_by_cat = {}
    for v in sla_violations:
        cat = v["category"]
        if cat not in violation_by_cat:
            violation_by_cat[cat] = {"count": 0, "total_overtime": 0}
        violation_by_cat[cat]["count"] += 1
        violation_by_cat[cat]["total_overtime"] += v["overtime"]
    
    # 4. 优先级执行效果验证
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
    
    # 按优先级排序
    priority_order = {"高": 0, "中": 1, "低": 2}
    priority_effect.sort(key=lambda x: priority_order.get(x["priority"], 3))
    
    return {
        "distribution": distribution,
        "category_time_stats": category_stats,
        "sla_hours": sla_hours,
        "sla_violations": sla_violations,
        "violation_by_category": violation_by_cat,
        "priority_effect": priority_effect
    }


# ============================================================
# 异常检测增强
# ============================================================

def detect_anomalies(tickets, category_stats, time_series_data, recurring_data):
    """
    综合异常检测：识别值得主管关注的异常信号，并提供判断依据
    
    检测类型：
    1. 处理超时异常：SLA 违规的工单
    2. 满意度异常：满意度显著低于平均水平的分类
    3. 优先级执行异常：高优先级工单处理时长未优于低优先级
    4. 趋势异常：突然上升的问题分类
    5. 重复问题异常：反复出现的高频问题主题
    
    Returns:
        dict: 包含各类异常列表和判断依据
    """
    anomalies = []
    
    total = len(tickets)
    avg_satisfaction = sum(t["satisfaction"] for t in tickets) / total if total > 0 else 0
    
    # 1. 处理超时异常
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
    
    # 2. 满意度异常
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
    
    # 3. 优先级执行异常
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
    
    # 4. 趋势异常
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
    
    # 5. 重复问题异常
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
    
    # 按严重程度排序
    severity_order = {"high": 0, "medium": 1, "low": 2}
    anomalies.sort(key=lambda x: severity_order.get(x["severity"], 3))
    
    # 按严重程度分组统计
    severity_counts = {"high": 0, "medium": 0, "low": 0}
    for a in anomalies:
        severity_counts[a["severity"]] = severity_counts.get(a["severity"], 0) + 1
    
    return {
        "anomalies": anomalies,
        "total_count": len(anomalies),
        "severity_counts": severity_counts,
        "anomaly_types": list(set(a["type"] for a in anomalies))
    }


# ============================================================
# 可视化图表生成
# ============================================================

def generate_category_chart(category_stats, output_path):
    """
    生成分类统计可视化图表
    采用双 Y 轴组合图：
    - 左 Y 轴：堆叠柱状图（已解决 + 未解决工单数量）
    - 右 Y 轴：折线图（平均满意度评分）
    
    Args:
        category_stats: 分类统计数据列表
        output_path: 图片输出路径
    
    Returns:
        图片文件名（用于在 Markdown 中引用）
    """
    # 提取数据
    categories = [s["category"] for s in category_stats]
    resolved_counts = [s["resolved_count"] for s in category_stats]
    unresolved_counts = [s["unresolved_count"] for s in category_stats]
    avg_satisfaction = [s["avg_satisfaction"] for s in category_stats]
    
    # 创建图表和主坐标轴
    fig, ax1 = plt.subplots(figsize=(10, 5.5))
    
    # 设置柱状图位置
    x = range(len(categories))
    bar_width = 0.55
    
    # 左 Y 轴：堆叠柱状图（已解决 + 未解决）
    bars_resolved = ax1.bar(
        x, resolved_counts, bar_width,
        label="已解决", color="#4CAF50", alpha=0.85
    )
    bars_unresolved = ax1.bar(
        x, unresolved_counts, bar_width,
        bottom=resolved_counts,
        label="未解决", color="#F44336", alpha=0.85
    )
    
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
    line = ax2.plot(
        x, avg_satisfaction,
        color="#FF9800", marker="o", markersize=8,
        linewidth=2.5, label="平均满意度"
    )
    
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
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    
    return os.path.basename(output_path)


def generate_time_series_chart(time_series_data, output_path):
    """
    生成时序趋势可视化图表
    展示各分类的每日工单数量变化趋势（堆叠面积图）
    
    Args:
        time_series_data: analyze_time_series 的返回结果
        output_path: 图片输出路径
    """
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
    
    # 高对比度配色方案（各颜色在色相环上均匀分布，区分度最大化）
    colors = ["#E74C3C", "#3498DB", "#F1C40F", "#9B59B6", "#E67E22", "#2ECC71", "#1ABC9C"]
    
    # 绘制堆叠面积图（添加边界线增强层次感）
    x = range(len(dates))
    bottom = [0] * len(dates)
    for i, cat in enumerate(all_cats):
        values = cat_data[cat]
        color = colors[i % len(colors)]
        ax.fill_between(x, bottom, [b + v for b, v in zip(bottom, values)],
                        alpha=0.85, label=cat, color=color,
                        edgecolor="white", linewidth=1.2)
        # 根据背景亮度选择文字颜色（亮色背景用深色字，反之亦然）
        r, g, b_val = int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)
        luminance = (0.299 * r + 0.587 * g + 0.114 * b_val) / 255
        text_color = "#333333" if luminance > 0.5 else "white"
        # 在面积上方标注每日数值（仅当值>0时）
        for j, v in enumerate(values):
            if v > 0:
                ax.text(j, bottom[j] + v / 2, str(v), ha="center", va="center",
                        fontsize=7, color=text_color, fontweight="bold")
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
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    
    return os.path.basename(output_path)


def generate_resolution_time_chart(resolution_data, output_path):
    """
    生成处理时效分布可视化图表
    包含两部分：上方为处理时长直方图，下方为各分类箱线图
    
    Args:
        resolution_data: analyze_resolution_time_distribution 的返回结果
        output_path: 图片输出路径
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), gridspec_kw={'height_ratios': [1, 1.5]})
    
    # 上方：处理时长分布直方图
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
    
    # 下方：各分类处理时长箱线图
    cat_stats = resolution_data["category_time_stats"]
    cat_names = [cs["category"] for cs in cat_stats]
    medians = [cs["median"] if cs["median"] != "-" else 0 for cs in cat_stats]
    means = [cs["mean"] if cs["mean"] != "-" else 0 for cs in cat_stats]
    mins = [cs["min"] if cs["min"] != "-" else 0 for cs in cat_stats]
    maxs = [cs["max"] if cs["max"] != "-" else 0 for cs in cat_stats]
    
    x = range(len(cat_names))
    box_colors = ["#3498DB", "#E74C3C", "#2ECC71", "#F39C12", "#9B59B6", "#1ABC9C"]
    for i in range(len(cat_names)):
        # 绘制箱线（min, 25%, median, 75%, max）
        bp_data = [mins[i], means[i], medians[i], means[i], maxs[i]]
        bp = ax2.boxplot([bp_data], positions=[i], widths=0.5, patch_artist=True,
                         boxprops=dict(facecolor=box_colors[i % len(box_colors)], alpha=0.7),
                         medianprops=dict(color="white", linewidth=2))
        # 标注数值
        ax2.text(i, maxs[i] + 1, f"max:{maxs[i]}h", ha="center", va="bottom", fontsize=7, color="#555")
        if mins[i] > 0:
            ax2.text(i, mins[i] - 1, f"min:{mins[i]}h", ha="center", va="top", fontsize=7, color="#555")
    
    # 标注 SLA 参考线
    for i, cs in enumerate(cat_stats):
        count = cs["count"] if cs["count"] > 0 else 1
        ax2.text(i, -3, f"n={count}", ha="center", va="top", fontsize=8, color="#666")
    
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(cat_names, fontsize=10)
    ax2.set_ylabel("处理时长 (小时)", fontsize=11)
    ax2.set_title("各分类处理时长箱线图", fontsize=13, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.3)
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return os.path.basename(output_path)


def generate_heatmap(tickets, output_path):
    """
    生成优先级×处理时长交叉热力图
    展示不同优先级工单在各时长区间的分布密度
    
    Args:
        tickets: 工单列表
        output_path: 图片输出路径
    """
    import numpy as np
    
    # 定义优先级和时长区间
    priorities = ["高", "中", "低"]
    time_bins = [(0, 6, "0-6h"), (6, 12, "6-12h"), (12, 24, "12-24h"),
                 (24, 48, "24-48h"), (48, 72, "48-72h"), (72, float('inf'), ">72h")]
    
    # 构建矩阵
    matrix = np.zeros((len(priorities), len(time_bins)))
    for t in tickets:
        p_idx = priorities.index(t["priority"]) if t["priority"] in priorities else -1
        if p_idx < 0:
            continue
        for b_idx, (low, high, _) in enumerate(time_bins):
            if low <= t["resolution_time_hours"] < high:
                matrix[p_idx][b_idx] += 1
                break
    
    # 创建热力图
    fig, ax = plt.subplots(figsize=(9, 4.5))
    im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto")
    
    # 标注单元格数值
    for i in range(len(priorities)):
        for j in range(len(time_bins)):
            val = int(matrix[i][j])
            if val > 0:
                text_color = "white" if val >= 3 else "#333"
                ax.text(j, i, str(val), ha="center", va="center", fontsize=11,
                        fontweight="bold", color=text_color)
    
    # 坐标轴设置
    ax.set_xticks(range(len(time_bins)))
    ax.set_xticklabels([b[2] for b in time_bins], fontsize=10)
    ax.set_yticks(range(len(priorities)))
    ax.set_yticklabels(priorities, fontsize=11, fontweight="bold")
    
    # 标注 SLA 分界线
    # 高优先级 24h → bin index 2
    # 中优先级 48h → bin index 4
    # 低优先级 72h → bin index 5
    sla_boundaries = [
        (2, 0, "高优先级SLA\n(24h)"),
        (4, 1, "中优先级SLA\n(48h)"),
        (5, 2, "低优先级SLA\n(72h)"),
    ]
    for bin_idx, row_idx, label in sla_boundaries:
        # 在 SLA 边界右侧画标记
        ax.annotate(label, xy=(bin_idx + 0.5, row_idx), fontsize=7,
                   color="#e74c3c", fontweight="bold", ha="left", va="center")
    
    plt.colorbar(im, ax=ax, label="工单数量")
    ax.set_xlabel("处理时长区间", fontsize=12)
    ax.set_ylabel("优先级", fontsize=12)
    ax.set_title("优先级 × 处理时长 交叉热力图", fontsize=14, fontweight="bold", pad=15)
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return os.path.basename(output_path)


# ============================================================
# 报告生成
# ============================================================

def generate_report(tickets, validation_result, category_stats, sorted_unresolved, chart_filename=None,
                    time_series_data=None, time_series_chart=None, recurring_data=None,
                    resolution_data=None, resolution_chart=None, heatmap_chart=None, anomalies_data=None):
    """生成 Markdown 分析报告
    
    Args:
        chart_filename: 分类统计可视化图片文件名（可选）
        time_series_data: 时序分析结果（可选）
        time_series_chart: 时序趋势图文件名（可选）
        recurring_data: 反复出现问题分析结果（可选）
        resolution_data: 处理时效分布分析结果（可选）
        resolution_chart: 处理时效分布图文件名（可选）
        heatmap_chart: 优先级×时长热力图文件名（可选）
        anomalies_data: 异常检测结果（可选）
    """
    total = len(tickets)
    resolved = sum(1 for t in tickets if t["is_resolved"])
    unresolved = total - resolved
    resolution_rate = round(resolved / total * 100, 1) if total > 0 else 0
    avg_satisfaction = round(sum(t["satisfaction"] for t in tickets) / total, 2)
    low_satisfaction_count = sum(1 for t in tickets if t["satisfaction"] <= 2)
    
    sections = []
    
    # 报告标题
    sections.append("# 工单数据分析报告\n")
    
    # 1. 未解决工单汇总（优先展示，置顶）
    sections.append("## ⚠️ 一、未解决工单汇总（优先级排序）\n")
    sections.append("> 以下工单按 **处理时长从长到短**、**优先级从高到低** 排序\n")
    
    if sorted_unresolved:
        sections.append(f"### 待处理工单列表（共 {len(sorted_unresolved)} 条）\n")
        sections.append("| 序号 | 工单ID | 分类 | 优先级 | 处理时长(h) | 满意度 | 问题描述 |")
        sections.append("|------|--------|------|--------|-------------|--------|----------|")
        for idx, t in enumerate(sorted_unresolved, 1):
            desc_short = t["description"][:40] + ("..." if len(t["description"]) > 40 else "")
            sections.append(
                f"| {idx} | {t['ticket_id']} | {t['category']} | "
                f"{t['priority']} | {t['resolution_time_hours']} | "
                f"{t['satisfaction']}/5 | {desc_short} |"
            )
        sections.append("")
        
        critical_count = sum(1 for t in sorted_unresolved if t["resolution_time_hours"] >= 72)
        high_priority = sum(1 for t in sorted_unresolved if t["priority"] == "高")
        sections.append("**紧急程度分析：**")
        sections.append(f"- 🚨 超 72 小时未处理工单：**{critical_count}** 条")
        sections.append(f"- 🔥 高优先级未解决工单：**{high_priority}** 条")
        sections.append("")
    else:
        sections.append("✅ 所有工单均已解决，无待处理事项！\n")
    
    # 2. 总体概况
    sections.append("## 📊 二、总体概况\n")
    sections.append("| 指标 | 数值 |")
    sections.append("|------|------|")
    sections.append(f"| 工单总数 | {total} |")
    sections.append(f"| 已解决 | {resolved} |")
    sections.append(f"| 未解决 | {unresolved} |")
    sections.append(f"| 解决率 | {resolution_rate}% |")
    sections.append(f"| 平均满意度 | {avg_satisfaction} / 5.0 |")
    sections.append(f"| 低满意度工单(≤2分) | {low_satisfaction_count} 条 ({round(low_satisfaction_count/total*100,1)}%) |")
    sections.append("")
    
    # 3. 数据质量校验
    sections.append("## ✅ 三、数据质量校验\n")
    sections.append(validation_result)
    sections.append("")
    
    # 4. 分类统计分析
    sections.append("## 📈 四、分类统计分析\n")
    
    # 插入可视化图表（如果已生成）
    if chart_filename:
        sections.append(f"![各分类工单数量与满意度分析]({chart_filename})")
        sections.append(f"*图：左轴为工单数量（绿色=已解决，红色=未解决），右轴为平均满意度（橙线）*\n")
    
    sections.append("| 分类 | 数量 | 占比 | 已解决 | 未解决 | 平均处理时长(h) | 平均满意度 | 满意度达标率 |")
    sections.append("|------|------|------|--------|--------|----------------|------------|-------------|")
    for stat in category_stats:
        pct = round(stat["count"] / total * 100, 1)
        sections.append(
            f"| {stat['category']} | {stat['count']} | {pct}% | "
            f"{stat['resolved_count']} | {stat['unresolved_count']} | "
            f"{stat['avg_resolution_time']} | {stat['avg_satisfaction']} | "
            f"{stat['satisfaction_rate']}% |"
        )
    sections.append("")
    
    # 5. 时序趋势分析
    if time_series_data:
        sections.append("## 📅 五、时序趋势分析\n")
        dates = time_series_data["dates"]
        sections.append(f"**数据时间跨度**：{dates[0]} 至 {dates[-1]}（共 {len(dates)} 天）\n")
        
        # 每日工单数量表
        sections.append("### 每日工单数量统计\n")
        sections.append("| 日期 | 工单总数 | 主要分类 |")
        sections.append("|------|----------|----------|")
        for d in dates:
            day_total = time_series_data["daily_total"].get(d, 0)
            day_cats = time_series_data["daily_category"].get(d, {})
            # 取当日数量最多的分类
            if day_cats:
                top_cat = max(day_cats, key=day_cats.get)
                cat_str = f"{top_cat}({day_cats[top_cat]})"
            else:
                cat_str = "-"
            sections.append(f"| {d[5:]} | {day_total} | {cat_str} |")
        sections.append("")
        
        # 上升分类分析
        sections.append("### 前后半段对比：明显上升的问题分类\n")
        first_half_str = f"{time_series_data['first_half_dates'][0][5:]}~{time_series_data['first_half_dates'][-1][5:]}"
        second_half_str = f"{time_series_data['second_half_dates'][0][5:]}~{time_series_data['second_half_dates'][-1][5:]}"
        sections.append(f"> 对比前半段（{first_half_str}）与后半段（{second_half_str}）\n")
        
        rising = time_series_data["rising_categories"]
        if rising:
            sections.append("| 分类 | 前半段 | 后半段 | 增量 | 增长率 |")
            sections.append("|------|--------|--------|------|--------|")
            for c in rising:
                pct_str = f"+{c['change_pct']}%" if c["change_pct"] != float('inf') else "新增"
                sections.append(f"| {c['category']} | {c['first_half_count']} | {c['second_half_count']} | +{c['change']} | {pct_str} |")
            sections.append("")
            # 上升分类说明
            top_rising = rising[0]
            sections.append(f"⚠️ **{top_rising['category']}** 类问题上升最明显："
                           f"前半段 {top_rising['first_half_count']} 条 → 后半段 {top_rising['second_half_count']} 条"
                           f"（增加 {top_rising['change']} 条）。建议排查该类问题的根因。\n")
        else:
            sections.append("无明显上升的分类。\n")
        
        # 时序趋势图
        if time_series_chart:
            sections.append(f"![每日工单数量时序趋势]({time_series_chart})")
            sections.append("*图：每日工单数量时序趋势（按分类堆叠，红色虚线为前后半段分界）*\n")
    
    # 6. 反复出现问题分析
    if recurring_data:
        sections.append("## 🔁 六、反复出现问题分析\n")
        sections.append("> 由于数据中无客户ID字段，采用文本相似度分析和关键词模式聚类两种策略识别反复出现的问题\n")
        
        # 6.1 文本相似度分析
        sections.append("### 6.1 高相似度工单对（可能为重复提交）\n")
        similar_pairs = recurring_data["similar_pairs"]
        if similar_pairs:
            sections.append(f"共发现 **{len(similar_pairs)}** 对相似度较高的工单（阈值 0.45）：\n")
            sections.append("| 工单A | 工单B | 相似度 | 描述A | 描述B |")
            sections.append("|-------|-------|--------|-------|-------|")
            for p in similar_pairs[:10]:  # 最多展示10对
                desc_a = p["desc_a"][:25] + ("..." if len(p["desc_a"]) > 25 else "")
                desc_b = p["desc_b"][:25] + ("..." if len(p["desc_b"]) > 25 else "")
                sections.append(f"| {p['ticket_a']} | {p['ticket_b']} | {p['similarity']} | {desc_a} | {desc_b} |")
            if len(similar_pairs) > 10:
                sections.append(f"\n*（仅展示前 10 对，共 {len(similar_pairs)} 对）*")
            sections.append("")
        else:
            sections.append("未发现高相似度的工单对。\n")
        
        # 6.2 关键词模式聚类
        sections.append("### 6.2 反复出现的问题主题\n")
        pattern_groups = recurring_data["pattern_groups"]
        if pattern_groups:
            # 取出现次数前3名（含并列）
            top_pats = pattern_groups[:3]
            if len(pattern_groups) > 3:
                threshold = pattern_groups[2]["count"]
                top_pats = [pg for pg in pattern_groups if pg["count"] >= threshold]
            sections.append(f"*仅展示出现次数最多的前 {len(top_pats)} 类（含并列）*\n")
            for pg in top_pats:
                ticket_ids = ", ".join(t["ticket_id"] for t in pg["tickets"])
                sections.append(f"**📌 {pg['pattern']}**（出现 {pg['count']} 次）")
                sections.append(f"- 涉及工单：{ticket_ids}")
                sections.append("")
        else:
            sections.append("未发现反复出现的问题主题。\n")
    
    # 7. 处理时效分布与 SLA 合规检测
    if resolution_data:
        sections.append("## ⏱️ 七、处理时效分布与 SLA 合规检测\n")
        
        # 7.1 时效分布
        sections.append("### 7.1 处理时长区间分布\n")
        sections.append("| 时长区间 | 工单数量 | 占比 | 主要分类 |")
        sections.append("|----------|----------|------|----------|")
        dist_total = sum(d["count"] for d in resolution_data["distribution"]) or 1
        for d in resolution_data["distribution"]:
            pct = round(d["count"] / dist_total * 100, 1)
            top_cat = d.get("top_category", "-") or "-"
            sections.append(f"| {d['label']} | {d['count']} | {pct}% | {top_cat} |")
        sections.append("")
        
        # 7.2 SLA 标准说明
        sla = resolution_data["sla_hours"]
        sections.append(f"**SLA 标准**：高优先级 ≤ {sla['高']}h | 中优先级 ≤ {sla['中']}h | 低优先级 ≤ {sla['低']}h\n")
        
        # 7.3 SLA 违规列表
        violations = resolution_data["sla_violations"]
        if violations:
            sections.append(f"### 7.2 SLA 违规工单（共 {len(violations)} 条）\n")
            sections.append("| 工单ID | 分类 | 优先级 | SLA标准 | 实际时长 | 超出 | 状态 |")
            sections.append("|--------|------|--------|---------|----------|------|------|")
            for v in violations:
                pct = round(v["overtime"] / v["sla_limit"] * 100)
                sections.append(f"| {v['ticket_id']} | {v['category']} | {v['priority']} | "
                               f"{v['sla_limit']}h | {v['actual_time']}h | +{v['overtime']}h ({pct}%) | {v['status']} |")
            sections.append("")
        else:
            sections.append("✅ 所有工单均符合 SLA 标准！\n")
        
        # 7.4 优先级执行效果
        pe = resolution_data["priority_effect"]
        if pe:
            sections.append("### 7.3 优先级执行效果验证\n")
            sections.append("| 优先级 | SLA标准 | 总数 | 已解决 | 未解决 | 平均处理时长 | 是否达标 |")
            sections.append("|--------|---------|------|--------|--------|-------------|----------|")
            for p in pe:
                pass_mark = "✅" if p["avg_resolution_time"] <= p["sla_limit"] else "❌"
                sections.append(f"| {p['priority']} | {p['sla_limit']}h | {p['total']} | {p['resolved']} | "
                               f"{p['unresolved']} | {p['avg_resolution_time']}h | {pass_mark} |")
            sections.append("")
        
        # 7.5 优先级×时长 热力图
        if heatmap_chart:
            sections.append(f"![优先级×处理时长交叉热力图]({heatmap_chart})")
            sections.append("*图：不同优先级工单在各时长区间的分布密度，红色越深表示工单越密集*\n")
        
        # 7.6 处理时效分布图
        if resolution_chart:
            sections.append(f"![处理时效分布图]({resolution_chart})")
            sections.append("*上：处理时长区间分布直方图；下：各分类处理时长箱线图*\n")
    
    # 8. 异常检测汇总
    if anomalies_data:
        sections.append("## 🚨 八、异常检测汇总\n")
        anom = anomalies_data
        sev = anom["severity_counts"]
        sections.append(f"**检测到异常信号：共 {anom['total_count']} 条**"
                       f"（高危 {sev['high']} 条 / 中危 {sev['medium']} 条）\n")
        
        if anom["anomalies"]:
            current_type = ""
            for a in anom["anomalies"]:
                sev_icon = "🔴" if a["severity"] == "high" else "🟡"
                if a["type"] != current_type:
                    current_type = a["type"]
                    sections.append(f"### {sev_icon} {a['type']}异常\n")
                sections.append(f"- **{a['description']}**")
                sections.append(f"  - 判断依据：{a['evidence']}")
                sections.append(f"  - 建议：{a['suggestion']}")
                sections.append("")
        else:
            sections.append("✅ 未检测到异常信号，系统运行正常！\n")
    
    # 9. 分析维度价值说明
    sections.append("## 📐 九、分析维度说明\n")
    sections.append("本报告从以下多个维度对工单数据进行分析，各维度对管理决策的价值如下：\n")
    sections.append("| 维度 | 分析内容 | 决策价值 |")
    sections.append("|------|----------|----------|")
    sections.append("| **时间趋势** | 每日工单数量变化、前后半段对比 | 发现工单量激增的时间点，预判工作量 |")
    sections.append("| **类型分布** | 各分类工单占比、解决率、满意度 | 识别高风险问题领域，合理分配资源 |")
    sections.append("| **严重程度** | 优先级分布、SLA合规、处理超时 | 确保重要问题优先处理，监控服务质量 |")
    sections.append("| **时效分布** | 处理时长区间、箱线图统计 | 评估团队处理效率，识别效率瓶颈 |")
    sections.append("| **关联关系** | 相似工单、重复问题主题 | 发现系统性根因，减少重复工单 |")
    sections.append("| **异常信号** | 超时/满意度/趋势异常检测 | 主动发现潜在风险，防患于未然 |")
    sections.append("")
    
    # 10. 关键洞察
    sections.append("## 💡 十、关键洞察与建议\n")
    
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
    
    # 新增洞察：SLA 合规
    if resolution_data and resolution_data["sla_violations"]:
        v = resolution_data["sla_violations"]
        insights.append(f"8. **SLA 合规风险**：共 {len(v)} 条工单超出 SLA 标准，"
                       f"其中最长超出 {v[0]['overtime']}h（工单 {v[0]['ticket_id']}），建议关注。")
    
    # 新增洞察：异常检测
    if anomalies_data and anomalies_data["anomalies"]:
        high_count = anomalies_data["severity_counts"]["high"]
        insights.append(f"9. **异常信号汇总**：检测到 {anomalies_data['total_count']} 条异常"
                       f"（高危 {high_count} 条），请参见第八节详细列表。")
    
    if insights:
        sections.extend(insights)
    else:
        sections.append("暂无明显风险点，系统运行良好。")
    
    sections.append("")
    return "\n".join(sections)


def generate_html_report(tickets, validation_result, category_stats, sorted_unresolved, chart_path=None,
                        time_series_data=None, time_series_chart_path=None, recurring_data=None,
                        resolution_data=None, resolution_chart_path=None, heatmap_chart_path=None,
                        anomalies_data=None):
    """
    生成自包含的 HTML 分析报告
    将可视化图片以 base64 编码嵌入 HTML，无需外部图片文件即可显示
    
    Args:
        chart_path: 分类统计图完整路径（可选）
        time_series_data: 时序分析结果（可选）
        time_series_chart_path: 时序趋势图完整路径（可选）
        recurring_data: 反复出现问题分析结果（可选）
    """
    total = len(tickets)
    resolved = sum(1 for t in tickets if t["is_resolved"])
    unresolved = total - resolved
    resolution_rate = round(resolved / total * 100, 1) if total > 0 else 0
    avg_satisfaction = round(sum(t["satisfaction"] for t in tickets) / total, 2)
    low_satisfaction_count = sum(1 for t in tickets if t["satisfaction"] <= 2)
    
    # 将图片转为 base64 编码字符串（用于嵌入 HTML）
    chart_img_tag = ""
    if chart_path and os.path.exists(chart_path):
        with open(chart_path, "rb") as img_file:
            img_base64 = base64.b64encode(img_file.read()).decode("utf-8")
        chart_img_tag = (
            f'<img src="data:image/png;base64,{img_base64}" '
            f'alt="各分类工单数量与满意度分析" style="max-width:100%;border:1px solid #e0e0e0;border-radius:8px;"/>'
            f'<p style="color:#888;font-size:13px;text-align:center;margin-top:4px;">'
            f'图：左轴为工单数量（绿色=已解决，红色=未解决），右轴为平均满意度（橙线）</p>'
        )
    
    # 构建未解决工单表格行
    critical_count = sum(1 for t in sorted_unresolved if t["resolution_time_hours"] >= 72) if sorted_unresolved else 0
    high_priority = sum(1 for t in sorted_unresolved if t["priority"] == "高") if sorted_unresolved else 0
    
    unresolved_rows = ""
    if sorted_unresolved:
        for idx, t in enumerate(sorted_unresolved, 1):
            desc_short = t["description"][:40] + ("..." if len(t["description"]) > 40 else "")
            # 根据优先级设置标签颜色
            priority_color = {"高": "#e74c3c", "中": "#f39c12", "低": "#27ae60"}.get(t["priority"], "#999")
            unresolved_rows += (
                f"<tr>"
                f"<td>{idx}</td><td>{t['ticket_id']}</td><td>{t['category']}</td>"
                f"<td><span style='color:{priority_color};font-weight:bold;'>{t['priority']}</span></td>"
                f"<td>{t['resolution_time_hours']}</td><td>{t['satisfaction']}/5</td>"
                f"<td>{desc_short}</td>"
                f"</tr>"
            )
    
    # 构建分类统计表格行
    category_rows = ""
    for stat in category_stats:
        pct = round(stat["count"] / total * 100, 1)
        category_rows += (
            f"<tr>"
            f"<td>{stat['category']}</td><td>{stat['count']}</td><td>{pct}%</td>"
            f"<td>{stat['resolved_count']}</td><td>{stat['unresolved_count']}</td>"
            f"<td>{stat['avg_resolution_time']}</td><td>{stat['avg_satisfaction']}</td>"
            f"<td>{stat['satisfaction_rate']}%</td>"
            f"</tr>"
        )
    
    # 构建关键洞察
    top_category = max(category_stats, key=lambda x: x["unresolved_count"]) if category_stats else None
    worst_satisfaction = min(category_stats, key=lambda x: x["avg_satisfaction"]) if category_stats else None
    
    insights_html = ""
    insight_items = []
    if sorted_unresolved:
        insight_items.append(f"待处理工单紧急：当前有 {len(sorted_unresolved)} 条未解决工单，其中 {critical_count} 条超过 72 小时未处理，建议优先跟进。")
    if top_category and top_category["unresolved_count"] > 0:
        insight_items.append(f"{top_category['category']} 类问题未解决工单最多（{top_category['unresolved_count']} 条），需加强该类问题的处理能力。")
    if worst_satisfaction:
        insight_items.append(f"{worst_satisfaction['category']} 类满意度最低（{worst_satisfaction['avg_satisfaction']}/5.0），建议重点优化服务流程。")
    if low_satisfaction_count > total * 0.25:
        insight_items.append(f"整体满意度偏低：有 {low_satisfaction_count} 条工单给出了 1-2 分评价（占比 {round(low_satisfaction_count/total*100,1)}%），客户体验亟需改善。")
    
    # 新增洞察：时序趋势和反复问题
    if time_series_data and time_series_data["rising_categories"]:
        top_rise = time_series_data["rising_categories"][0]
        insight_items.append(f"趋势预警：{top_rise['category']} 类问题在后半周期明显上升（增加 {top_rise['change']} 条），建议排查根因防止持续恶化。")
    if recurring_data:
        if recurring_data["similar_pairs"]:
            insight_items.append(f"疑似重复提交：发现 {len(recurring_data['similar_pairs'])} 对高相似度工单，可能存在客户重复提交，建议合并处理并主动联系客户。")
        top_pattern = recurring_data["pattern_groups"][0] if recurring_data["pattern_groups"] else None
        if top_pattern:
            insight_items.append(f"高频问题主题：「{top_pattern['pattern']}」被反复提及 {top_pattern['count']} 次，建议从系统层面根除此类问题。")
    
    # 新增洞察：SLA 合规
    if resolution_data and resolution_data["sla_violations"]:
        v = resolution_data["sla_violations"]
        insight_items.append(f"SLA 合规风险：共 {len(v)} 条工单超出 SLA 标准，其中最长超出 {v[0]['overtime']}h，建议关注。")
    
    # 新增洞察：异常检测
    if anomalies_data and anomalies_data["anomalies"]:
        high_count = anomalies_data["severity_counts"]["high"]
        insight_items.append(f"异常信号汇总：检测到 {anomalies_data['total_count']} 条异常（高危 {high_count} 条），请参见异常检测章节。")
    
    for i, item in enumerate(insight_items, 1):
        insights_html += f"<li>{item}</li>"
    
    # ---------- 生成时序分析 HTML 片段 ----------
    time_series_html = ""
    time_series_chart_tag = ""
    if time_series_data:
        # 时序趋势图 base64 嵌入
        if time_series_chart_path and os.path.exists(time_series_chart_path):
            with open(time_series_chart_path, "rb") as ts_img:
                ts_base64 = base64.b64encode(ts_img.read()).decode("utf-8")
            time_series_chart_tag = (
                f'<img src="data:image/png;base64,{ts_base64}" '
                f'alt="时序趋势图" style="max-width:100%;border:1px solid #e0e0e0;border-radius:8px;"/>'
            )
        
        # 每日工单表格行
        ts_dates = time_series_data["dates"]
        daily_rows = ""
        for d in ts_dates:
            day_total = time_series_data["daily_total"].get(d, 0)
            day_cats = time_series_data["daily_category"].get(d, {})
            if day_cats:
                top_cat = max(day_cats, key=day_cats.get)
                cat_str = f"{top_cat}({day_cats[top_cat]})"
            else:
                cat_str = "-"
            daily_rows += f"<tr><td>{d[5:]}</td><td>{day_total}</td><td>{cat_str}</td></tr>"
        
        # 上升分类表格行
        rising_rows = ""
        rising = time_series_data["rising_categories"]
        rising_note = ""
        if rising:
            for c in rising:
                pct_str = f"+{c['change_pct']}%" if c["change_pct"] != float('inf') else "新增"
                rising_rows += f"<tr><td>{c['category']}</td><td>{c['first_half_count']}</td><td>{c['second_half_count']}</td><td style='color:#e74c3c;font-weight:bold;'>+{c['change']}</td><td style='color:#e74c3c;'>{pct_str}</td></tr>"
            top_rise = rising[0]
            rising_note = (
                f"<div class='alert alert-critical'>"
                f"⚠️ <strong>{top_rise['category']}</strong> 类问题上升最明显："
                f"前半段 {top_rise['first_half_count']} 条 → 后半段 {top_rise['second_half_count']} 条"
                f"（增加 {top_rise['change']} 条）。建议排查该类问题的根因。"
                f"</div>"
            )
        else:
            rising_note = "<div class='alert'>无明显上升的分类。</div>"
        
        first_half_str = f"{time_series_data['first_half_dates'][0][5:]}~{time_series_data['first_half_dates'][-1][5:]}"
        second_half_str = f"{time_series_data['second_half_dates'][0][5:]}~{time_series_data['second_half_dates'][-1][5:]}"
        
        time_series_html = f"""
<h2>📅 五、时序趋势分析</h2>
<p><strong>数据时间跨度</strong>：{ts_dates[0]} 至 {ts_dates[-1]}（共 {len(ts_dates)} 天）</p>
<h3>每日工单数量统计</h3>
<table>
<tr><th>日期</th><th>工单总数</th><th>主要分类</th></tr>
{daily_rows}
</table>
<h3>前后半段对比：明显上升的问题分类</h3>
<p style="color:#666;">对比前半段（{first_half_str}）与后半段（{second_half_str}）</p>
<table>
<tr><th>分类</th><th>前半段</th><th>后半段</th><th>增量</th><th>增长率</th></tr>
{rising_rows}
</table>
{rising_note}
<div class="chart-section">
{time_series_chart_tag}
<p style="color:#888;font-size:13px;text-align:center;margin-top:4px;">图：每日工单数量时序趋势（按分类堆叠，红色虚线为前后半段分界）</p>
</div>
"""
    
    # ---------- 生成反复问题分析 HTML 片段 ----------
    recurring_html = ""
    if recurring_data:
        # 高相似度工单对表格
        similar_rows = ""
        similar_pairs = recurring_data["similar_pairs"]
        if similar_pairs:
            for p in similar_pairs[:10]:
                desc_a = p["desc_a"][:25] + ("..." if len(p["desc_a"]) > 25 else "")
                desc_b = p["desc_b"][:25] + ("..." if len(p["desc_b"]) > 25 else "")
                similar_rows += f"<tr><td>{p['ticket_a']}</td><td>{p['ticket_b']}</td><td style='color:#e67e22;font-weight:bold;'>{p['similarity']}</td><td>{desc_a}</td><td>{desc_b}</td></tr>"
            similar_note = f"<p>共发现 <strong>{len(similar_pairs)}</strong> 对相似度较高的工单（阈值 0.45）</p>"
            if len(similar_pairs) > 10:
                similar_note += f"<p style='color:#888;font-size:13px;'>（仅展示前 10 对，共 {len(similar_pairs)} 对）</p>"
        else:
            similar_note = "<p>未发现高相似度的工单对。</p>"
        
        # 关键词模式聚类（取出现次数前3名，含并列）
        pattern_html = ""
        all_patterns = recurring_data["pattern_groups"]
        if all_patterns:
            top_pats = all_patterns[:3]
            if len(all_patterns) > 3:
                threshold = all_patterns[2]["count"]
                top_pats = [pg for pg in all_patterns if pg["count"] >= threshold]
            pattern_html += f"<p style='color:#888;font-size:13px;margin-bottom:8px;'>仅展示出现次数最多的前 {len(top_pats)} 类（含并列）</p>"
            for pg in top_pats:
                ticket_ids = ", ".join(t["ticket_id"] for t in pg["tickets"])
                pattern_html += f"<div class='alert'><strong>📌 {pg['pattern']}</strong>（出现 {pg['count']} 次）<br>涉及工单：{ticket_ids}</div>"
        if not pattern_html:
            pattern_html = "<p>未发现反复出现的问题主题。</p>"
        
        recurring_html = f"""
<h2>🔁 六、反复出现问题分析</h2>
<p style="color:#666;">由于数据中无客户ID字段，采用文本相似度分析和关键词模式聚类两种策略识别反复出现的问题</p>
<h3>6.1 高相似度工单对（可能为重复提交）</h3>
{similar_note}
<table>
<tr><th>工单A</th><th>工单B</th><th>相似度</th><th>描述A</th><th>描述B</th></tr>
{similar_rows}
</table>
<h3>6.2 反复出现的问题主题</h3>
{pattern_html}
"""
    
    # ---------- 生成处理时效分析 HTML 片段 ----------
    resolution_html = ""
    heatmap_img_tag = ""
    resolution_img_tag = ""
    
    if resolution_data:
        # 热力图 base64
        if heatmap_chart_path and os.path.exists(heatmap_chart_path):
            with open(heatmap_chart_path, "rb") as hm_img:
                hm_base64 = base64.b64encode(hm_img.read()).decode("utf-8")
            heatmap_img_tag = f'<img src="data:image/png;base64,{hm_base64}" alt="优先级×时长热力图" style="max-width:100%;border:1px solid #e0e0e0;border-radius:8px;"/>'
        
        # 处理时效分布图 base64
        if resolution_chart_path and os.path.exists(resolution_chart_path):
            with open(resolution_chart_path, "rb") as rt_img:
                rt_base64 = base64.b64encode(rt_img.read()).decode("utf-8")
            resolution_img_tag = f'<img src="data:image/png;base64,{rt_base64}" alt="处理时效分布图" style="max-width:100%;border:1px solid #e0e0e0;border-radius:8px;"/>'
        
        # 分布表
        dist_rows = ""
        dist_total = sum(d["count"] for d in resolution_data["distribution"]) or 1
        for d in resolution_data["distribution"]:
            pct = round(d["count"] / dist_total * 100, 1)
            top_cat = d.get("top_category", "-") or "-"
            dist_rows += f"<tr><td>{d['label']}</td><td>{d['count']}</td><td>{pct}%</td><td>{top_cat}</td></tr>"
        
        # SLA 违规表
        violations = resolution_data["sla_violations"]
        violation_section = ""
        if violations:
            violation_rows = ""
            for v in violations:
                pct = round(v["overtime"] / v["sla_limit"] * 100)
                violation_rows += (
                    f"<tr><td>{v['ticket_id']}</td><td>{v['category']}</td><td>{v['priority']}</td>"
                    f"<td>{v['sla_limit']}h</td><td>{v['actual_time']}h</td>"
                    f"<td style='color:#e74c3c;'>+{v['overtime']}h ({pct}%)</td><td>{v['status']}</td></tr>"
                )
            violation_section = f"""
<h3>SLA 违规工单（共 {len(violations)} 条）</h3>
<table>
<tr><th>工单ID</th><th>分类</th><th>优先级</th><th>SLA标准</th><th>实际时长</th><th>超出</th><th>状态</th></tr>
{violation_rows}
</table>
"""
        else:
            violation_section = "<div class='alert'>✅ 所有工单均符合 SLA 标准！</div>"
        
        # 优先级执行效果表
        pe_rows = ""
        for p in resolution_data["priority_effect"]:
            pass_mark = "✅" if p["avg_resolution_time"] <= p["sla_limit"] else "❌"
            pe_rows += (
                f"<tr><td>{p['priority']}</td><td>{p['sla_limit']}h</td><td>{p['total']}</td>"
                f"<td>{p['resolved']}</td><td>{p['unresolved']}</td>"
                f"<td>{p['avg_resolution_time']}h</td><td>{pass_mark}</td></tr>"
            )
        
        sla = resolution_data["sla_hours"]
        resolution_html = f"""
<h2>⏱️ 七、处理时效分布与 SLA 合规检测</h2>
<p><strong>SLA 标准</strong>：高优先级 ≤ {sla['高']}h | 中优先级 ≤ {sla['中']}h | 低优先级 ≤ {sla['低']}h</p>
<h3>处理时长区间分布</h3>
<table>
<tr><th>时长区间</th><th>工单数量</th><th>占比</th><th>主要分类</th></tr>
{dist_rows}
</table>
{violation_section}
<h3>优先级执行效果验证</h3>
<table>
<tr><th>优先级</th><th>SLA标准</th><th>总数</th><th>已解决</th><th>未解决</th><th>平均处理时长</th><th>是否达标</th></tr>
{pe_rows}
</table>
<div class="chart-section">
{heatmap_img_tag}
<p style="color:#888;font-size:13px;margin-top:4px;">图：优先级×处理时长交叉热力图，红色越深表示工单越密集</p>
</div>
<div class="chart-section">
{resolution_img_tag}
<p style="color:#888;font-size:13px;margin-top:4px;">图：上为处理时长分布直方图，下为各分类处理时长箱线图</p>
</div>
"""
    
    # ---------- 生成异常检测 HTML 片段 ----------
    anomaly_html = ""
    if anomalies_data and anomalies_data["anomalies"]:
        anom = anomalies_data
        sev = anom["severity_counts"]
        anomaly_items = ""
        current_type = ""
        for a in anom["anomalies"]:
            sev_icon = "🔴" if a["severity"] == "high" else "🟡"
            if a["type"] != current_type:
                current_type = a["type"]
                anomaly_items += f"<h3>{sev_icon} {a['type']}异常</h3>"
            anomaly_items += f"""
<div class='alert {'alert-critical' if a['severity'] == 'high' else ''}'>
<strong>{a['description']}</strong><br>
<small style='color:#666;'>判断依据：{a['evidence']}</small><br>
<small style='color:#666;'>建议：{a['suggestion']}</small>
</div>"""
        
        anomaly_html = f"""
<h2>🚨 八、异常检测汇总</h2>
<div class="alert {'alert-critical' if sev['high'] > 0 else ''}">
<strong>检测到异常信号：共 {anom['total_count']} 条</strong>
（高危 {sev['high']} 条 / 中危 {sev['medium']} 条）
</div>
{anomaly_items}
"""
    elif anomalies_data:
        anomaly_html = "<h2>🚨 八、异常检测汇总</h2><div class='alert'>✅ 未检测到异常信号，系统运行正常！</div>"
    
    # ---------- 生成分析维度说明 HTML ----------
    dimension_html = """
<h2>📐 九、分析维度说明</h2>
<p>本报告从以下多个维度对工单数据进行分析：</p>
<table>
<tr><th>维度</th><th>分析内容</th><th>决策价值</th></tr>
<tr><td><strong>时间趋势</strong></td><td>每日工单数量变化、前后半段对比</td><td>发现工单量激增的时间点，预判工作量</td></tr>
<tr><td><strong>类型分布</strong></td><td>各分类工单占比、解决率、满意度</td><td>识别高风险问题领域，合理分配资源</td></tr>
<tr><td><strong>严重程度</strong></td><td>优先级分布、SLA合规、处理超时</td><td>确保重要问题优先处理，监控服务质量</td></tr>
<tr><td><strong>时效分布</strong></td><td>处理时长区间、箱线图统计</td><td>评估团队处理效率，识别效率瓶颈</td></tr>
<tr><td><strong>关联关系</strong></td><td>相似工单、重复问题主题</td><td>发现系统性根因，减少重复工单</td></tr>
<tr><td><strong>异常信号</strong></td><td>超时/满意度/趋势异常检测</td><td>主动发现潜在风险，防患于未然</td></tr>
</table>
"""
    
    # 组装完整 HTML
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>工单数据分析报告</title>
<style>
  body {{ font-family: "Microsoft YaHei", "Segoe UI", sans-serif; max-width: 1000px; margin: 0 auto; padding: 24px; background: #f8f9fa; color: #333; }}
  h1 {{ text-align: center; color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 12px; }}
  h2 {{ color: #2c3e50; border-left: 4px solid #3498db; padding-left: 12px; margin-top: 32px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 12px 0; background: #fff; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }}
  th {{ background: #34495e; color: #fff; padding: 10px 8px; text-align: center; font-size: 14px; }}
  td {{ padding: 8px; border-bottom: 1px solid #ecf0f1; text-align: center; font-size: 14px; }}
  tr:hover {{ background: #f5f8fa; }}
  .summary-box {{ display: flex; flex-wrap: wrap; gap: 16px; margin: 16px 0; }}
  .summary-card {{ flex: 1; min-width: 140px; background: #fff; padding: 16px; border-radius: 8px; text-align: center; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }}
  .summary-card .value {{ font-size: 24px; font-weight: bold; color: #3498db; }}
  .summary-card .label {{ font-size: 13px; color: #7f8c8d; margin-top: 4px; }}
  .alert {{ background: #fff3cd; border: 1px solid #ffeaa7; border-radius: 6px; padding: 12px 16px; margin: 8px 0; }}
  .alert-critical {{ background: #fdecea; border: 1px solid #f5b7b1; }}
  ul {{ line-height: 1.8; }}
  .chart-section {{ text-align: center; margin: 16px 0; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 12px; color: #fff; }}
</style>
</head>
<body>

<h1>工单数据分析报告</h1>

<h2>⚠️ 一、未解决工单汇总（优先级排序）</h2>
<p style="color:#666;">以下工单按 <strong>处理时长从长到短</strong>、<strong>优先级从高到低</strong> 排序</p>

<table>
<tr><th>序号</th><th>工单ID</th><th>分类</th><th>优先级</th><th>处理时长(h)</th><th>满意度</th><th>问题描述</th></tr>
{unresolved_rows}
</table>

<div class="alert alert-critical">
  <strong>紧急程度分析：</strong>
  🚨 超 72 小时未处理工单：<strong>{critical_count}</strong> 条 &nbsp;|&nbsp;
  🔥 高优先级未解决工单：<strong>{high_priority}</strong> 条
</div>

<h2>📊 二、总体概况</h2>
<div class="summary-box">
  <div class="summary-card"><div class="value">{total}</div><div class="label">工单总数</div></div>
  <div class="summary-card"><div class="value">{resolved}</div><div class="label">已解决</div></div>
  <div class="summary-card"><div class="value" style="color:#e74c3c;">{unresolved}</div><div class="label">未解决</div></div>
  <div class="summary-card"><div class="value">{resolution_rate}%</div><div class="label">解决率</div></div>
  <div class="summary-card"><div class="value">{avg_satisfaction}</div><div class="label">平均满意度/5.0</div></div>
  <div class="summary-card"><div class="value" style="color:#e74c3c;">{low_satisfaction_count}</div><div class="label">低满意度工单(≤2分)</div></div>
</div>

<h2>✅ 三、数据质量校验</h2>
<div class="alert">{validation_result}</div>

<h2>📈 四、分类统计分析</h2>
<div class="chart-section">
{chart_img_tag}
</div>
<table>
<tr><th>分类</th><th>数量</th><th>占比</th><th>已解决</th><th>未解决</th><th>平均处理时长(h)</th><th>平均满意度</th><th>满意度达标率</th></tr>
{category_rows}
</table>

{time_series_html}

{recurring_html}

{resolution_html}

{anomaly_html}

{dimension_html}

<h2>💡 十、关键洞察与建议</h2>
<ul>
{insights_html}
</ul>

</body>
</html>"""
    return html


# ============================================================
# 主执行
# ============================================================

# ---------- [SupervisorA] 数据阶段总检（与 langgraph_agent.py 角色对齐） ----------
def _supervisor_checkpoint_data(tickets, fields_def, new_fields_info):
    """
    [SupervisorA · 角色④] 数据阶段总检
    检查工单非空、字段定义存在、标准字段覆盖率，并输出警告/错误；
    新字段仅提醒不阻塞。
    """
    warnings: list[str] = []
    errors: list[str] = []
    if not tickets:
        errors.append("工单列表为空，后续分析无意义")
    if not fields_def:
        errors.append("未能加载 task5_ticket_fields.md 标准字段定义")
    if tickets and fields_def:
        total = len(tickets) * len(fields_def)
        miss = sum(1 for t in tickets for fn in fields_def if fn not in t)
        coverage = round((total - miss) / total * 100, 2) if total > 0 else 0.0
        if coverage < 95:
            warnings.append(f"标准字段覆盖率仅 {coverage}%，低于 95% 阈值")
        if coverage < 50:
            errors.append(f"标准字段覆盖率仅 {coverage}%，已低于 50% 底线")
    if new_fields_info:
        warnings.append(new_fields_info)
    if errors:
        raise RuntimeError("[SupervisorA 拦截] 数据阶段失败:\n  - " + "\n  - ".join(errors))
    return warnings


# ---------- [SupervisorB] 分析阶段审查（与 langgraph_agent.py 角色对齐） ----------
def _supervisor_checkpoint_analysis(tickets, category_stats, sorted_unresolved,
                                     time_series_data, recurring_data, resolution_data, anomalies_data):
    """
    [SupervisorB · 角色⑪] 分析阶段审查
    6 个核心分析结果缺项自动补空结构，避免下游 KeyError；并对分类统计合计做合理性检查。
    """
    warnings: list[str] = []
    patch_count = 0
    if not category_stats:
        category_stats = []
        warnings.append("分类统计为空，已补空列表兜底")
        patch_count += 1
    if sorted_unresolved is None:
        sorted_unresolved = []
        patch_count += 1
    if not time_series_data:
        time_series_data = {"dates": [], "daily_total": {}, "daily_category": {},
                            "rising_categories": [], "category_trend": [],
                            "first_half_dates": [], "second_half_dates": []}
        warnings.append("时序分析为空，已补空结构兜底")
        patch_count += 1
    if not recurring_data:
        recurring_data = {"similar_pairs": [], "pattern_groups": []}
        warnings.append("重复问题模式为空，已补空结构兜底")
        patch_count += 1
    if not resolution_data:
        resolution_data = {"distribution": [], "category_time_stats": [], "sla_hours": {},
                           "sla_violations": [], "violation_by_category": {}, "priority_effect": []}
        warnings.append("SLA/时效分析为空，已补空结构兜底")
        patch_count += 1
    if not anomalies_data:
        anomalies_data = {"anomalies": [], "total_count": 0,
                          "severity_counts": {"high": 0, "medium": 0, "low": 0}, "anomaly_types": []}
        warnings.append("异常检测为空，已补空结构兜底")
        patch_count += 1
    if tickets and category_stats:
        stat_sum = sum(s.get("count", 0) for s in category_stats)
        if stat_sum != len(tickets):
            warnings.append(f"分类统计合计 {stat_sum} ≠ 工单总数 {len(tickets)}，可能存在工单未被分类")
    return (category_stats, sorted_unresolved, time_series_data,
            recurring_data, resolution_data, anomalies_data, warnings, patch_count)


# ---------- [SupervisorC] 最终报告审查（与 langgraph_agent.py 角色对齐） ----------
def _supervisor_review_report(report: str, report_dir: str) -> tuple[str, dict, list]:
    """
    [SupervisorC · 角色⑭] 最终报告审查
    检查章节覆盖、图表文件存在性，并生成"附录：多Agent质量审查日志"注入报告末尾。
    """
    from datetime import datetime
    warnings: list[str] = []
    issues: list[str] = []
    sections_count = sum(1 for ln in report.splitlines() if ln.lstrip().startswith("## "))
    if len(report.strip()) < 1000:
        issues.append(f"报告字符数 {len(report)}，疑似内容过短")
    if sections_count < 8:
        warnings.append(f"一级章节数 {sections_count}（建议 ≥ 8）")
    required_keywords = ["未解决工单", "分类统计", "时序", "SLA", "异常", "动态字段", "关键洞察"]
    missing = [kw for kw in required_keywords if kw not in report]
    if missing:
        warnings.append("报告中缺少章节/关键字段：" + "、".join(missing))
    expected = ["分类统计图.png", "时序趋势图.png", "处理时效分布图.png", "优先级时长热力图.png"]
    missing_charts = [f for f in expected if not os.path.isfile(os.path.join(report_dir, "charts", f))]
    if missing_charts:
        warnings.append(f"缺少图表文件：{', '.join(missing_charts)}")

    log_lines = []
    log_lines.append("\n## 🧭 附录：多 Agent 质量审查日志\n")
    log_lines.append("下表汇总 SupervisorA / SupervisorB / SupervisorC 的检查记录。\n")
    log_lines.append("| 检查点 | 时间 | 结论 | 警告 |")
    log_lines.append("|--------|------|------|------|")
    # SupervisorC 结果行
    ws_all = "；".join(warnings + ([f"严重：{i}" for i in issues] if issues else [])) or "无"
    conclusion = "通过（已完成最终审查）" if not issues and not warnings else "通过（含改进建议）" if not issues else "未通过"
    log_lines.append(f"| SupervisorC (报告阶段) | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | {conclusion} | {ws_all} |")
    log_lines.append("")
    if warnings or issues:
        log_lines.append("### 📌 Supervisor 审查改进建议")
        log_lines.extend([f"- ⚠️ {w}" for w in warnings])
        log_lines.extend([f"- ❌ {i}" for i in issues])
        log_lines.append("")

    report_new = report + "\n".join(log_lines)
    review = {"sections_count": sections_count, "warnings": warnings,
              "issues": issues, "pass": not issues}
    return report_new, review, warnings


def main():
    """
    主入口（多 Agent 版本：共 14 角色，按 4 条链路编排，含 3 个 Supervisor 检查点）。
    角色图：
      数据：DataAgent → QualityAgent → FieldAgent → [SupervisorA]
      分析：CategoryAgent → TriageAgent → TrendAgent → PatternAgent → SlaAgent → AnomalyAgent → [SupervisorB]
      可视：VisualAgent×4
      报告：ReportAgent → [SupervisorC]
    """
    print("=" * 60)
    print("📋 工单数据分析（多 Agent 版本）")
    print("=" * 60)

    # ---------- 数据链路 ----------
    # [角色① DataAgent] 数据加载
    print("\n[DataAgent] 加载数据...")
    tickets = load_tickets()
    fields_def = load_field_definitions()
    print(f"   ✅ 加载 {len(tickets)} 条工单，解析 {len(fields_def)} 个字段定义")

    # [角色② QualityAgent] 字段校验
    print("\n[QualityAgent] 字段校验...")
    validation_result = validate_fields(tickets, fields_def)
    print(f"   {validation_result}")

    # [角色③ FieldAgent] 动态字段检测 + 标准字段健康度体检
    print("\n[FieldAgent] 动态字段检测 + 标准字段健康度体检...")
    standard = set(fields_def.keys())
    all_fields: set = set()
    for t in tickets:
        all_fields.update(t.keys())
    new_field_names = sorted(all_fields - standard)
    new_fields_info = ""
    if new_field_names:
        new_fields_info = f"检测到 {len(new_field_names)} 个非标准字段：{', '.join(new_field_names)}（报告中将单独说明）"
        print(f"   ⚠️  {new_fields_info}")
    else:
        print("   ✅ 未发现非标准字段")

    # 标准字段健康度体检（覆盖率、非空率、类型符合性）
    type_map = {"int": "number", "float": "number", "str": "string",
                "bool": "boolean", "list": "array", "dict": "object"}
    standard_health = []
    for fn in sorted(standard):
        info = fields_def[fn]
        declared_type = info.get("type", "unknown")
        present_count = sum(1 for t in tickets if fn in t)
        non_null_count = sum(1 for t in tickets if fn in t and t[fn] is not None and t[fn] != "" and not (isinstance(t[fn], (list, dict)) and len(t[fn]) == 0))
        coverage_rate = round(present_count / len(tickets) * 100, 1) if tickets else 0
        non_null_rate = round(non_null_count / present_count * 100, 1) if present_count else 0
        actual_types = set()
        for t in tickets:
            if fn in t and t[fn] is not None:
                actual_types.add(type(t[fn]).__name__)
        actual_business = {type_map.get(t, t) for t in actual_types}
        type_match = (declared_type in actual_business) if actual_business else False
        standard_health.append({
            "field_name": fn, "declared_type": declared_type,
            "coverage_rate": coverage_rate, "non_null_rate": non_null_rate,
            "actual_types": sorted(actual_types), "type_match": type_match,
        })
    # 构建动态字段分析章节文本（后续插入到报告中）
    dyn_section_lines = ["## 🧩 四、动态字段分析\n"]
    if new_field_names:
        dyn_section_lines.append(f"> ⚠️ **检测到 {len(new_field_names)} 个标准字段之外的新增字段**：{', '.join(new_field_names)}\n")
    else:
        dyn_section_lines.append(f"> ✅ **本次上传工单字段与标准字段（task5_ticket_fields.md）完全一致，无新增字段。**\n")
        dyn_section_lines.append(f"> 共检测 {len(tickets)} 条工单 × {len(standard)} 个标准字段，覆盖率与非空率详见下表。\n")
    dyn_section_lines.append("")
    dyn_section_lines.append("### 4.1 标准字段健康度体检\n")
    dyn_section_lines.append("| 字段名 | 声明类型 | 覆盖率 | 非空率 | 实际类型 | 类型符合 |")
    dyn_section_lines.append("|--------|----------|--------|--------|----------|----------|")
    for h in standard_health:
        dyn_section_lines.append(
            f"| {h['field_name']} | {h['declared_type']} | {h['coverage_rate']}% | "
            f"{h['non_null_rate']}% | {'/'.join(h['actual_types']) or '-'} | "
            f"{'✅' if h['type_match'] else '❌'} |"
        )
    dyn_section_lines.append("")
    mismatch = [h["field_name"] for h in standard_health if not h["type_match"]]
    low_cov = [h["field_name"] for h in standard_health if h["coverage_rate"] < 100]
    if mismatch:
        dyn_section_lines.append(f"- ⚠️ 类型不符合字段：{', '.join(mismatch)}\n")
    if low_cov:
        dyn_section_lines.append(f"- ⚠️ 覆盖率未达 100% 的字段：{', '.join(low_cov)}\n")
    if not mismatch and not low_cov:
        dyn_section_lines.append("- ✅ 所有标准字段覆盖率 100% 且类型完全符合，数据质量优秀。\n")
    dyn_section_lines.append("")
    dynamic_section = "\n".join(dyn_section_lines)
    print(f"   ✅ 标准字段健康度体检完成（{len(standard_health)} 个字段）")

    # [角色④ SupervisorA] 数据阶段总检
    print("\n[SupervisorA] 数据阶段总检...")
    sup_a_warnings = _supervisor_checkpoint_data(tickets, fields_def, new_fields_info)
    if sup_a_warnings:
        for w in sup_a_warnings:
            print(f"   ⚠️  {w}")
    else:
        print("   ✅ 数据阶段全部通过，无警告")

    # ---------- 分析链路 ----------
    # [角色⑤ CategoryAgent] 分类统计
    print("\n[CategoryAgent] 分类统计...")
    category_stats = analyze_categories(tickets)
    print(f"   ✅ 识别 {len(category_stats)} 个问题分类:")
    for stat in category_stats:
        print(f"      - {stat['category']}: {stat['count']} 条 (未解决 {stat['unresolved_count']})")

    # [角色⑥ TriageAgent] 未解决工单排序
    print("\n[TriageAgent] 未解决工单排序（分诊）...")
    sorted_unresolved = sort_unresolved_tickets(tickets)
    print(f"   ✅ 共 {len(sorted_unresolved)} 条未解决工单:")
    for idx, t in enumerate(sorted_unresolved, 1):
        print(f"      {idx}. {t['ticket_id']} | {t['category']} | 时长:{t['resolution_time_hours']}h | 优先级:{t['priority']}")

    # [角色⑦ TrendAgent] 时序分析
    print("\n[TrendAgent] 时序趋势分析...")
    time_series_data = analyze_time_series(tickets)
    if time_series_data["rising_categories"]:
        print(f"   ✅ 识别到 {len(time_series_data['rising_categories'])} 个明显上升的分类:")
        for c in time_series_data["rising_categories"]:
            print(f"      - {c['category']}: {c['first_half_count']}→{c['second_half_count']} (+{c['change']})")
    else:
        print("   ✅ 未发现明显上升的分类")

    # [角色⑧ PatternAgent] 反复出现问题
    print("\n[PatternAgent] 反复出现问题模式识别...")
    recurring_data = analyze_recurring_issues(tickets)
    print(f"   ✅ 高相似度工单对：{len(recurring_data['similar_pairs'])} 对")
    print(f"   ✅ 反复出现的问题主题：{len(recurring_data['pattern_groups'])} 个")
    for pg in recurring_data["pattern_groups"][:3]:
        print(f"      - {pg['pattern']}（{pg['count']} 次）")

    # [角色⑨ SlaAgent] SLA + 时效分布
    print("\n[SlaAgent] 处理时效分布 + SLA 合规检测...")
    resolution_data = analyze_resolution_time_distribution(tickets)
    print(f"   ✅ SLA 违规工单：{len(resolution_data['sla_violations'])} 条")
    print(f"   ✅ 优先级执行效果已验证")

    # [角色⑩ AnomalyAgent] 异常检测
    print("\n[AnomalyAgent] 综合异常信号检测...")
    anomalies_data = detect_anomalies(tickets, category_stats, time_series_data, recurring_data)
    sev = anomalies_data["severity_counts"]
    print(f"   ✅ 检测到 {anomalies_data['total_count']} 条异常（高危 {sev['high']} / 中危 {sev['medium']} / 低危 {sev['low']}）")

    # [角色⑪ SupervisorB] 分析阶段审查 + 缺项补齐
    print("\n[SupervisorB] 分析阶段审查 + 缺项补齐...")
    (category_stats, sorted_unresolved, time_series_data, recurring_data,
     resolution_data, anomalies_data, sup_b_warnings, patch_count
     ) = _supervisor_checkpoint_analysis(tickets, category_stats, sorted_unresolved,
                                         time_series_data, recurring_data, resolution_data, anomalies_data)
    print(f"   ✅ 完成审查，结构补齐 {patch_count} 项")
    for w in sup_b_warnings:
        print(f"   ⚠️  {w}")

    # ---------- 可视化链路 ----------
    print("\n[VisualAgent × 4] 生成可视化图表与分析报告...")
    current_dir = os.path.dirname(os.path.abspath(__file__))

    # 生成带日期+顺序号的输出文件夹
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

    # 创建图表子目录 charts/，将所有 PNG 图表集中存放
    charts_dir = os.path.join(report_dir, "charts")
    os.makedirs(charts_dir, exist_ok=True)

    # [VisualAgent 图1] 分类统计图
    chart_path = os.path.join(charts_dir, "分类统计图.png")
    chart_filename = "charts/分类统计图.png"  # Markdown 中的相对路径引用
    generate_category_chart(category_stats, chart_path)
    print(f"   ✅ [VisualAgent 图1] 分类统计图 -> {chart_path}")

    # [VisualAgent 图2] 时序趋势图
    ts_chart_path = os.path.join(charts_dir, "时序趋势图.png")
    ts_chart_filename = "charts/时序趋势图.png"
    generate_time_series_chart(time_series_data, ts_chart_path)
    print(f"   ✅ [VisualAgent 图2] 时序趋势图 -> {ts_chart_path}")

    # [VisualAgent 图3] 处理时效分布图
    rt_chart_path = os.path.join(charts_dir, "处理时效分布图.png")
    rt_chart_filename = "charts/处理时效分布图.png"
    generate_resolution_time_chart(resolution_data, rt_chart_path)
    print(f"   ✅ [VisualAgent 图3] 处理时效分布图 -> {rt_chart_path}")

    # [VisualAgent 图4] 优先级×时长热力图
    heatmap_path = os.path.join(charts_dir, "优先级时长热力图.png")
    heatmap_filename = "charts/优先级时长热力图.png"
    generate_heatmap(tickets, heatmap_path)
    print(f"   ✅ [VisualAgent 图4] 优先级×时长热力图 -> {heatmap_path}")

    # ---------- 报告链路 ----------
    # [角色⑬ ReportAgent] 报告编写
    print("\n[ReportAgent] 报告编写...")
    report = generate_report(tickets, validation_result, category_stats, sorted_unresolved, chart_filename,
                             time_series_data, ts_chart_filename, recurring_data,
                             resolution_data, rt_chart_filename, heatmap_filename, anomalies_data)
    # 将 FieldAgent 的"动态字段分析"章节插入到"数据质量校验"之后
    # 定位锚点：报告中的"## ✅ 三、数据质量校验"章节
    quality_anchor = "## ✅ 三、数据质量校验"
    if quality_anchor in report:
        # 找到该章节之后的第一个 "## " 标题位置，在其前面插入动态字段章节
        anchor_pos = report.index(quality_anchor)
        # 从锚点往后找下一个 "## " 开头的行（非本章节）
        search_from = anchor_pos + len(quality_anchor)
        next_section_pos = report.find("\n## ", search_from)
        if next_section_pos == -1:
            # 没找到下一章，追加到末尾
            report = report + "\n" + dynamic_section
        else:
            report = report[:next_section_pos] + "\n" + dynamic_section + report[next_section_pos:]
    else:
        # 没有数据质量校验章节，追加到报告开头之后
        report = dynamic_section + "\n" + report
    print(f"   ✅ Markdown 报告初稿长度: {len(report)} 字（含动态字段章节）")

    # [角色⑭ SupervisorC] 最终报告审查 + 附录注入
    print("\n[SupervisorC] 最终报告审查...")
    report, review, sup_c_warnings = _supervisor_review_report(report, report_dir)
    print(f"   审查结论：sections={review['sections_count']} pass={review['pass']}")
    for w in sup_c_warnings:
        print(f"   ⚠️  {w}")
    if not sup_c_warnings and review["pass"]:
        print("   ✅ 报告审查全部通过")

    # 保存报告
    report_path = os.path.join(report_dir, "工单分析报告.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"   ✅ Markdown 报告已保存 -> {report_path}")

    html_report = generate_html_report(tickets, validation_result, category_stats, sorted_unresolved, chart_path,
                                       time_series_data, ts_chart_path, recurring_data,
                                       resolution_data, rt_chart_path, heatmap_path, anomalies_data)
    html_report_path = os.path.join(report_dir, "工单分析报告.html")
    with open(html_report_path, "w", encoding="utf-8") as f:
        f.write(html_report)
    print(f"   ✅ HTML 报告（内嵌图片）已保存 -> {html_report_path}")

    # 控制台输出摘要
    print("\n" + "=" * 60)
    print("📄 分析报告（Markdown，前 1800 字摘要）")
    print("=" * 60)
    print(report[:1800])
    print("\n💡 提示：完整 Markdown/HTML 报告请查看输出目录，HTML 已内嵌图片可直接浏览器打开。")
    print(f"📌 Markdown : {report_path}")
    print(f"📌 HTML     : {html_report_path}")
    print("\n✅ 所有报告生成完毕！")


def generate_pdf_report(html_content, output_path, **kwargs):
    """
    将 HTML 报告内容转换为 PDF 文件
    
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
        
        # 检查是否传入了分析数据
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
        
        # 创建 PDF
        pdf = FPDF()
        pdf.add_page()
        
        # 注册中文字体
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
        
        # ========== 标题页 ==========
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
        
        # ========== 一、未解决工单汇总 ==========
        pdf.set_font(font_name, 'B', 16)
        pdf.cell(0, 10, text="一、未解决工单汇总", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(5)
        
        if sorted_unresolved:
            # 表头
            pdf.set_font(font_name, 'B', 10)
            headers = ['序号', '工单ID', '分类', '优先级', '时长(h)', '满意度', '问题描述']
            widths = [15, 25, 25, 20, 20, 20, 65]
            
            for i, (header, width) in enumerate(zip(headers, widths)):
                pdf.cell(width, 10, text=header, border=1, align='C')
            pdf.ln()
            
            # 表格数据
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
        
        # ========== 二、分类统计分析 ==========
        pdf.add_page()
        pdf.set_font(font_name, 'B', 16)
        pdf.cell(0, 10, text="二、分类统计分析", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(5)
        
        # 分类统计表格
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
        
        # 插入分类统计图
        if chart_path and os.path.exists(chart_path):
            pdf.ln(5)
            pdf.set_font(font_name, '', 9)
            pdf.cell(0, 5, text="各分类工单数量与满意度分析", new_x="LMARGIN", new_y="NEXT", align='C')
            pdf.image(chart_path, x=15, w=180)
        
        # ========== 三、时序趋势分析 ==========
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
                
                # 每日工单表格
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
                
                # 上升分类表格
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
            
            # 插入时序趋势图
            if time_series_chart_path and os.path.exists(time_series_chart_path):
                pdf.ln(5)
                pdf.set_font(font_name, '', 9)
                pdf.cell(0, 5, text="每日工单数量时序趋势", new_x="LMARGIN", new_y="NEXT", align='C')
                pdf.image(time_series_chart_path, x=15, w=180)
        
        # ========== 四、处理时效分布与 SLA 合规检测 ==========
        if resolution_data:
            pdf.add_page()
            pdf.set_font(font_name, 'B', 16)
            pdf.cell(0, 10, text="四、处理时效分布与 SLA 合规检测", new_x="LMARGIN", new_y="NEXT")
            pdf.ln(5)
            
            # 时效分布表格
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
            
            # SLA 违规表格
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
                for v in sla_violations[:20]:  # 最多显示 20 条
                    pdf.cell(widths[0], 7, text=v['ticket_id'], border=1, align='C')
                    pdf.cell(widths[1], 7, text=v['category'], border=1, align='C')
                    pdf.cell(widths[2], 7, text=v['priority'], border=1, align='C')
                    pdf.cell(widths[3], 7, text=f"{v['sla_limit']}h", border=1, align='C')
                    pdf.cell(widths[4], 7, text=f"{v['actual_time']}h", border=1, align='C')
                    pdf.cell(widths[5], 7, text=f"+{v['overtime']}h", border=1, align='C')
                    pdf.ln()
            
            # 插入图表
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
        
        # ========== 五、异常检测汇总 ==========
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
            
            # 按类型分组显示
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
        
        # ========== 六、关键洞察与建议 ==========
        pdf.add_page()
        pdf.set_font(font_name, 'B', 16)
        pdf.cell(0, 10, text="六、关键洞察与建议", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(5)
        
        # 生成洞察列表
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
            high_count = anomalies_data["severity_counts"]["high"]
            insights.append(f"9. 异常信号汇总: 检测到 {anomalies_data['total_count']} 条异常(高危 {high_count} 条)，请参见异常检测章节。")
        
        pdf.set_font(font_name, '', 10)
        for insight in insights:
            pdf.multi_cell(0, 7, text=insight)
            pdf.ln(1)
            pdf.set_font(font_name, '', 10)
            pdf.ln(1)
        
        # 保存 PDF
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


if __name__ == "__main__":
    main()
