"""
AgentWeb - 工单分析 Web 版
============================================================

使用 Flask + LangGraph 原生功能构建，不依赖任何大模型 API。

功能：
  1. 用户通过 Web 界面上传工单 JSON 文件（标准格式或带扩展字段均可）
  2. 后端调用 langgraph_agent.py 中的 LangGraph 工作流执行全量分析
  3. 每次分析结果保存至 report/<年月日_顺序号>/ 目录（与命令行模式一致）
  4. 页面可在线浏览 Markdown 报告，并下载 Markdown / HTML 报告及图表

启动方式：
    python agent_web.py       # 默认 http://127.0.0.1:5000
"""

import os
import json
import traceback
from datetime import datetime

# Flask 导入
from flask import (
    Flask,
    request,
    render_template_string,
    send_file,
    redirect,
    url_for,
    flash,
    abort,
)
from werkzeug.utils import secure_filename

# LangGraph 工作流导入
from langgraph_agent import build_graph

# ============================================================
# Flask 应用初始化
# ============================================================

app = Flask(__name__)
# 简单使用固定 SECRET_KEY（本地使用场景；生产环境请用环境变量覆盖）
app.secret_key = "agentweb-ticket-analyzer-secret"

# 允许上传的最大文件大小（50MB）
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024

# 上传后保存原始 JSON 的目录（便于回溯）
UPLOAD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

# 报告根目录（每次运行会在其下创建 YYYYMMDD_NN 子目录）
REPORT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "report")
os.makedirs(REPORT_ROOT, exist_ok=True)


# ============================================================
# 工具函数
# ============================================================

def _make_report_dir() -> str:
    """
    创建本次分析输出的子目录，命名规则：年月日_两位顺序号
    例如：20260801_01 / 20260801_02
    """
    date_str = datetime.now().strftime("%Y%m%d")
    seq = 1
    while os.path.exists(os.path.join(REPORT_ROOT, f"{date_str}_{seq:02d}")):
        seq += 1
    report_dir = os.path.join(REPORT_ROOT, f"{date_str}_{seq:02d}")
    os.makedirs(report_dir, exist_ok=True)
    return report_dir


def _markdown_to_html_simple(md_text: str) -> str:
    """
    将 Markdown 报告转换为轻量 HTML（纯 Python 实现，无外部依赖）。
    实现了：标题、表格、列表、加粗、链接、图片、引用、换行等本项目报告中实际用到的语法。
    """
    import html as _html
    lines = md_text.splitlines()
    out_lines = []
    in_table = False
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # ---------- 表格处理（至少包含 | 且含分隔符行） ----------
        if "|" in stripped and i + 1 < len(lines):
            next_line = lines[i + 1].strip()
            if "|" in next_line and all(c in set("-:| ") for c in next_line):
                if not in_table:
                    out_lines.append("<table border='1' cellpadding='6' cellspacing='0' style='border-collapse:collapse;'>")
                    in_table = True
                # 表头
                cells = [c.strip() for c in stripped.strip("|").split("|")]
                out_lines.append("<thead><tr>" + "".join(f"<th>{_inline(c)}</th>" for c in cells) + "</tr></thead><tbody>")
                i += 2  # 跳过分隔符行
                # 表体
                while i < len(lines):
                    body_line = lines[i].strip()
                    if "|" not in body_line:
                        break
                    body_cells = [c.strip() for c in body_line.strip("|").split("|")]
                    out_lines.append("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in body_cells) + "</tr>")
                    i += 1
                out_lines.append("</tbody></table>")
                in_table = False
                continue

        if in_table:
            # 退出表格模式
            out_lines.append("</tbody></table>")
            in_table = False

        # ---------- 图片 ----------
        if stripped.startswith("!["):
            alt, src = _parse_image(stripped)
            out_lines.append(f'<p><img src="{src}" alt="{alt}" style="max-width:100%;" /></p>')
            i += 1
            continue

        # ---------- 标题 ----------
        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            title = stripped.lstrip("#").strip()
            out_lines.append(f"<h{level}>{_inline(title)}</h{level}>")
            i += 1
            continue

        # ---------- 引用 ----------
        if stripped.startswith(">"):
            content = stripped[1:].strip()
            out_lines.append(f"<blockquote style='border-left:4px solid #ccc;padding:0.5em 1em;color:#555;background:#f9f9f9;'>{_inline(content)}</blockquote>")
            i += 1
            continue

        # ---------- 有序/无序列表 ----------
        if stripped.startswith("- ") or stripped.startswith("* "):
            items = []
            while i < len(lines):
                cur = lines[i].strip()
                if cur.startswith("- ") or cur.startswith("* "):
                    items.append(cur[2:].strip())
                    i += 1
                else:
                    break
            out_lines.append("<ul>" + "".join(f"<li>{_inline(it)}</li>" for it in items) + "</ul>")
            continue
        # 数字序号列表：1. xxx
        if len(stripped) >= 3 and stripped[0].isdigit() and stripped[1:3] == ". ":
            items = []
            while i < len(lines):
                cur = lines[i].strip()
                if len(cur) >= 3 and cur[0].isdigit() and cur[1:3] == ". ":
                    items.append(cur[3:].strip())
                    i += 1
                else:
                    break
            out_lines.append("<ol>" + "".join(f"<li>{_inline(it)}</li>" for it in items) + "</ol>")
            continue

        # ---------- 空行 ----------
        if stripped == "":
            out_lines.append("<br/>")
            i += 1
            continue

        # ---------- 普通段落 ----------
        out_lines.append(f"<p>{_inline(stripped)}</p>")
        i += 1

    if in_table:
        out_lines.append("</tbody></table>")

    css = """
    <style>
      body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif; max-width: 1100px; margin: 24px auto; padding: 0 16px; line-height: 1.7; color: #222; }
      h1,h2,h3,h4 { color: #1f4e79; margin-top: 1.2em; }
      h1 { border-bottom: 2px solid #1f4e79; padding-bottom: 0.3em; }
      table { margin: 1em 0; font-size: 14px; }
      th { background: #eef4fb; }
      blockquote { margin: 1em 0; }
      img { border: 1px solid #eee; border-radius: 6px; margin: 0.5em 0; }
      code { background: #f4f4f4; padding: 2px 4px; border-radius: 3px; }
    </style>
    """
    return "<!DOCTYPE html><html><head><meta charset='utf-8'><title>工单分析报告</title>" + css + "</head><body>" + "\n".join(out_lines) + "</body></html>"


def _inline(text: str) -> str:
    """行内元素格式化：加粗、代码、链接转义"""
    import html as _html
    t = _html.escape(text)
    # 加粗 **text**
    import re as _re
    t = _re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    # 行内代码 `text`
    t = _re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    return t


def _parse_image(line: str):
    """解析 ![alt](src) 格式"""
    import re
    m = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", line.strip())
    if m:
        return m.group(1), m.group(2)
    return "", ""


# ============================================================
# 页面：上传 + 首页
# ============================================================

INDEX_TEMPLATE = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>AgentWeb · 工单分析平台</title>
  <style>
    * { box-sizing: border-box; }
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif;
           background: linear-gradient(135deg,#667eea 0%,#764ba2 100%); min-height:100vh; margin:0; padding:40px 16px; color:#222;}
    .card { max-width:780px; margin:0 auto; background:#fff; border-radius:16px; padding:36px 40px; box-shadow:0 20px 60px rgba(0,0,0,.25); }
    h1 { margin:0 0 8px; color:#1f4e79; }
    .sub { color:#666; margin-bottom:28px; line-height:1.7; }
    .form-area { background:#f7f9fc; padding:24px; border-radius:12px; border:1px dashed #c8d2e0; }
    label { display:block; margin-bottom:8px; font-weight:600; color:#334; }
    input[type=file] { display:block; width:100%; padding:10px; background:#fff; border:1px solid #ccd5e0; border-radius:8px; margin-bottom:16px; cursor:pointer; }
    button { background:#1f4e79; color:#fff; border:0; padding:12px 28px; border-radius:8px; font-size:16px; font-weight:600; cursor:pointer; transition:all .2s; }
    button:hover { background:#2a6092; transform:translateY(-1px); }
    .tip { font-size:13px; color:#777; margin-top:12px; line-height:1.7; }
    .tip code { background:#eef2f7; padding:2px 6px; border-radius:3px; }
    .flash { padding:12px 16px; border-radius:8px; margin-bottom:16px; }
    .flash.err { background:#fdecea; color:#a8342c; border:1px solid #f5bfb8; }
    .flash.ok { background:#e7f7ec; color:#1f7a3c; border:1px solid #b4e3c2; }
    .history { margin-top:28px; }
    .history h3 { margin:0 0 12px; color:#1f4e79; }
    .history ul { list-style:none; padding:0; margin:0; }
    .history li { padding:10px 14px; margin-bottom:6px; background:#f7f9fc; border-radius:8px; display:flex; justify-content:space-between; align-items:center; }
    .history a { color:#1f4e79; text-decoration:none; font-weight:500; }
    .history a:hover { text-decoration:underline; }
  </style>
</head>
<body>
  <div class="card">
    <h1>🤖 AgentWeb · 工单分析平台</h1>
    <p class="sub">
      上传工单数据 JSON 文件，系统将调用 LangGraph 多 Agent 工作流进行全自动分析。<br/>
      字段基准以 <code>data/task5_ticket_fields.md</code> 为准，若上传的文件包含新增字段，会由动态字段分析 Agent 自动识别并在报告中提醒。
    </p>

    {% with messages = get_flashed_messages(with_categories=true) %}
      {% if messages %}
        {% for category, message in messages %}
          <div class="flash {{ category }}">{{ message|safe }}</div>
        {% endfor %}
      {% endif %}
    {% endwith %}

    <form method="POST" action="{{ url_for('upload_analyze') }}" enctype="multipart/form-data" class="form-area">
      <label for="tickets">选择工单 JSON 文件</label>
      <input type="file" id="tickets" name="tickets" accept=".json,application/json" required>
      <button type="submit">🚀 开始分析</button>
      <p class="tip">
        · 标准字段参考：<code>data/task5_ticket_fields.md</code><br/>
        · 单文件最大 50MB；数据必须是工单对象数组（list of objects）<br/>
        · 每次分析输出目录隔离，命名：<code>report/YYYYMMDD_NN/</code>
      </p>
    </form>

    <div class="history">
      <h3>📁 最近分析记录</h3>
      <ul>
        {% if runs %}
          {% for run in runs %}
            <li>
              <span><strong>{{ run.name }}</strong> · 生成时间 {{ run.mtime }}</span>
              <a href="{{ url_for('view_report', report_name=run.name) }}">查看报告 →</a>
            </li>
          {% endfor %}
        {% else %}
          <li><span style="color:#999;">暂无分析记录，上传一个 JSON 文件开始首次分析吧～</span></li>
        {% endif %}
      </ul>
    </div>
  </div>
</body>
</html>
"""


def _list_recent_runs(limit: int = 8):
    """列出 report/ 目录下最近的 YYYYMMDD_NN 子目录，按修改时间倒序"""
    entries = []
    if not os.path.isdir(REPORT_ROOT):
        return entries
    for name in os.listdir(REPORT_ROOT):
        full = os.path.join(REPORT_ROOT, name)
        if not os.path.isdir(full):
            continue
        # 必须存在 MD 报告才认为是一次有效分析
        if not os.path.isfile(os.path.join(full, "工单分析报告.md")):
            continue
        mtime = datetime.fromtimestamp(os.path.getmtime(full))
        entries.append({
            "name": name,
            "mtime": mtime.strftime("%Y-%m-%d %H:%M"),
            "_sort": os.path.getmtime(full),
        })
    entries.sort(key=lambda x: x["_sort"], reverse=True)
    return entries[:limit]


@app.route("/", methods=["GET"])
def index():
    """首页：上传表单 + 最近记录列表"""
    runs = _list_recent_runs()
    return render_template_string(INDEX_TEMPLATE, runs=runs)


# ============================================================
# 上传 + 执行分析
# ============================================================

@app.route("/upload", methods=["POST"])
def upload_analyze():
    """
    处理上传并触发 LangGraph 分析。
    流程：
      1. 校验 multipart 上传字段、文件扩展名
      2. 解析 JSON -> list[dict]
      3. 创建 report_dir
      4. 调用 build_graph().invoke(...) 执行工作流
      5. 保存 MD/HTML 报告到 report_dir
      6. 跳转到报告页
    """
    # ---- 1. 校验上传字段存在性 ----
    if "tickets" not in request.files:
        flash("未检测到上传文件，请选择一个 JSON 文件。", "err")
        return redirect(url_for("index"))
    f = request.files["tickets"]
    if not f or f.filename == "":
        flash("文件名为空，请重新选择。", "err")
        return redirect(url_for("index"))

    # ---- 2. 文件名安全处理 & 扩展名校验 ----
    safe_name = secure_filename(f.filename)
    if not safe_name.lower().endswith(".json"):
        flash("仅支持 .json 格式的工单数据文件。", "err")
        return redirect(url_for("index"))

    # ---- 3. 读取并解析 JSON ----
    try:
        raw_bytes = f.read()
        tickets = json.loads(raw_bytes.decode("utf-8"))
    except UnicodeDecodeError:
        flash("JSON 文件编码错误，请使用 UTF-8 编码。", "err")
        return redirect(url_for("index"))
    except json.JSONDecodeError as e:
        flash(f"JSON 解析失败：{e}", "err")
        return redirect(url_for("index"))

    if not isinstance(tickets, list):
        flash("上传的 JSON 顶层结构必须是数组（工单对象列表）。", "err")
        return redirect(url_for("index"))
    if len(tickets) == 0:
        flash("上传的 JSON 为空数组，没有任何工单可分析。", "err")
        return redirect(url_for("index"))
    if not all(isinstance(t, dict) for t in tickets):
        flash("JSON 数组内每个元素必须是工单对象（dict）。", "err")
        return redirect(url_for("index"))

    # ---- 4. 保存一份原始上传文件（便于回溯） ----
    upload_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    archive_path = os.path.join(UPLOAD_DIR, f"{upload_ts}_{safe_name}")
    try:
        with open(archive_path, "wb") as af:
            af.write(raw_bytes)
    except Exception:
        # 上传文件归档失败不影响主流程
        pass

    # ---- 5. 创建本次输出目录 & 执行 LangGraph ----
    report_dir = _make_report_dir()
    try:
        graph = build_graph()
        # 通过 state 把 tickets 和 report_dir 注入图中
        # load_data 节点会优先使用 state 传入的 tickets，report_dir 供图表/报告节点使用
        result = graph.invoke({
            "tickets": tickets,
            "report_dir": report_dir,
        })
    except Exception as e:
        traceback.print_exc()
        flash(f"LangGraph 工作流执行失败：{e}", "err")
        return redirect(url_for("index"))

    # ---- 6. 持久化 Markdown 报告 ----
    md_report = result.get("report", "")
    md_path = os.path.join(report_dir, "工单分析报告.md")
    with open(md_path, "w", encoding="utf-8") as mdf:
        mdf.write(md_report)

    # ---- 7. 生成 HTML 版本（用于在线浏览 + 下载） ----
    try:
        html_report = _markdown_to_html_simple(md_report)
    except Exception:
        html_report = (
            "<html><head><meta charset='utf-8'></head><body>"
            "<pre style='font-size:14px;white-space:pre-wrap;'>"
            + (md_report if isinstance(md_report, str) else "")
            + "</pre></body></html>"
        )
    html_path = os.path.join(report_dir, "工单分析报告.html")
    with open(html_path, "w", encoding="utf-8") as hf:
        hf.write(html_report)

    # 记录一个简短的元信息文件（上传文件名、工单数量、生成时间）
    meta = {
        "upload_filename": safe_name,
        "ticket_count": len(tickets),
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    try:
        with open(os.path.join(report_dir, "_meta.json"), "w", encoding="utf-8") as mf:
            json.dump(meta, mf, ensure_ascii=False, indent=2)
    except Exception:
        pass

    flash(f"✅ 分析完成！共处理 {len(tickets)} 条工单，输出目录：<code>{report_dir}</code>", "ok")
    # 报告名就是目录名 YYYYMMDD_NN
    report_name = os.path.basename(report_dir)
    return redirect(url_for("view_report", report_name=report_name))


# ============================================================
# 报告浏览 + 下载
# ============================================================

REPORT_VIEW_TEMPLATE = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>报告预览 · {{ report_name }}</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif; margin:0; background:#f4f6fa; color:#222; }
    .top-bar { position:sticky; top:0; z-index:10; background:#1f4e79; color:#fff; padding:14px 24px;
               display:flex; justify-content:space-between; align-items:center; box-shadow:0 2px 8px rgba(0,0,0,.15);}
    .top-bar h2 { margin:0; font-size:18px; }
    .top-bar .links a { color:#fff; text-decoration:none; background:#2a6092; padding:7px 14px; border-radius:6px; margin-left:8px; font-size:14px;}
    .top-bar .links a:hover { background:#356fa8; }
    .content { max-width:1150px; margin:24px auto; background:#fff; padding:24px 32px; border-radius:12px; box-shadow:0 4px 20px rgba(0,0,0,.06); min-height:70vh; }
    iframe { width:100%; height:85vh; border:1px solid #e5eaf1; border-radius:8px; background:#fff; }
    .fallback { white-space:pre-wrap; line-height:1.7; font-size:14px; }
    .meta { margin-bottom:16px; padding:12px 16px; background:#eef4fb; border-left:4px solid #1f4e79; border-radius:6px; color:#334; }
  </style>
</head>
<body>
  <div class="top-bar">
    <h2>📄 报告预览 · {{ report_name }}</h2>
    <div class="links">
      <a href="{{ url_for('index') }}">← 返回首页</a>
      <a href="{{ url_for('download_md', report_name=report_name) }}">⬇ 下载 Markdown</a>
      <a href="{{ url_for('download_html', report_name=report_name) }}">⬇ 下载 HTML</a>
    </div>
  </div>
  <div class="content">
    {% if meta %}
      <div class="meta">
        <strong>元信息：</strong>
        上传文件 <code>{{ meta.upload_filename }}</code>
        · 工单数量 {{ meta.ticket_count }}
        · 生成时间 {{ meta.generated_at }}
      </div>
    {% endif %}
    {% if use_html %}
      <iframe src="{{ url_for('serve_report_html', report_name=report_name) }}"></iframe>
    {% else %}
      <div class="fallback">{{ md_text }}</div>
    {% endif %}
  </div>
</body>
</html>
"""


@app.route("/report/<report_name>/", methods=["GET"])
def view_report(report_name):
    """浏览某次分析的报告（报告名就是目录名 YYYYMMDD_NN）"""
    report_dir = os.path.join(REPORT_ROOT, report_name)
    if not os.path.isdir(report_dir):
        abort(404)
    html_path = os.path.join(report_dir, "工单分析报告.html")
    md_path = os.path.join(report_dir, "工单分析报告.md")
    if not os.path.isfile(md_path):
        abort(404)

    # 元信息（如果存在）
    meta_path = os.path.join(report_dir, "_meta.json")
    meta = None
    if os.path.isfile(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as mf:
                meta = json.load(mf)
        except Exception:
            meta = None

    use_html = os.path.isfile(html_path)
    md_text = ""
    if not use_html:
        with open(md_path, "r", encoding="utf-8") as f:
            md_text = f.read()

    return render_template_string(
        REPORT_VIEW_TEMPLATE,
        report_name=report_name,
        meta=meta,
        use_html=use_html,
        md_text=md_text,
    )


@app.route("/report/<report_name>/html")
def serve_report_html(report_name):
    """直接提供 HTML 报告（被 iframe 引用，图片路径为相对路径正好在同一目录下）"""
    report_dir = os.path.join(REPORT_ROOT, report_name)
    html_path = os.path.join(report_dir, "工单分析报告.html")
    if not os.path.isfile(html_path):
        abort(404)
    return send_file(html_path, mimetype="text/html; charset=utf-8")


@app.route("/report/<report_name>/asset/<path:filename>")
def serve_report_asset(report_name, filename):
    """提供报告目录下的静态资源（主要是 .png 图表图片，支持 charts/ 子目录）"""
    report_dir = os.path.join(REPORT_ROOT, report_name)
    full_path = os.path.join(report_dir, filename)
    if not os.path.isfile(full_path):
        abort(404)
    # 简单白名单：只允许图片类和 PDF 类
    ext = os.path.splitext(full_path)[1].lower()
    if ext not in (".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".pdf"):
        abort(403)
    return send_file(full_path)


@app.route("/report/<report_name>/charts/<path:filename>")
def serve_report_chart(report_name, filename):
    """提供 charts/ 子目录下的图表图片（HTML 报告中 <img src="charts/xxx.png"> 的相对路径解析入口）"""
    report_dir = os.path.join(REPORT_ROOT, report_name)
    full_path = os.path.join(report_dir, "charts", filename)
    if not os.path.isfile(full_path):
        abort(404)
    ext = os.path.splitext(full_path)[1].lower()
    if ext not in (".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp"):
        abort(403)
    return send_file(full_path)


@app.route("/report/<report_name>/download/md")
def download_md(report_name):
    """下载 Markdown 报告"""
    report_dir = os.path.join(REPORT_ROOT, report_name)
    md_path = os.path.join(report_dir, "工单分析报告.md")
    if not os.path.isfile(md_path):
        abort(404)
    return send_file(md_path, as_attachment=True, download_name=f"工单分析报告_{report_name}.md")


@app.route("/report/<report_name>/download/html")
def download_html(report_name):
    """下载 HTML 报告（注意：HTML 内嵌相对路径图片，下载后需把图片放在同一目录才能看到图）"""
    report_dir = os.path.join(REPORT_ROOT, report_name)
    html_path = os.path.join(report_dir, "工单分析报告.html")
    if not os.path.isfile(html_path):
        abort(404)
    return send_file(html_path, as_attachment=True, download_name=f"工单分析报告_{report_name}.html")


# ============================================================
# 启动入口
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("🌐 AgentWeb - 工单分析 Web 平台")
    print("=" * 60)
    print("   默认地址: http://127.0.0.1:5000")
    print(f"   报告根目录: {REPORT_ROOT}")
    print(f"   上传文件归档: {UPLOAD_DIR}")
    print("   按 Ctrl+C 停止服务")
    print("=" * 60)
    # debug=False 是为了避免 Flask 重载导致 langgraph 图被重复构建
    app.run(host="0.0.0.0", port=5000, debug=False)
