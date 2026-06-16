#!/usr/bin/env python3
"""
Embodied-Eval Aggregator
========================
Reads all per-task JSON results from RESULTS_DIR and emits:
  - summary.json               (machine-readable aggregate)
  - report.html                (human-readable dashboard, self-contained)

Pure stdlib only (no matplotlib needed) -> SVG charts rendered manually,
so the same image works without extra container deps.
"""
import json, os, glob, html, math
from collections import defaultdict
from datetime import datetime


def load_all(results_dir):
    paths = sorted(glob.glob(os.path.join(results_dir, "result-*.json")))
    out = []
    for p in paths:
        try:
            with open(p) as f:
                out.append(json.load(f))
        except Exception as e:
            print(f"[agg] skip {p}: {e}", flush=True)
    return out


def aggregate(records):
    by_family = defaultdict(lambda: {"succ": 0, "n": 0,
                                     "steps": [], "smooth": [], "dist": []})
    by_scene  = defaultdict(lambda: {"succ": 0, "n": 0})
    heat = defaultdict(lambda: {"succ": 0, "n": 0})

    total_eps = total_succ = 0
    for r in records:
        f, s = r["task_family"], r["scene"]
        by_family[f]["succ"] += r["successes"]
        by_family[f]["n"]    += r["episodes"]
        by_family[f]["steps"].append(r["avg_steps"])
        by_family[f]["smooth"].append(r["avg_smoothness"])
        by_family[f]["dist"].append(r["avg_final_distance"])
        by_scene[s]["succ"]  += r["successes"]
        by_scene[s]["n"]     += r["episodes"]
        heat[(f, s)]["succ"] += r["successes"]
        heat[(f, s)]["n"]    += r["episodes"]
        total_eps  += r["episodes"]
        total_succ += r["successes"]

    fam_rows = []
    for f, v in by_family.items():
        fam_rows.append({
            "family": f,
            "n_episodes": v["n"],
            "success_rate": round(v["succ"] / v["n"], 4) if v["n"] else 0,
            "avg_steps":  round(sum(v["steps"]) / len(v["steps"]), 2),
            "avg_smoothness": round(sum(v["smooth"]) / len(v["smooth"]), 4),
            "avg_final_distance": round(sum(v["dist"]) / len(v["dist"]), 4),
        })
    fam_rows.sort(key=lambda x: x["success_rate"], reverse=True)

    scene_rows = [{"scene": s,
                   "n_episodes": v["n"],
                   "success_rate": round(v["succ"] / v["n"], 4) if v["n"] else 0}
                  for s, v in by_scene.items()]
    scene_rows.sort(key=lambda x: x["success_rate"], reverse=True)

    return {
        "total_tasks":     len(records),
        "total_episodes":  total_eps,
        "total_successes": total_succ,
        "overall_success_rate":
            round(total_succ / total_eps, 4) if total_eps else 0,
        "policy": records[0]["policy"] if records else "unknown",
        "by_family": fam_rows,
        "by_scene":  scene_rows,
        "heatmap":   {f"{f}|{s}": round(v["succ"] / v["n"], 4)
                      for (f, s), v in heat.items() if v["n"]},
    }


# ----------------- SVG chart helpers -----------------
def bar_chart_svg(rows, key_field, value_field, title, w=720, h=320):
    pad_l, pad_r, pad_t, pad_b = 130, 30, 40, 60
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    n = len(rows)
    if n == 0:
        return f"<svg width='{w}' height='80'><text x='10' y='40'>no data</text></svg>"
    bar_h = plot_h / n * 0.7
    gap   = plot_h / n * 0.3
    parts = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}' "
             f"font-family='Helvetica,Arial' font-size='12'>"]
    parts.append(f"<text x='{w/2}' y='22' text-anchor='middle' "
                 f"font-weight='bold' font-size='15'>{html.escape(title)}</text>")
    # Axis
    parts.append(f"<line x1='{pad_l}' y1='{pad_t}' x2='{pad_l}' "
                 f"y2='{pad_t+plot_h}' stroke='#333'/>")
    parts.append(f"<line x1='{pad_l}' y1='{pad_t+plot_h}' "
                 f"x2='{pad_l+plot_w}' y2='{pad_t+plot_h}' stroke='#333'/>")
    for tick in [0.0, 0.25, 0.5, 0.75, 1.0]:
        x = pad_l + plot_w * tick
        parts.append(f"<line x1='{x}' y1='{pad_t}' x2='{x}' "
                     f"y2='{pad_t+plot_h}' stroke='#eee'/>")
        parts.append(f"<text x='{x}' y='{pad_t+plot_h+15}' "
                     f"text-anchor='middle' fill='#555'>{tick:.2f}</text>")
    for i, row in enumerate(rows):
        v = row[value_field]
        y = pad_t + i * (bar_h + gap) + gap / 2
        bw = plot_w * v
        col = "#3a86ff" if v >= 0.6 else ("#ffb703" if v >= 0.3 else "#e63946")
        parts.append(f"<rect x='{pad_l}' y='{y}' width='{bw}' height='{bar_h}' "
                     f"fill='{col}' rx='3'/>")
        parts.append(f"<text x='{pad_l-8}' y='{y+bar_h*0.7}' "
                     f"text-anchor='end' fill='#222'>"
                     f"{html.escape(str(row[key_field]))}</text>")
        parts.append(f"<text x='{pad_l+bw+5}' y='{y+bar_h*0.7}' "
                     f"fill='#222'>{v:.2%}</text>")
    parts.append("</svg>")
    return "".join(parts)


def heatmap_svg(heatmap, families, scenes, title, w=720, cell=46):
    pad_l, pad_t = 160, 70
    h = pad_t + cell * len(families) + 30
    w = max(w, pad_l + cell * len(scenes) + 60)
    parts = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}' "
             f"font-family='Helvetica,Arial' font-size='12'>"]
    parts.append(f"<text x='{w/2}' y='22' text-anchor='middle' "
                 f"font-weight='bold' font-size='15'>{html.escape(title)}</text>")
    for j, sc in enumerate(scenes):
        x = pad_l + j * cell + cell / 2
        parts.append(f"<text x='{x}' y='{pad_t-10}' text-anchor='middle'>"
                     f"{html.escape(sc)}</text>")
    for i, fa in enumerate(families):
        y = pad_t + i * cell + cell * 0.65
        parts.append(f"<text x='{pad_l-8}' y='{y}' text-anchor='end'>"
                     f"{html.escape(fa)}</text>")
        for j, sc in enumerate(scenes):
            v = heatmap.get(f"{fa}|{sc}")
            x = pad_l + j * cell
            if v is None:
                parts.append(f"<rect x='{x}' y='{pad_t+i*cell}' "
                             f"width='{cell-2}' height='{cell-2}' "
                             f"fill='#f0f0f0' stroke='#ddd'/>")
                continue
            r = int(255 * (1 - v)); g = int(180 * v + 60); b = 80
            parts.append(f"<rect x='{x}' y='{pad_t+i*cell}' "
                         f"width='{cell-2}' height='{cell-2}' "
                         f"fill='rgb({r},{g},{b})'/>")
            parts.append(f"<text x='{x+cell/2}' y='{pad_t+i*cell+cell*0.6}' "
                         f"text-anchor='middle' fill='white' "
                         f"font-size='11'>{int(v*100)}</text>")
    parts.append("</svg>")
    return "".join(parts)


def histogram_svg(values, title, bins=20, w=720, h=260):
    if not values:
        return ""
    pad_l, pad_r, pad_t, pad_b = 50, 20, 40, 40
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    lo, hi = min(values), max(values)
    if hi == lo: hi = lo + 1
    counts = [0] * bins
    for v in values:
        idx = min(bins - 1, int((v - lo) / (hi - lo) * bins))
        counts[idx] += 1
    mx = max(counts)
    bw = plot_w / bins
    parts = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}' "
             f"font-family='Helvetica,Arial' font-size='12'>"]
    parts.append(f"<text x='{w/2}' y='22' text-anchor='middle' "
                 f"font-weight='bold' font-size='15'>{html.escape(title)}</text>")
    parts.append(f"<line x1='{pad_l}' y1='{pad_t+plot_h}' "
                 f"x2='{pad_l+plot_w}' y2='{pad_t+plot_h}' stroke='#333'/>")
    for i, c in enumerate(counts):
        bh = plot_h * (c / mx) if mx else 0
        x = pad_l + i * bw
        y = pad_t + plot_h - bh
        parts.append(f"<rect x='{x+1}' y='{y}' width='{bw-2}' height='{bh}' "
                     f"fill='#8338ec' rx='2'/>")
    for k in range(5):
        x = pad_l + plot_w * k / 4
        v = lo + (hi - lo) * k / 4
        parts.append(f"<text x='{x}' y='{pad_t+plot_h+18}' "
                     f"text-anchor='middle' fill='#555'>{v:.0f}</text>")
    parts.append("</svg>")
    return "".join(parts)


# ----------------- HTML render -----------------
HTML_TPL = """<!DOCTYPE html>
<html><head><meta charset='utf-8'>
<title>VLA Embodied-Eval Report</title>
<style>
body{{font-family:Helvetica,Arial,sans-serif;margin:0;background:#f5f6fa;color:#222}}
.container{{max-width:1100px;margin:0 auto;padding:24px}}
.header{{background:linear-gradient(135deg,#3a86ff,#8338ec);color:white;
        padding:24px 32px;border-radius:12px;margin-bottom:20px}}
.header h1{{margin:0 0 8px 0;font-size:26px}}
.kpi-row{{display:flex;gap:16px;margin:20px 0}}
.kpi{{flex:1;background:white;border-radius:10px;padding:16px;
      box-shadow:0 2px 6px rgba(0,0,0,.06);text-align:center}}
.kpi .v{{font-size:28px;font-weight:bold;color:#3a86ff}}
.kpi .l{{font-size:12px;color:#666;margin-top:4px;text-transform:uppercase}}
.card{{background:white;border-radius:10px;padding:20px;
       margin-bottom:20px;box-shadow:0 2px 6px rgba(0,0,0,.06)}}
.card h2{{margin-top:0;font-size:18px;border-left:4px solid #3a86ff;padding-left:10px}}
table{{width:100%;border-collapse:collapse;font-size:13px}}
th,td{{padding:8px 10px;text-align:left;border-bottom:1px solid #eee}}
th{{background:#fafbfc;color:#555}}
.tag{{display:inline-block;padding:2px 8px;border-radius:10px;font-size:11px;color:white}}
.good{{background:#06d6a0}} .mid{{background:#ffb703}} .bad{{background:#e63946}}
.foot{{text-align:center;color:#888;font-size:12px;margin:20px 0}}
</style></head><body>
<div class='container'>
<div class='header'>
  <h1>🤖 VLA Embodied-Eval Report</h1>
  <div>Policy: <b>{policy}</b> &nbsp;|&nbsp; Generated: {ts}</div>
</div>
<div class='kpi-row'>
  <div class='kpi'><div class='v'>{tasks}</div><div class='l'>Tasks (Pods)</div></div>
  <div class='kpi'><div class='v'>{eps}</div><div class='l'>Total Episodes</div></div>
  <div class='kpi'><div class='v'>{succ}</div><div class='l'>Successes</div></div>
  <div class='kpi'><div class='v'>{rate:.1%}</div><div class='l'>Overall Success</div></div>
</div>
<div class='card'><h2>📊 Success Rate by Task Family</h2>{chart_family}</div>
<div class='card'><h2>🏞 Success Rate by Scene</h2>{chart_scene}</div>
<div class='card'><h2>🔥 Family × Scene Heatmap</h2>{chart_heat}</div>
<div class='card'><h2>📈 Average-Steps Distribution</h2>{chart_hist}</div>
<div class='card'><h2>🏆 Family Leaderboard</h2>
<table><thead><tr><th>#</th><th>Family</th><th>Episodes</th><th>Success</th>
<th>Avg Steps</th><th>Smoothness</th><th>Final Dist (m)</th></tr></thead><tbody>
{rows_family}
</tbody></table></div>
<div class='foot'>Argo Workflows · Embodied-Eval · pure-stdlib SVG</div>
</div></body></html>"""


def tag(v):
    cls = "good" if v >= 0.6 else ("mid" if v >= 0.3 else "bad")
    return f"<span class='tag {cls}'>{v:.1%}</span>"


def render_html(summ, records):
    fams = [r["family"] for r in summ["by_family"]]
    scenes = sorted({r["scene"] for r in summ["by_scene"]})
    chart_family = bar_chart_svg(summ["by_family"], "family",
                                 "success_rate", "Success Rate by Family")
    chart_scene  = bar_chart_svg(summ["by_scene"], "scene",
                                 "success_rate", "Success Rate by Scene")
    chart_heat   = heatmap_svg(summ["heatmap"], fams, scenes,
                               "Per (Family, Scene) Success Rate %")
    chart_hist   = histogram_svg([r["avg_steps"] for r in records],
                                 "Per-Task Avg Steps")
    rows_html = []
    for i, r in enumerate(summ["by_family"], 1):
        rows_html.append(
            f"<tr><td>{i}</td><td>{html.escape(r['family'])}</td>"
            f"<td>{r['n_episodes']}</td><td>{tag(r['success_rate'])}</td>"
            f"<td>{r['avg_steps']}</td><td>{r['avg_smoothness']}</td>"
            f"<td>{r['avg_final_distance']}</td></tr>")
    return HTML_TPL.format(
        policy=html.escape(summ["policy"]),
        ts=datetime.utcnow().isoformat() + "Z",
        tasks=summ["total_tasks"], eps=summ["total_episodes"],
        succ=summ["total_successes"], rate=summ["overall_success_rate"],
        chart_family=chart_family, chart_scene=chart_scene,
        chart_heat=chart_heat, chart_hist=chart_hist,
        rows_family="\n".join(rows_html))


def main():
    results_dir = os.environ.get("RESULTS_DIR", "/mnt/results")
    out_dir     = os.environ.get("REPORT_DIR",  "/mnt/results/report")
    os.makedirs(out_dir, exist_ok=True)
    records = load_all(results_dir)
    print(f"[agg] loaded {len(records)} result files from {results_dir}",
          flush=True)
    summ = aggregate(records)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summ, f, indent=2)
    with open(os.path.join(out_dir, "report.html"), "w") as f:
        f.write(render_html(summ, records))
    print(f"[agg] wrote {out_dir}/summary.json and report.html", flush=True)
    print(f"[agg] OVERALL success_rate = {summ['overall_success_rate']:.2%}",
          flush=True)


if __name__ == "__main__":
    main()
