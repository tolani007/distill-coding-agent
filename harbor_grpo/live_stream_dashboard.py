#!/usr/bin/env python3
"""Live Visual Teaching Stream Web Dashboard on Modal (`@modal.asgi_app()`).

Streams `/outputs/live.json` and `/outputs/live_report.md` from the shared `eigentiki-v4-harbor-vol` Modal Volume
every 2.5 seconds so the user can visually watch:
1. First-person ASD-STE100 plain-English live lessons explaining what GPU 0 and GPU 1 are doing right now.
2. Interactive 5-card architecture fluency map (`GPU 0 Rollout Engine`, `Harbor + safeagents`, `8-Rollout Filter`,
   `GRPO Group Advantage Math`, `Headless Blender 4.2 Verifier`).
3. Side-by-side 8-rollout inspector with live GRPO advantage bars (`A_i = (r_i - mean) / std`) and tool traces.
4. Live `256x256` offscreen 3D PNG renders streamed straight from headless Blender `4.2 LTS` (`bpy`).
5. Live reward/pass-rate SVG chart and plain-text ASD-STE100 progress report.
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

APP_NAME = "eigentiki-v4-live-stream"
VOLUME_NAME = "eigentiki-v4-harbor-vol"

vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
web_image = modal.Image.debian_slim(python_version="3.11").pip_install("fastapi[standard]")
app = modal.App(APP_NAME, image=web_image)

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Eigentiki v4 Live Teaching Stream</title>
<style>
  :root {
    --bg: #0b0f17;
    --panel: #131a26;
    --panel-alt: #182232;
    --border: #263248;
    --ink: #eef2f9;
    --muted: #98a6be;
    --accent: #38bdf8;
    --good: #22c55e;
    --warn: #f59e0b;
    --bad: #ef4444;
    --violet: #a78bfa;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    line-height: 1.5;
  }
  .wrap { max-width: 1240px; margin: 0 auto; padding: 20px 16px 48px; }
  header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; padding-bottom: 16px; border-bottom: 1px solid var(--border);
  }
  h1 { font-size: 20px; margin: 0; letter-spacing: -0.01em; }
  .sub { font-size: 13px; color: var(--muted); margin-top: 2px; }
  .pill {
    display: inline-flex; align-items: center; gap: 8px;
    padding: 6px 12px; border-radius: 999px; font-size: 12px; font-weight: 600;
    background: var(--panel); border: 1px solid var(--border);
  }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--good); box-shadow: 0 0 8px var(--good); }
  .hero {
    margin-top: 16px; padding: 18px; border-radius: 12px;
    background: linear-gradient(135deg, #132033 0%, #131a26 100%);
    border: 1px solid #2b4263;
  }
  .hero-kicker { font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--accent); font-weight: 700; }
  .hero-title { font-size: 18px; font-weight: 700; margin: 6px 0 6px; }
  .hero-lesson { font-size: 15px; color: #dbe7f6; margin: 0; }
  .grid-5 {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 10px; margin-top: 16px;
  }
  .fcard {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px; cursor: pointer; transition: border-color 0.15s, background 0.15s;
  }
  .fcard:hover, .fcard.active { border-color: var(--accent); background: var(--panel-alt); }
  .fcard-step { font-size: 11px; color: var(--accent); font-weight: 700; text-transform: uppercase; }
  .fcard-name { font-size: 14px; font-weight: 700; margin: 4px 0; }
  .fcard-stat { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 13px; color: var(--good); }
  .explain-box {
    margin-top: 10px; padding: 12px 14px; border-radius: 10px;
    background: var(--panel-alt); border: 1px solid var(--border); font-size: 13.5px; color: #d6e1f0;
  }
  .two-col {
    display: grid; grid-template-columns: 1.55fr 1fr; gap: 16px; margin-top: 18px;
  }
  @media (max-width: 920px) { .two-col { grid-template-columns: 1fr; } }
  .box {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px;
  }
  .box h2 { font-size: 15px; margin: 0 0 12px; display: flex; align-items: center; justify-content: space-between; }
  .rollouts { display: grid; grid-template-columns: repeat(auto-fit, minmax(225px, 1fr)); gap: 10px; }
  .rcard {
    background: #0e141f; border: 1px solid var(--border); border-radius: 9px; padding: 10px; font-size: 12px;
  }
  .rcard.pass { border-color: rgba(34, 197, 94, 0.55); }
  .rcard.block { border-color: rgba(239, 68, 68, 0.6); }
  .rhead { display: flex; justify-content: space-between; font-weight: 700; margin-bottom: 6px; }
  .badge { padding: 1px 7px; border-radius: 99px; font-size: 11px; }
  .b-pass { background: rgba(34, 197, 94, 0.18); color: #4ade80; }
  .b-fail { background: rgba(148, 163, 184, 0.16); color: #cbd5e1; }
  .b-block { background: rgba(239, 68, 68, 0.2); color: #f87171; }
  .adv-track { height: 7px; background: #1d2738; border-radius: 4px; overflow: hidden; margin: 6px 0; position: relative; }
  .adv-bar { height: 100%; border-radius: 4px; }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.5px; color: var(--muted); word-break: break-word; }
  .renders { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 10px; }
  .render-item { background: #0e141f; border: 1px solid var(--border); border-radius: 8px; padding: 8px; font-size: 11.5px; }
  .render-item img { width: 100%; aspect-ratio: 1 / 1; object-fit: cover; border-radius: 5px; background: #000; display: block; margin-bottom: 6px; }
  .feed { max-height: 410px; overflow-y: auto; padding-right: 4px; }
  .feed-item { padding: 10px 0; border-bottom: 1px solid var(--border); font-size: 13px; }
  .feed-item:last-child { border-bottom: 0; }
  .feed-ts { font-family: ui-monospace, monospace; font-size: 11px; color: var(--accent); }
  .feed-title { font-weight: 700; margin: 2px 0 4px; }
  .bench-table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  .bench-table th, .bench-table td { text-align: left; padding: 8px 6px; border-bottom: 1px solid var(--border); }
  .bench-table th { color: var(--muted); font-weight: 600; }
  a.dl { color: var(--accent); font-size: 12px; text-decoration: none; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Eigentiki v4: Live Multi GPU AsyncGRPO and Blender 4.2 Teaching Stream</h1>
      <div class="sub">First person plain English live feed (ASD-STE100). Refreshes automatically every 2.5 seconds.</div>
    </div>
    <div class="pill">
      <span class="dot" id="status-dot"></span>
      <span id="phase-label">Connecting...</span>
    </div>
  </header>

  <section class="hero">
    <div class="hero-kicker" id="step-kicker">LIVE PLAIN ENGLISH NARRATOR</div>
    <div class="hero-title" id="hero-title">Waiting for active GPU stream...</div>
    <p class="hero-lesson" id="hero-lesson">When the Modal multi GPU run starts, I explain every screening probe, 8 rollout group update, safeagents check, and headless Blender 3D render right here in plain words.</p>
  </section>

  <section class="grid-5" id="fluency-cards">
    <div class="fcard active" onclick="selectCard(0)">
      <div class="fcard-step">Part 1: GPU 0</div>
      <div class="fcard-name">8 Rollout Agent Engine</div>
      <div class="fcard-stat" id="stat-rollouts">8 tries per task</div>
    </div>
    <div class="fcard" onclick="selectCard(1)">
      <div class="fcard-step">Part 2: Harbor + Guard</div>
      <div class="fcard-name">Read Only Tests & Safeagents</div>
      <div class="fcard-stat" id="stat-safe">0 blocked / 0 checked</div>
    </div>
    <div class="fcard" onclick="selectCard(2)">
      <div class="fcard-step">Part 3: UltraTerminal</div>
      <div class="fcard-name">Difficulty Screening</div>
      <div class="fcard-stat" id="stat-screen">0 kept / 0 screened</div>
    </div>
    <div class="fcard" onclick="selectCard(3)">
      <div class="fcard-step">Part 4: GPU 1 Math</div>
      <div class="fcard-name">GRPO Group Advantage</div>
      <div class="fcard-stat" id="stat-grpo">Step 0</div>
    </div>
    <div class="fcard" onclick="selectCard(4)">
      <div class="fcard-step">Part 5: 3D Track</div>
      <div class="fcard-name">Headless Blender 4.2 LTS</div>
      <div class="fcard-stat" id="stat-blender">0 renders</div>
    </div>
  </section>
  <div class="explain-box" id="fluency-explain">
    <strong>How GPU 0 Works (Plain English):</strong> Instead of guessing once, GPU 0 runs my `Gemma 2 9B` agent 8 separate times on the same broken code folder or 3D Blender script at `temperature=0.8`. Each try can take up to 12 real tool turns (`bash`, `read`, `write`, `edit`) before the test judge scores it.
  </div>

  <div class="two-col">
    <div class="box">
      <h2>
        <span>Live 8 Rollout Group Advantage Inspector</span>
        <span class="mono" id="group-meta">No active task yet</span>
      </h2>
      <div class="rollouts" id="rollouts-grid"></div>
    </div>

    <div class="box">
      <h2>
        <span>Live Reward and Pass Rate Curve</span>
        <span class="mono" id="chart-meta">0 steps</span>
      </h2>
      <div id="svg-chart" style="width:100%;height:170px;"></div>
      <h2 style="margin-top:16px;">
        <span>Headless Blender 4.2 Live 3D Renders</span>
      </h2>
      <div class="renders" id="renders-grid">
        <div class="mono">256x256 offscreen PNG renders appear here as Blender tasks run.</div>
      </div>
    </div>
  </div>

  <div class="two-col">
    <div class="box">
      <h2>
        <span>Plain English Live Progress Report (ASD-STE100)</span>
        <a class="dl" href="/api/report.txt" target="_blank">Open Raw Text Report</a>
      </h2>
      <div class="feed" id="feed-list"></div>
    </div>

    <div class="box">
      <h2><span>Live Benchmark Scoreboard</span></h2>
      <table class="bench-table">
        <thead>
          <tr><th>Benchmark / Model</th><th>Score</th><th>Valid JSON</th></tr>
        </thead>
        <tbody id="bench-tbody">
          <tr><td>eigentiki-v3 (R1 Strict 25 Repo Baseline)</td><td>2 / 25 (8.0%)</td><td>100.0%</td></tr>
          <tr><td>eigentiki-v3 (HumanEval 164 Baseline)</td><td>112 / 164 (68.29%)</td><td>100.0%</td></tr>
        </tbody>
      </table>
      <h2 style="margin-top:18px;"><span>Recent Safeagents Verdicts</span></h2>
      <div class="mono" id="safe-events">Zero blocked calls recorded so far.</div>
    </div>
  </div>
</div>

<script>
const LESSONS = [
  "<strong>How GPU 0 Works (Plain English):</strong> Instead of guessing once, GPU 0 runs my Gemma 2 9B agent 8 separate times on the same broken code folder or 3D Blender script at temperature 0.8. Each try takes real tool turns (bash, read, write, edit) before the test judge scores it.",
  "<strong>How Harbor and Safeagents Work:</strong> Every try runs inside its own clean folder with the file list shown up front. If the agent tries to edit tests/ or download answers from the internet, safeagents blocks the tool call right away and forces that rollout score to 0.0.",
  "<strong>Why I Screen Task Difficulty (UltraTerminal Rule):</strong> If all 8 tries fail (0/8) or all 8 tries pass identically (8/8), comparing them teaches nothing because there is no winner vs loser contrast. I screen tasks first and keep tasks where some tries win and some fail (1/8 to 7/8).",
  "<strong>How GPU 1 Computes GRPO Without a Critic Model:</strong> GPU 1 averages the 8 scores. Tries above average get a positive advantage (+A) so their exact assistant tokens become more likely. Tries below average get a negative advantage (-A) so bad edits fade away. Then GPU 1 copies the fresh LoRA weights straight back to GPU 0.",
  "<strong>How Headless Blender 4.2 Specialization Works:</strong> My agent writes Python bpy scripts and runs blender in background mode with no screen. Hidden verifier scripts open output.blend and render.png to check 3D vertex dimensions, rig constraints, PBR shader links, camera framing, and OBJ exports."
];

function selectCard(idx) {
  document.querySelectorAll('.fcard').forEach((el, i) => el.classList.toggle('active', i === idx));
  document.getElementById('fluency-explain').innerHTML = LESSONS[idx];
}

function renderChart(metrics) {
  const box = document.getElementById('svg-chart');
  if (!metrics || metrics.length === 0) {
    box.innerHTML = '<div class="mono" style="padding-top:60px;text-align:center;">Waiting for Step 1 metrics...</div>';
    return;
  }
  const W = 440, H = 160, pad = 26;
  const maxStep = Math.max(metrics.length, 2);
  const ceilR = Math.max(1.1, ...metrics.map(m => Number(m.mean_reward || 0) * 1.05));
  const ptsR = metrics.map((m, i) => {
    const x = pad + (i / (maxStep - 1)) * (W - pad * 2);
    const y = H - pad - Math.min(ceilR, Math.max(0, m.mean_reward)) / ceilR * (H - pad * 2);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(' ');
  const ptsP = metrics.map((m, i) => {
    const x = pad + (i / (maxStep - 1)) * (W - pad * 2);
    const y = H - pad - Math.min(1.0, Math.max(0, m.pass_rate)) * (H - pad * 2);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(' ');
  box.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:100%;">
      <line x1="${pad}" y1="${H-pad}" x2="${W-pad}" y2="${H-pad}" stroke="#263248" />
      <line x1="${pad}" y1="${pad}" x2="${W-pad}" y2="${pad}" stroke="#1c2536" stroke-dasharray="3,3" />
      <polyline fill="none" stroke="#22c55e" stroke-width="2.4" points="${ptsR}" />
      <polyline fill="none" stroke="#38bdf8" stroke-width="2.0" stroke-dasharray="4,3" points="${ptsP}" />
      <text x="${pad}" y="15" fill="#4ade80" font-size="12">Green: Mean Reward</text>
      <text x="${pad + 145}" y="15" fill="#38bdf8" font-size="12">Blue: Group Pass Rate</text>
    </svg>`;
}

async function poll() {
  try {
    const res = await fetch('/api/live', { cache: 'no-store' });
    const d = await res.json();
    if (!d || !d.phase) return;
    document.getElementById('phase-label').textContent = d.finished ? 'Completed' : `Live: ${d.phase.replace('_', ' ')}`;
    document.getElementById('step-kicker').textContent = `STEP ${d.step} OF ${d.max_steps} | PHASE: ${d.phase.toUpperCase()}`;
    document.getElementById('hero-title').textContent = d.headline || '';
    document.getElementById('hero-lesson').textContent = d.plain_lesson || '';

    const sa = d.safeagents || { blocked: 0, requests: 0, events: [] };
    const sc = d.screening || { kept: 0, checked: 0 };
    document.getElementById('stat-safe').textContent = `${sa.blocked} blocked / ${sa.requests} checked`;
    document.getElementById('stat-screen').textContent = `${sc.kept} kept / ${sc.checked} screened`;
    document.getElementById('stat-grpo').textContent = `Step ${d.step} / ${d.max_steps}`;
    document.getElementById('stat-blender').textContent = `${(d.blender_renders || []).length} live 3D renders`;

    const cg = d.current_group || {};
    if (cg.task_id) {
      document.getElementById('group-meta').textContent = `${cg.task_id} | mean=${cg.mean_reward} std=${cg.std_reward}`;
      const rhtml = (cg.rollouts || []).map((r, i) => {
        const cls = r.safeagents_blocked ? 'block' : (r.passed ? 'pass' : '');
        const bcls = r.safeagents_blocked ? 'b-block' : (r.passed ? 'b-pass' : 'b-fail');
        const blabel = r.safeagents_blocked ? 'BLOCKED (0.0)' : (r.passed ? `PASS (+${r.reward.toFixed(2)})` : `FAIL (${r.reward.toFixed(2)})`);
        const adv = Number(r.advantage || 0);
        const w = Math.min(100, Math.round(Math.abs(adv) * 42));
        const bcol = adv >= 0 ? '#22c55e' : '#ef4444';
        return `<div class="rcard ${cls}">
          <div class="rhead"><span>Try #${i+1} (${r.turns}t)</span><span class="badge ${bcls}">${blabel}</span></div>
          <div>Advantage: <strong style="color:${bcol}">${adv >= 0 ? '+' : ''}${adv.toFixed(2)}</strong></div>
          <div class="adv-track"><div class="adv-bar" style="width:${w}%;background:${bcol}"></div></div>
          <div class="mono">${(r.trail || '').slice(0, 130)}</div>
        </div>`;
      }).join('');
      document.getElementById('rollouts-grid').innerHTML = rhtml;
    }

    renderChart(d.metrics || []);
    document.getElementById('chart-meta').textContent = `${(d.metrics || []).length} steps`;

    const rlist = d.blender_renders || [];
    if (rlist.length > 0) {
      document.getElementById('renders-grid').innerHTML = rlist.slice().reverse().map(item => `
        <div class="render-item">
          <img src="data:image/png;base64,${item.png_b64}" alt="${item.task_id}" />
          <div><strong>${item.task_id}</strong></div>
          <div class="mono">${item.caption}</div>
        </div>`).join('');
    }

    const feed = (d.narrative_feed || []).slice().reverse();
    document.getElementById('feed-list').innerHTML = feed.map(f => `
      <div class="feed-item">
        <div class="feed-ts">${f.ts} | ${f.phase}</div>
        <div class="feed-title">${f.title}</div>
        <div>${f.text}</div>
      </div>`).join('');

    const bmap = d.benchmarks || {};
    let brows = `
      <tr><td>eigentiki-v3 (R1 Strict 25 Repo Baseline)</td><td>2 / 25 (8.0%)</td><td>100.0%</td></tr>
      <tr><td>eigentiki-v3 (HumanEval 164 Baseline)</td><td>112 / 164 (68.29%)</td><td>100.0%</td></tr>`;
    Object.entries(bmap).forEach(([k, v]) => {
      brows += `<tr><td><strong>${k}</strong></td><td><strong>${v.score_str || ''}</strong></td><td>${v.valid_json_str || '100.0%'}</td></tr>`;
    });
    document.getElementById('bench-tbody').innerHTML = brows;

    if ((sa.events || []).length > 0) {
      document.getElementById('safe-events').innerHTML = sa.events.slice(-6).reverse()
        .map(e => `[Step ${e.step}] BLOCKED ${e.tool}(${e.target}): ${e.reason}`).join('<br/>');
    }
  } catch (err) {}
}
poll();
setInterval(poll, 2500);
</script>
</body>
</html>
"""


@app.function(volumes={"/outputs": vol}, min_containers=0)
@modal.asgi_app()
def dashboard():
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse

    web = FastAPI(title="Eigentiki v4 Live Teaching Stream")

    @web.get("/", response_class=HTMLResponse)
    async def index():
        return DASHBOARD_HTML

    @web.get("/api/live")
    async def api_live():
        try:
            vol.reload()
        except Exception:
            pass
        p = Path("/outputs/live.json")
        if not p.exists():
            return JSONResponse(
                {
                    "phase": "waiting_for_gpu_worker",
                    "step": 0,
                    "max_steps": 24,
                    "finished": False,
                    "headline": "Dashboard online. Waiting for the multi GPU trainer container to write Step 1.",
                    "plain_lesson": "As soon as the 2x A100 80GB job boots, live 8 rollout telemetry and Blender 4.2 renders stream here automatically.",
                    "narrative_feed": [],
                }
            )
        try:
            return JSONResponse(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            return JSONResponse({"phase": "updating", "step": 0, "max_steps": 24})

    @web.get("/api/report.txt", response_class=PlainTextResponse)
    async def api_report():
        try:
            vol.reload()
        except Exception:
            pass
        rp = Path("/outputs/live_report.md")
        if not rp.exists():
            return "Live plain English report will appear here as soon as the GPU run starts.\n"
        return rp.read_text(encoding="utf-8")

    return web
