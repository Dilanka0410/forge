import json
import os
import re
import subprocess
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route

from forge.context import indexer as indexer_mod
from forge.orchestrator import subagents as subagents_mod
from forge.orchestrator.loop import AgentLoop, EscInterruptMonitor
from forge.orchestrator.router import BudgetExceededError, ModelRouter
from forge.policy import plan_mode as plan_mode_mod
from forge.policy.permissions import PermissionMode
from forge.sandbox import guard as guard_mod
from forge.sandbox import worktrees as worktrees_mod
from forge.state import checkpoints as checkpoints_mod
from forge.state import telemetry as telemetry_mod
from forge.state.session import load_last_session, save_session
from forge.state.telemetry import OTEL_SPANS_FILE, TELEMETRY_FILE, emit_telemetry
from forge.tools import shell_tool as shell_mod
from forge.tools import web_and_todo_tools as todo_mod
from forge.tools.registry import permission_engine

DEFAULT_MODELS = [
    "openai/gpt-4o-mini",
    "groq/llama-3.3-70b-versatile",
]

FLOW_STAGES = ("begin_turn", "route_next", "execute_step", "loop_or_exit", "finish")

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>FORGE Web Control Center &amp; Live Dashboard</title>
<style>
  :root {
    --bg: #0b0f17;
    --panel: #121823;
    --panel-alt: #161e2c;
    --border: #263244;
    --text: #e6edf3;
    --muted: #8b98a9;
    --blue: #58a6ff;
    --green: #3fb950;
    --amber: #d29922;
    --red: #f85149;
    --purple: #a371f7;
    --cyan: #39c5cf;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
    --sans: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    font-size: 13px;
    line-height: 1.45;
  }
  .topbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 12px 20px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    position: sticky;
    top: 0;
    z-index: 20;
  }
  .brand { display: flex; align-items: center; gap: 10px; }
  .brand-mark {
    width: 28px; height: 28px; border-radius: 6px;
    background: linear-gradient(135deg, var(--blue), var(--purple));
    display: grid; place-items: center; font-weight: 800; color: #fff; font-size: 14px;
  }
  .brand h1 { margin: 0; font-size: 15px; font-weight: 700; letter-spacing: 0.3px; }
  .brand .sub { font-size: 11px; color: var(--muted); }
  .top-badges { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  .pill {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 4px 10px; border-radius: 999px; font-size: 11px; font-weight: 600;
    border: 1px solid var(--border); background: var(--panel-alt); color: var(--text);
  }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--muted); }
  .dot.idle { background: var(--green); }
  .dot.running { background: var(--amber); animation: pulse 1s infinite; }
  .dot.error { background: var(--red); }
  @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.35; } }
  .container { max-width: 1560px; margin: 0 auto; padding: 16px 20px 32px; }
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 12px;
    margin-bottom: 16px;
  }
  .kpi-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 14px;
  }
  .kpi-label { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.5px; }
  .kpi-val { font-size: 20px; font-weight: 700; margin-top: 4px; color: var(--text); font-family: var(--mono); }
  .kpi-sub { font-size: 11px; color: var(--muted); margin-top: 4px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .bar-wrap { height: 5px; background: #1e293b; border-radius: 99px; margin-top: 6px; overflow: hidden; }
  .bar-fill { height: 100%; background: var(--green); width: 0%; transition: width 0.25s ease; }
  .main-grid {
    display: grid;
    grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr);
    gap: 16px;
    align-items: start;
  }
  @media (max-width: 1080px) { .main-grid { grid-template-columns: 1fr; } }
  .col { display: flex; flex-direction: column; gap: 16px; }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
  }
  .card-head {
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    padding: 10px 14px;
    background: var(--panel-alt);
    border-bottom: 1px solid var(--border);
  }
  .card-title { font-size: 13px; font-weight: 600; display: flex; align-items: center; gap: 8px; }
  .card-body { padding: 14px; }
  .row { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
  .field { display: flex; flex-direction: column; gap: 4px; flex: 1; min-width: 180px; }
  label { font-size: 11px; color: var(--muted); font-weight: 600; }
  input[type="text"], select, textarea {
    width: 100%;
    background: #090d14;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 8px 10px;
    font-family: var(--mono);
    font-size: 12px;
    outline: none;
  }
  input[type="text"]:focus, select:focus, textarea:focus { border-color: var(--blue); }
  textarea { resize: vertical; min-height: 76px; font-family: var(--sans); font-size: 13px; }
  .btn {
    border: 1px solid var(--border);
    background: var(--panel-alt);
    color: var(--text);
    padding: 7px 13px;
    border-radius: 6px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    display: inline-flex; align-items: center; gap: 6px;
  }
  .btn:hover:not(:disabled) { border-color: var(--blue); }
  .btn:disabled { opacity: 0.45; cursor: not-allowed; }
  .btn-primary { background: #1f6feb; border-color: #388bfd; color: #fff; }
  .btn-danger { background: #b62324; border-color: #f85149; color: #fff; }
  .btn-success { background: #238636; border-color: #3fb950; color: #fff; }
  .btn-warn { background: #9e6a03; border-color: #d29922; color: #fff; }
  .btn-sm { padding: 4px 9px; font-size: 11px; }
  .stepper {
    display: flex; flex-wrap: wrap; gap: 6px; margin: 12px 0;
    padding: 8px 10px; background: #090d14; border: 1px solid var(--border); border-radius: 6px;
  }
  .stage-pill {
    padding: 3px 9px; border-radius: 4px; font-family: var(--mono); font-size: 11px;
    border: 1px solid var(--border); color: var(--muted); background: var(--panel);
  }
  .stage-pill.active { border-color: var(--amber); color: var(--amber); background: rgba(210,153,34,0.12); }
  .stage-pill.done { border-color: var(--green); color: var(--green); background: rgba(63,185,80,0.12); }
  .feed {
    background: #090d14;
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 10px;
    max-height: 280px;
    overflow-y: auto;
    font-family: var(--mono);
    font-size: 11.5px;
  }
  .feed-item { padding: 5px 0; border-bottom: 1px solid #18202c; }
  .feed-item:last-child { border-bottom: none; }
  .badge {
    display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: 10px;
    font-weight: 700; font-family: var(--mono); text-transform: uppercase;
  }
  .b-blue { background: rgba(88,166,255,0.15); color: var(--blue); }
  .b-green { background: rgba(63,185,80,0.15); color: var(--green); }
  .b-amber { background: rgba(210,153,34,0.15); color: var(--amber); }
  .b-red { background: rgba(248,81,73,0.15); color: var(--red); }
  .b-purple { background: rgba(163,113,247,0.15); color: var(--purple); }
  .b-muted { background: rgba(139,152,169,0.15); color: var(--muted); }
  .output-box {
    margin-top: 10px;
    background: #090d14;
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 10px;
    font-family: var(--mono);
    font-size: 12px;
    white-space: pre-wrap;
    max-height: 200px;
    overflow-y: auto;
  }
  .subagents-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
    gap: 10px;
  }
  .agent-card {
    background: #090d14;
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 10px;
  }
  .agent-name { font-weight: 700; color: var(--blue); font-family: var(--mono); font-size: 12px; }
  .agent-role { font-size: 11px; color: var(--muted); margin: 2px 0 6px; }
  .tool-chips { display: flex; flex-wrap: wrap; gap: 4px; }
  .chip {
    font-size: 10px; font-family: var(--mono); padding: 1px 5px;
    border-radius: 3px; background: var(--panel-alt); border: 1px solid var(--border); color: var(--cyan);
  }
  .list-item {
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    padding: 7px 9px; border-radius: 6px; background: #090d14;
    border: 1px solid var(--border); margin-bottom: 6px;
  }
  .list-item:last-child { margin-bottom: 0; }
  .muted { color: var(--muted); }
  .mono { font-family: var(--mono); }
  .toast {
    position: fixed; bottom: 16px; right: 16px; z-index: 50;
    background: var(--panel-alt); border: 1px solid var(--blue); border-radius: 8px;
    padding: 10px 14px; font-size: 12px; display: none; max-width: 380px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.45);
  }
</style>
</head>
<body>
  <header class="topbar">
    <div class="brand">
      <div class="brand-mark">F</div>
      <div>
        <h1>FORGE Web Control Center</h1>
        <div class="sub">8-Layer Autonomous Engineering Orchestrator &amp; Live Observability</div>
      </div>
    </div>
    <div class="top-badges">
      <span class="pill"><span id="runner-dot" class="dot idle"></span><span id="runner-state">IDLE</span></span>
      <span class="pill">Mode: <strong id="hdr-mode" class="mono">ask</strong></span>
      <span class="pill">Turns: <strong id="turns" class="mono">0</strong></span>
      <span class="pill">Tokens: <strong id="tokens" class="mono">0</strong></span>
      <span class="pill">Cost: <strong id="cost" class="mono">$0.00000</strong></span>
      <button class="btn btn-sm" onclick="refreshAll()">Refresh</button>
    </div>
  </header>

  <main class="container">
    <!-- KPI Strip -->
    <section class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Active Model &amp; Failover</div>
        <div id="kpi-model" class="kpi-val" style="font-size:14px;">openai/gpt-4o-mini</div>
        <div id="kpi-failover" class="kpi-sub">Failover: standby (0)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Session Cost vs Budget</div>
        <div id="kpi-cost" class="kpi-val">$0.00000</div>
        <div class="bar-wrap"><div id="budget-bar" class="bar-fill"></div></div>
        <div id="kpi-budget" class="kpi-sub">Cap: $0.60 | 0.0%</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Tokens &amp; Prompt Cache</div>
        <div id="kpi-tokens" class="kpi-val">0</div>
        <div id="kpi-cache" class="kpi-sub">Cache Hit Rate: 0.0%</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">100k-LOC Symbol Index</div>
        <div id="kpi-index" class="kpi-val">0 syms</div>
        <div id="kpi-index-sub" class="kpi-sub">0 files indexed</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">OTel Spans &amp; Telemetry</div>
        <div id="spans" class="kpi-val">0</div>
        <div id="kpi-otel-sub" class="kpi-sub">0 OTel trace spans</div>
      </div>
    </section>

    <section class="main-grid">
      <!-- Left Column -->
      <div class="col">
        <!-- Interactive Agent Task Console -->
        <div class="card">
          <div class="card-head">
            <div class="card-title">Interactive Agent Task Console</div>
            <span class="muted mono" style="font-size:11px;">Esc to Interrupt</span>
          </div>
          <div class="card-body">
            <div class="row" style="margin-bottom:10px;">
              <div class="field" style="flex:2;">
                <label for="ws-input">Target Workspace Path</label>
                <input id="ws-input" type="text" placeholder="D:\forge" />
              </div>
              <div class="field" style="flex:1; min-width:150px;">
                <label for="mode-select">Permission Mode</label>
                <select id="mode-select" onchange="changeMode(this.value)">
                  <option value="ask">ask</option>
                  <option value="accept-edits">accept-edits</option>
                  <option value="plan">plan</option>
                  <option value="bypass">bypass (container only)</option>
                </select>
              </div>
            </div>
            <div class="field" style="margin-bottom:10px;">
              <label for="prompt-input">Engineering Task Prompt</label>
              <textarea id="prompt-input" placeholder="Describe an engineering task, e.g. Inspect src/forge/orchestrator/loop.py and summarize turn flow..."></textarea>
            </div>
            <div class="row">
              <button id="run-btn" class="btn btn-primary" onclick="runTask()">Run Task</button>
              <button id="esc-btn" class="btn btn-danger" onclick="interruptTask()">Interrupt (Esc)</button>
              <span id="run-status-msg" class="muted mono" style="font-size:11px;">Ready</span>
            </div>

            <!-- AgentTurnFlow Stage Stepper -->
            <div id="flow-stepper" class="stepper">
              <span class="stage-pill" data-stage="begin_turn">begin_turn</span>
              <span class="muted">-&gt;</span>
              <span class="stage-pill" data-stage="route_next">route_next</span>
              <span class="muted">-&gt;</span>
              <span class="stage-pill" data-stage="execute_step">execute_step</span>
              <span class="muted">-&gt;</span>
              <span class="stage-pill" data-stage="loop_or_exit">loop_or_exit</span>
              <span class="muted">-&gt;</span>
              <span class="stage-pill" data-stage="finish">finish</span>
            </div>

            <label>Live Activity &amp; Tool Feed</label>
            <div id="activity-feed" class="feed" style="margin-top:4px;">No active events yet.</div>

            <label style="display:block; margin-top:10px;">Assistant Output</label>
            <div id="assistant-output" class="output-box">(awaiting task execution)</div>
          </div>
        </div>

        <!-- OpenTelemetry Span Timeline -->
        <div class="card">
          <div class="card-head">
            <div class="card-title">Model Router &amp; OpenTelemetry Span Timeline</div>
            <span id="otel-count-badge" class="badge b-blue">0 spans</span>
          </div>
          <div class="card-body">
            <pre id="timeline" class="feed" style="margin:0; max-height:300px;">Loading telemetry...</pre>
          </div>
        </div>
      </div>

      <!-- Right Column -->
      <div class="col">
        <!-- Plan Approval & Live To-Do Board -->
        <div class="card">
          <div class="card-head">
            <div class="card-title">Plan Approval &amp; Live To-Do Board</div>
            <span id="plan-status-badge" class="badge b-muted">none</span>
          </div>
          <div class="card-body">
            <div id="plan-card" style="margin-bottom:12px;">
              <div class="muted">No pending plan in <code>.forge/current_plan.md</code>. Switch to <code>plan</code> mode or submit a plan to review here.</div>
            </div>
            <div id="plan-edit-box" style="display:none; margin-bottom:12px;">
              <label for="plan-edit-steps">Edit Steps (one per line)</label>
              <textarea id="plan-edit-steps" style="min-height:80px; margin-top:4px;"></textarea>
              <div class="row" style="margin-top:8px;">
                <button class="btn btn-success btn-sm" onclick="submitPlanEdit()">Save &amp; Approve</button>
                <button class="btn btn-sm" onclick="togglePlanEdit(false)">Cancel</button>
              </div>
            </div>
            <label>Live To-Do Checklist (<code>.forge/todos.json</code>)</label>
            <div id="todo-list" style="margin-top:6px;">
              <div class="muted">No todos recorded.</div>
            </div>
          </div>
        </div>

        <!-- 6-Subagent & Parallel Worktree Monitor -->
        <div class="card">
          <div class="card-head">
            <div class="card-title">6-Subagent &amp; Parallel Worktree Monitor</div>
            <span id="worktree-badge" class="badge b-purple">0 worktrees</span>
          </div>
          <div class="card-body">
            <div id="subagents-grid" class="subagents-grid"></div>
            <div style="margin-top:12px;">
              <label>Active Git Worktrees</label>
              <div id="worktrees-list" style="margin-top:6px;"></div>
            </div>
          </div>
        </div>

        <!-- Security Audit & Checkpoint Rewind Panel -->
        <div class="card">
          <div class="card-head">
            <div class="card-title">Security Audit &amp; Turn Checkpoints</div>
            <button class="btn btn-warn btn-sm" onclick="rewindTurn(null)">Rewind Turn (/rewind)</button>
          </div>
          <div class="card-body">
            <label>Recent Security &amp; Policy Blocks</label>
            <div id="security-list" class="feed" style="margin:6px 0 12px; max-height:150px;">No security blocks detected.</div>
            <label>Turn Checkpoints (<code>/rewind</code>)</label>
            <div id="checkpoints-list" style="margin-top:6px;">No turn checkpoints yet.</div>
          </div>
        </div>
      </div>
    </section>
  </main>

  <div id="toast" class="toast"></div>

  <script>
    let isEditingPlan = false;
    let lastPlanData = null;

    function esc(str) {
      return String(str ?? '').replace(/[&<>"']/g, c => ({
        '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
      }[c]));
    }

    function showToast(msg, isErr = false) {
      const el = document.getElementById('toast');
      el.textContent = msg;
      el.style.borderColor = isErr ? 'var(--red)' : 'var(--blue)';
      el.style.display = 'block';
      clearTimeout(window.__toastTimer);
      window.__toastTimer = setTimeout(() => { el.style.display = 'none'; }, 3500);
    }

    async function apiJson(url, opts = {}) {
      const res = await fetch(url, {
        headers: { 'Content-Type': 'application/json', ...(opts.headers || {}) },
        ...opts,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || ('HTTP ' + res.status));
      return data;
    }

    function renderStepper(activeStage, stagesSeen) {
      const order = ['begin_turn', 'route_next', 'execute_step', 'loop_or_exit', 'finish'];
      const seenSet = new Set((stagesSeen || []).map(s => s.stage));
      const activeIdx = order.indexOf(activeStage);
      document.querySelectorAll('#flow-stepper .stage-pill').forEach(el => {
        const st = el.getAttribute('data-stage');
        const idx = order.indexOf(st);
        el.classList.remove('active', 'done');
        if (st === activeStage && activeStage !== 'idle') {
          el.classList.add(activeStage === 'finish' ? 'done' : 'active');
        } else if (seenSet.has(st) || (activeIdx > idx && idx >= 0)) {
          el.classList.add('done');
        }
      });
    }

    function renderPlan(plan) {
      lastPlanData = plan;
      const badge = document.getElementById('plan-status-badge');
      badge.textContent = plan.status || 'none';
      badge.className = 'badge ' + (
        plan.status === 'approved' ? 'b-green' :
        plan.status === 'rejected' ? 'b-red' :
        plan.status === 'pending' ? 'b-amber' : 'b-muted'
      );
      const card = document.getElementById('plan-card');
      if (!plan.exists) {
        card.innerHTML = '<div class="muted">No pending plan in <code>.forge/current_plan.md</code>.</div>';
        return;
      }
      const stepsHtml = (plan.steps || []).map((s, i) =>
        `<div class="list-item"><span class="mono">${i + 1}. ${esc(s)}</span></div>`
      ).join('');
      card.innerHTML = `
        <div style="font-weight:700; margin-bottom:6px; color:var(--amber);">${esc(plan.title || 'Execution Plan')}</div>
        ${stepsHtml || '<div class="muted">No steps listed.</div>'}
        <div class="row" style="margin-top:8px;">
          <button class="btn btn-success btn-sm" onclick="planAction('approve')">Approve</button>
          <button class="btn btn-warn btn-sm" onclick="togglePlanEdit(true)">Edit</button>
          <button class="btn btn-danger btn-sm" onclick="planAction('reject')">Reject</button>
        </div>
      `;
    }

    function togglePlanEdit(show) {
      isEditingPlan = show;
      const box = document.getElementById('plan-edit-box');
      box.style.display = show ? 'block' : 'none';
      if (show && lastPlanData) {
        document.getElementById('plan-edit-steps').value = (lastPlanData.steps || []).join('\\n');
      }
    }

    async function submitPlanEdit() {
      const raw = document.getElementById('plan-edit-steps').value;
      const steps = raw.split(/\\r?\\n/).map(s => s.trim()).filter(Boolean);
      if (!steps.length) return showToast('Enter at least one step.', true);
      try {
        const res = await apiJson('/api/plan/action', {
          method: 'POST',
          body: JSON.stringify({ action: 'edit', steps, title: lastPlanData?.title || 'Revised Plan', approve: true }),
        });
        togglePlanEdit(false);
        showToast('Plan updated & ' + res.status + ' (mode: ' + res.mode + ')');
        refreshAll();
      } catch (e) { showToast(e.message, true); }
    }

    async function planAction(action) {
      try {
        const res = await apiJson('/api/plan/action', {
          method: 'POST',
          body: JSON.stringify({ action }),
        });
        showToast('Plan ' + res.status + ' (mode: ' + res.mode + ')');
        refreshAll();
      } catch (e) { showToast(e.message, true); }
    }

    async function changeMode(mode) {
      try {
        const res = await apiJson('/api/mode', { method: 'POST', body: JSON.stringify({ mode }) });
        showToast('Permission mode set to ' + res.mode);
        refreshAll();
      } catch (e) {
        showToast(e.message, true);
        refreshAll();
      }
    }

    async function runTask() {
      const prompt = document.getElementById('prompt-input').value.trim();
      const workspace = document.getElementById('ws-input').value.trim();
      const mode = document.getElementById('mode-select').value;
      if (!prompt) return showToast('Please enter a task prompt.', true);
      try {
        const res = await apiJson('/api/run', {
          method: 'POST',
          body: JSON.stringify({ prompt, workspace: workspace || null, permission_mode: mode }),
        });
        showToast('Started turn (' + res.run_id + ')');
        refreshAll();
      } catch (e) { showToast(e.message, true); }
    }

    async function interruptTask() {
      try {
        const res = await apiJson('/api/interrupt', { method: 'POST', body: '{}' });
        showToast(res.message || 'Esc interrupt signal sent.');
        refreshAll();
      } catch (e) { showToast(e.message, true); }
    }

    async function rewindTurn(turn) {
      try {
        const res = await apiJson('/api/rewind', {
          method: 'POST',
          body: JSON.stringify(turn !== null ? { turn } : {}),
        });
        showToast(res.message || 'Rewind complete.');
        refreshAll();
      } catch (e) { showToast(e.message, true); }
    }

    async function refreshAll() {
      try {
        const [status, subData] = await Promise.all([
          apiJson('/api/status'),
          apiJson('/api/subagents'),
        ]);

        // Topbar & KPIs
        const dot = document.getElementById('runner-dot');
        dot.className = 'dot ' + (status.running ? 'running' : (status.last_error ? 'error' : 'idle'));
        document.getElementById('runner-state').textContent = status.running ? 'RUNNING' : (status.last_error ? 'ERROR' : 'IDLE');
        document.getElementById('hdr-mode').textContent = status.permission_mode;

        const wsInput = document.getElementById('ws-input');
        if (!wsInput.value && document.activeElement !== wsInput) wsInput.value = status.workspace || '';
        const modeSel = document.getElementById('mode-select');
        if (document.activeElement !== modeSel) modeSel.value = status.permission_mode;

        document.getElementById('turns').textContent = status.turn_count;
        document.getElementById('tokens').textContent = status.total_tokens;
        document.getElementById('cost').textContent = '$' + Number(status.total_cost_usd).toFixed(5);

        const rt = status.router || {};
        document.getElementById('kpi-model').textContent = rt.active_model || 'openai/gpt-4o-mini';
        document.getElementById('kpi-failover').textContent =
          `Failover: ${rt.failover_status?.status || 'standby'} (${rt.failover_status?.failover_count || 0})`;
        document.getElementById('kpi-cost').textContent = '$' + Number(status.total_cost_usd).toFixed(5);
        const cap = Number(rt.budget_cap_usd || 0.60);
        const pct = Math.min(100, (Number(status.total_cost_usd) / Math.max(0.0001, cap)) * 100);
        const bar = document.getElementById('budget-bar');
        bar.style.width = pct.toFixed(1) + '%';
        bar.style.background = pct >= 85 ? 'var(--red)' : (pct >= 60 ? 'var(--amber)' : 'var(--green)');
        document.getElementById('kpi-budget').textContent = `Cap: $${cap.toFixed(2)} | ${pct.toFixed(1)}%`;

        document.getElementById('kpi-tokens').textContent = status.total_tokens;
        document.getElementById('kpi-cache').textContent =
          `Cache Hit Rate: ${(Number(rt.cache_hit_rate || 0) * 100).toFixed(1)}%`;

        const idx = status.symbol_index || {};
        document.getElementById('kpi-index').textContent = `${idx.symbols_count || 0} syms`;
        document.getElementById('kpi-index-sub').textContent =
          `${idx.files_count || 0} files (${idx.indexed ? 'ready' : 'unindexed'})`;

        const events = status.events || [];
        const otelSpans = status.otel_spans || [];
        document.getElementById('spans').textContent = events.length;
        document.getElementById('kpi-otel-sub').textContent = `${otelSpans.length} OTel trace spans`;
        document.getElementById('otel-count-badge').textContent = `${events.length} events / ${otelSpans.length} spans`;

        // Console state
        document.getElementById('run-btn').disabled = !!status.running;
        document.getElementById('run-status-msg').textContent = status.running
          ? `Running (${status.flow_stage})...`
          : (status.last_error ? `Error: ${status.last_error}` : 'Ready');
        renderStepper(status.flow_stage, status.flow_stages_seen);

        const feedEl = document.getElementById('activity-feed');
        const act = status.activity || [];
        feedEl.innerHTML = act.length ? act.slice(-40).reverse().map(ev => {
          const bCls = ev.type === 'tool_call' ? 'b-blue' : (ev.type === 'tool_result' ? 'b-green' : (ev.type === 'error' ? 'b-red' : 'b-purple'));
          return `<div class="feed-item"><span class="badge ${bCls}">${esc(ev.type)}</span> <span class="muted">${esc((ev.timestamp || '').slice(11, 19))}</span> ${ev.tool ? '<strong>' + esc(ev.tool) + '</strong> ' : ''}${esc(ev.detail || '')}</div>`;
        }).join('') : '<div class="muted">No active events yet.</div>';

        const outEl = document.getElementById('assistant-output');
        outEl.textContent = status.final_output || status.assistant_stream || (status.last_error ? 'Error: ' + status.last_error : '(awaiting task execution)');

        // Telemetry timeline
        const combined = otelSpans.length ? otelSpans.slice(-20).reverse() : events.slice(-25).reverse();
        document.getElementById('timeline').textContent = JSON.stringify(combined, null, 2);

        // Plan & Todos
        if (!isEditingPlan) renderPlan(status.plan || { exists: false, status: 'none', steps: [] });
        const todos = status.todos || [];
        document.getElementById('todo-list').innerHTML = todos.length ? todos.map(t => {
          const b = t.status === 'completed' ? 'b-green' : (t.status === 'in_progress' ? 'b-amber' : 'b-muted');
          return `<div class="list-item"><span>${esc(t.content)}</span><span class="badge ${b}">${esc(t.status)}</span></div>`;
        }).join('') : '<div class="muted">No todos recorded.</div>';

        // Subagents & Worktrees
        const agents = subData.subagents || [];
        document.getElementById('subagents-grid').innerHTML = agents.map(a => `
          <div class="agent-card">
            <div class="agent-name">@${esc(a.name)}</div>
            <div class="agent-role">${esc(a.role)}</div>
            <div class="tool-chips">${(a.tools || []).map(t => `<span class="chip">${esc(t)}</span>`).join('')}</div>
            <div class="muted mono" style="font-size:10px; margin-top:6px;">${esc(a.model)} | runs: ${a.runs || 0}</div>
          </div>
        `).join('');

        const wts = subData.worktrees || [];
        document.getElementById('worktree-badge').textContent = `${wts.length} worktree(s)`;
        document.getElementById('worktrees-list').innerHTML = wts.length ? wts.map(w =>
          `<div class="list-item"><span class="mono">${esc(w.path)}</span><span class="badge b-blue">${esc(w.branch || 'detached')}</span></div>`
        ).join('') : '<div class="muted">No active git worktrees detected.</div>';

        // Security Audit & Checkpoints
        const sec = status.security_events || [];
        document.getElementById('security-list').innerHTML = sec.length ? sec.slice(-20).reverse().map(s =>
          `<div class="feed-item"><span class="badge b-red">${esc(s.category || 'blocked')}</span> ${esc(s.message)}</div>`
        ).join('') : '<div class="muted">No security blocks detected.</div>';

        const cps = status.checkpoints || [];
        document.getElementById('checkpoints-list').innerHTML = cps.length ? cps.slice(-8).reverse().map(c =>
          `<div class="list-item">
            <div><strong class="mono">Turn ${esc(c.turn)}</strong> <span class="muted">(${esc(c.message_count)} msgs)</span><div class="muted" style="font-size:11px;">${esc(c.prompt_preview || '')}</div></div>
            <button class="btn btn-sm" onclick="rewindTurn(${Number(c.turn)})">Rewind</button>
          </div>`
        ).join('') : '<div class="muted">No turn checkpoints recorded.</div>';
      } catch (e) {
        console.error(e);
      }
    }

    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') interruptTask();
    });

    refreshAll();
    setInterval(refreshAll, 1500);
  </script>
</body>
</html>
"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_jsonl_tail(path: Path, limit: int = 100) -> list[dict]:
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()[-limit:]
    out = []
    for ln in lines:
        try:
            out.append(json.loads(ln))
        except Exception:
            continue
    return out


def _read_json_safe(path: Path, default):
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _plan_state_path() -> Path:
    return plan_mode_mod.PLAN_FILE.parent / "plan_state.json"


def _write_plan_state(state: dict) -> None:
    p = _plan_state_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def _get_plan_state() -> dict:
    plan_file = plan_mode_mod.PLAN_FILE
    state_file = _plan_state_path()
    saved_state = _read_json_safe(state_file, {})
    if not isinstance(saved_state, dict):
        saved_state = {}

    if not plan_file.is_file():
        return {
            "exists": False,
            "title": "",
            "steps": [],
            "status": saved_state.get("status", "none"),
            "markdown": "",
            "updated_at": saved_state.get("updated_at"),
        }

    raw_md = plan_file.read_text(encoding="utf-8", errors="replace")
    title = "Proposed Plan"
    steps: list[str] = []
    for line in raw_md.splitlines():
        stripped = line.strip()
        if stripped.startswith("# Plan:"):
            title = stripped[len("# Plan:") :].strip() or title
        elif stripped.startswith("# "):
            title = stripped[2:].strip() or title
        else:
            m = re.match(r"^\d+\.\s+(.+)$", stripped)
            if m:
                steps.append(m.group(1).strip())

    status = saved_state.get("status")
    if status not in ("pending", "approved", "rejected"):
        status = "pending"

    return {
        "exists": True,
        "title": title,
        "steps": steps,
        "status": status,
        "markdown": raw_md,
        "updated_at": saved_state.get("updated_at"),
    }


def _get_symbol_index_status() -> dict:
    ws = guard_mod.WORKSPACE_ROOT
    idx_path = ws / ".forge" / "symbol_index.json"
    files_map: dict = {}
    size_kb = 0.0
    indexed = False

    if idx_path.is_file():
        indexed = True
        try:
            st = idx_path.stat()
            size_kb = round(st.st_size / 1024.0, 2)
            if st.st_size <= 25 * 1024 * 1024:
                data = _read_json_safe(idx_path, {})
                if isinstance(data, dict):
                    files_map = data.get("files", {}) or {}
        except Exception:
            pass
    elif getattr(indexer_mod._INDEX, "data", None):
        files_map = indexer_mod._INDEX.data.get("files", {}) or {}
        indexed = bool(files_map)

    symbols_count = sum(len(info.get("defs", [])) for info in files_map.values() if isinstance(info, dict))
    return {
        "indexed": indexed,
        "files_count": len(files_map),
        "symbols_count": symbols_count,
        "index_file": str(idx_path),
        "size_kb": size_kb,
    }


def _get_checkpoints_snapshot() -> tuple[list[dict], int]:
    turns = checkpoints_mod._load_json(checkpoints_mod.TURN_ARCHIVE_FILE)
    file_cps = checkpoints_mod._load_json(checkpoints_mod.CHECKPOINT_FILE)
    file_cp_count = len(file_cps)

    summaries: list[dict] = []
    for t in turns:
        if not isinstance(t, dict):
            continue
        msgs = t.get("messages", [])
        prompt_preview = ""
        if isinstance(msgs, list):
            for m in reversed(msgs):
                if isinstance(m, dict) and m.get("role") == "user":
                    prompt_preview = guard_mod.redact_secrets(str(m.get("content", "")))[:120]
                    break
        summaries.append(
            {
                "turn": t.get("turn"),
                "timestamp": t.get("timestamp"),
                "file_checkpoint_index": t.get("file_checkpoint_index", 0),
                "message_count": len(msgs) if isinstance(msgs, list) else 0,
                "prompt_preview": prompt_preview,
            }
        )
    return summaries, file_cp_count


def _classify_security_message(text: str) -> str | None:
    low = text.lower()
    if "egress blocked" in low or "egress_blocked" in low or "redirect blocked" in low:
        return "ssrf_egress_block"
    if "outside a container" in low or "bypass" in low and "refused" in low:
        return "bypass_refused"
    if "hook blocked" in low or "hook_blocked" in low or "blocked by userpromptsubmit" in low:
        return "hook_block"
    if any(tok in low for tok in (".env", "id_rsa", "secret", "credentials.json", "outside the project workspace")):
        if "blocked" in low or "restricted" in low or "denied" in low:
            return "secret_block"
    if any(tok in low for tok in ("shell-ast", "destructive", "denied by policy", "permission_denied", "sandbox blocked")):
        return "shell_ast_block"
    if "blocked:" in low or "permission denied" in low:
        return "permission_block"
    return None


def _collect_security_events(runtime_events: list[dict], telemetry_events: list[dict]) -> list[dict]:
    collected: list[dict] = list(runtime_events)
    seen = {(e.get("timestamp"), e.get("message")) for e in collected}

    transcript_events = _read_jsonl_tail(telemetry_mod.TRANSCRIPT_FILE, limit=120)
    for item in [*telemetry_events, *transcript_events]:
        if not isinstance(item, dict):
            continue
        blob = json.dumps(item, default=str)
        cat = _classify_security_message(blob)
        if cat is None and item.get("span") == "security_block":
            cat = str(item.get("category", "permission_block"))
        if cat:
            msg = item.get("message") or item.get("result_preview") or item.get("error") or blob[:220]
            ts = item.get("timestamp", "")
            key = (ts, msg)
            if key not in seen:
                seen.add(key)
                collected.append({"timestamp": ts, "category": cat, "message": guard_mod.redact_secrets(str(msg))[:240]})
    return collected[-50:]


def _get_worktrees_status() -> tuple[bool, list[dict]]:
    ws = guard_mod.WORKSPACE_ROOT
    worktrees: list[dict] = []
    git_available = False
    try:
        proc = subprocess.run(
            ["git", "worktree", "list", "--porcelain"],
            cwd=str(ws),
            capture_output=True,
            text=True,
            timeout=2,
        )
        if proc.returncode == 0:
            git_available = True
            current: dict = {}
            for line in proc.stdout.splitlines():
                if not line.strip():
                    if current:
                        worktrees.append(current)
                        current = {}
                    continue
                if line.startswith("worktree "):
                    current["path"] = line[len("worktree ") :].strip()
                elif line.startswith("HEAD "):
                    current["head"] = line[len("HEAD ") :].strip()[:10]
                elif line.startswith("branch "):
                    current["branch"] = line[len("branch ") :].replace("refs/heads/", "").strip()
                elif line.strip() == "detached":
                    current["branch"] = "detached"
            if current:
                worktrees.append(current)
    except Exception:
        pass

    wt_base = worktrees_mod.WORKTREE_BASE
    if wt_base.is_dir():
        known = {w.get("path") for w in worktrees}
        for child in sorted(wt_base.iterdir()):
            if child.is_dir() and str(child) not in known:
                worktrees.append({"path": str(child), "branch": child.name, "head": "forge-wt"})
    return git_available, worktrees


def get_subagents_and_worktrees() -> dict:
    configs = subagents_mod.load_agent_configs()
    events = _read_jsonl_tail(TELEMETRY_FILE, limit=200)
    run_counts: dict[str, int] = {}
    for ev in events:
        if ev.get("span") == "subagent" and ev.get("role"):
            r = str(ev["role"]).lower()
            run_counts[r] = run_counts.get(r, 0) + 1
        elif ev.get("span") == "tool_call" and ev.get("tool") == "Delegate":
            run_counts["delegate"] = run_counts.get("delegate", 0) + 1

    subagents = []
    for name, cfg in configs.items():
        subagents.append(
            {
                "name": cfg.get("name", name),
                "role": cfg.get("role", name),
                "model": cfg.get("model", DEFAULT_MODELS[0]),
                "tools": cfg.get("tools", []),
                "prompt": cfg.get("prompt", ""),
                "runs": run_counts.get(name.lower(), 0),
            }
        )

    git_available, worktrees = _get_worktrees_status()
    return {
        "count": len(subagents),
        "subagents": subagents,
        "git_available": git_available,
        "worktrees": worktrees,
    }


def get_dashboard_state() -> dict:
    sess = load_last_session() or {}
    events = _read_jsonl_tail(TELEMETRY_FILE, limit=100)
    otel_spans = _read_jsonl_tail(OTEL_SPANS_FILE, limit=100)
    return {
        "turn_count": sess.get("turn_count", 0),
        "total_tokens": sess.get("total_tokens", 0),
        "total_cost_usd": sess.get("total_cost_usd", 0.0),
        "permission_mode": sess.get("permission_mode", "ask"),
        "events": events,
        "otel_spans": otel_spans,
    }


class DashboardRuntime:
    """Thread-safe controller backing the FORGE Web Control Center."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.workspace: str = str(guard_mod.WORKSPACE_ROOT)
        self.router: ModelRouter | None = None
        self.agent: AgentLoop | None = None
        self.running: bool = False
        self.run_id: str | None = None
        self.current_prompt: str = ""
        self.flow_stage: str = "idle"
        self.flow_stages_seen: list[dict] = []
        self.activity: list[dict] = []
        self.assistant_stream: str = ""
        self.final_output: str = ""
        self.last_error: str | None = None
        self.failover_info: dict = {"status": "standby", "failover_count": 0, "last_failover": None}
        self.security_events: list[dict] = []
        self._esc_monitor: EscInterruptMonitor | None = None
        self._worker: threading.Thread | None = None

    def _record_activity(self, ev_type: str, detail: str, tool: str | None = None, stage: str | None = None) -> None:
        with self._lock:
            self.activity.append(
                {
                    "id": uuid.uuid4().hex[:8],
                    "timestamp": _now_iso(),
                    "type": ev_type,
                    "stage": stage or self.flow_stage,
                    "tool": tool,
                    "detail": guard_mod.redact_secrets(detail)[:400],
                }
            )
            if len(self.activity) > 200:
                self.activity = self.activity[-200:]

    def _record_stage(self, stage: str) -> None:
        with self._lock:
            self.flow_stage = stage
            self.flow_stages_seen.append({"stage": stage, "timestamp": _now_iso()})

    def _record_security_event(self, category: str, message: str) -> None:
        clean = guard_mod.redact_secrets(message)[:240]
        with self._lock:
            self.security_events.append({"timestamp": _now_iso(), "category": category, "message": clean})
            if len(self.security_events) > 50:
                self.security_events = self.security_events[-50:]
        emit_telemetry("security_block", {"category": category, "message": clean}, telemetry_file=TELEMETRY_FILE)

    def _ensure_agent(self, workspace_changed: bool = False) -> AgentLoop:
        if self.router is None:
            self.router = ModelRouter(models=list(DEFAULT_MODELS), budget_cap_usd=0.60)
            sess = load_last_session()
            if sess:
                self.router.total_cost_usd = float(sess.get("total_cost_usd", 0.0) or 0.0)
                self.router.total_tokens = int(sess.get("total_tokens", 0) or 0)
        if self.agent is None or workspace_changed:
            self.agent = AgentLoop(router=self.router, auto_verify=True, on_event=self._on_agent_event)
            sess = load_last_session()
            if sess and isinstance(sess.get("messages"), list) and sess["messages"]:
                self.agent.messages = sess["messages"]
                self.agent.turn_count = int(sess.get("turn_count", 0) or 0)
        else:
            self.agent.on_event = self._on_agent_event
        return self.agent

    def _on_agent_event(self, event_type: str, payload: dict) -> None:
        with self._lock:
            if self._esc_monitor is not None and self._esc_monitor.interrupted.is_set() and self.agent is not None:
                self.agent.cancel_active_turn()

            if event_type == "assistant_delta":
                self._record_stage("execute_step")
                self.assistant_stream += str(payload.get("delta", ""))
            elif event_type == "tool_call":
                self._record_stage("execute_step")
                tool_name = str(payload.get("tool", ""))
                args_str = str(payload.get("arguments", ""))
                self._record_activity("tool_call", args_str, tool=tool_name, stage="execute_step")
            elif event_type == "tool_result":
                self._record_stage("loop_or_exit")
                tool_name = str(payload.get("tool", ""))
                preview = str(payload.get("result_preview", ""))
                self._record_activity("tool_result", preview, tool=tool_name, stage="loop_or_exit")
                cat = _classify_security_message(preview)
                if cat:
                    self._record_security_event(cat, f"{tool_name}: {preview}")
            elif event_type in ("compaction", "verification"):
                self._record_activity(event_type, json.dumps(payload, default=str))

    def set_mode(self, mode_str: str) -> str:
        mode = PermissionMode(mode_str)
        try:
            permission_engine.set_mode(mode)
        except PermissionError as e:
            self._record_security_event("bypass_refused", str(e))
            raise
        return permission_engine.mode.value

    def start_run(self, prompt: str, workspace: str | None = None, permission_mode: str | None = None) -> dict:
        clean_prompt = (prompt or "").strip()
        if not clean_prompt:
            raise ValueError("Prompt is required.")

        if permission_mode:
            self.set_mode(permission_mode)

        ws_changed = False
        if workspace:
            ws_path = Path(workspace).expanduser().resolve()
            if not ws_path.is_dir():
                raise ValueError(f"Workspace directory not found: {workspace}")
            ws_changed = str(ws_path) != self.workspace
            guard_mod.WORKSPACE_ROOT = ws_path
            shell_mod.WORKSPACE_ROOT = ws_path
            shell_mod._CURRENT_CWD = ws_path
            self.workspace = str(ws_path)

        with self._lock:
            if self.running:
                raise RuntimeError("A task is already running. Interrupt it with Esc before starting a new one.")

            self.running = True
            self.run_id = uuid.uuid4().hex[:8]
            self.current_prompt = clean_prompt
            self.assistant_stream = ""
            self.final_output = ""
            self.last_error = None
            self.flow_stages_seen = []
            self._record_stage("begin_turn")
            self._esc_monitor = EscInterruptMonitor()
            self._record_activity("stage", f"Started turn: {clean_prompt[:140]}", stage="begin_turn")
            run_id = self.run_id

        agent = self._ensure_agent(workspace_changed=ws_changed)

        def _worker() -> None:
            try:
                self._record_stage("route_next")
                with self._lock:
                    pre_interrupted = self._esc_monitor is not None and self._esc_monitor.interrupted.is_set()
                if pre_interrupted:
                    reply = "[Interrupted via Esc — files and shell left in consistent state]"
                else:
                    reply = agent.run_turn(clean_prompt)
                with self._lock:
                    self.final_output = str(reply)
                    self._record_stage("loop_or_exit")
                    self._record_stage("finish")
                    self._record_activity("assistant", self.final_output[:240], stage="finish")
            except BudgetExceededError as e:
                with self._lock:
                    self.last_error = str(e)
                    self._record_stage("finish")
                    self._record_activity("error", str(e), stage="finish")
            except PermissionError as e:
                self._record_security_event("permission_block", str(e))
                with self._lock:
                    self.last_error = str(e)
                    self._record_stage("finish")
                    self._record_activity("error", str(e), stage="finish")
            except Exception as e:
                with self._lock:
                    self.last_error = str(e)
                    self.failover_info["failover_count"] += 1
                    self.failover_info["last_failover"] = str(e)[:160]
                    self.failover_info["status"] = "degraded"
                    self._record_stage("finish")
                    self._record_activity("error", str(e), stage="finish")
            finally:
                with self._lock:
                    self.running = False
                    self._esc_monitor = None

        self._worker = threading.Thread(target=_worker, daemon=True)
        self._worker.start()
        return {
            "status": "started",
            "run_id": run_id,
            "workspace": self.workspace,
            "permission_mode": permission_engine.mode.value,
        }

    def interrupt(self) -> dict:
        with self._lock:
            was_running = self.running
            if self._esc_monitor is not None:
                self._esc_monitor.trigger()
            if self.agent is not None:
                self.agent.cancel_active_turn()
            if was_running:
                self._record_activity("interrupt", "Esc interrupt requested by user.", stage=self.flow_stage)
        emit_telemetry("interrupt", {"was_running": was_running}, telemetry_file=TELEMETRY_FILE)
        return {
            "status": "interrupted",
            "interrupted": True,
            "was_running": was_running,
            "message": "Esc interrupt triggered." if was_running else "No active run; interrupt armed/acknowledged.",
        }

    def handle_plan_action(self, action: str, steps: list[str] | None = None, title: str | None = None, approve: bool = True) -> dict:
        act = (action or "").strip().lower()
        if act not in ("approve", "reject", "edit"):
            raise ValueError("Invalid plan action. Expected 'approve', 'reject', or 'edit'.")

        current = _get_plan_state()
        plan_title = title or current.get("title") or "Execution Plan"
        plan_steps = steps if steps is not None else current.get("steps", [])
        plan_steps = [str(s).strip() for s in plan_steps if str(s).strip()]

        if act == "reject":
            _write_plan_state({"status": "rejected", "title": plan_title, "steps": plan_steps, "updated_at": _now_iso()})
            emit_telemetry("plan_action", {"action": "reject"}, telemetry_file=TELEMETRY_FILE)
            self._record_activity("plan", "Plan rejected by user.")
            return {"status": "rejected", "mode": permission_engine.mode.value, "steps": plan_steps}

        if act == "edit":
            if not plan_steps:
                raise ValueError("Edited plan must include at least one step.")
            plan_mode_mod.PLAN_FILE.parent.mkdir(parents=True, exist_ok=True)
            md_lines = [f"# Plan: {plan_title}", ""] + [f"{i}. {s}" for i, s in enumerate(plan_steps, start=1)]
            plan_mode_mod.PLAN_FILE.write_text("\n".join(md_lines), encoding="utf-8")
            if not approve:
                _write_plan_state({"status": "pending", "title": plan_title, "steps": plan_steps, "updated_at": _now_iso()})
                emit_telemetry("plan_action", {"action": "edit", "approved": False}, telemetry_file=TELEMETRY_FILE)
                return {"status": "pending", "edited": True, "mode": permission_engine.mode.value, "steps": plan_steps}

        # Approve (or edit + approve)
        todos = [{"id": str(i), "content": step, "status": "pending"} for i, step in enumerate(plan_steps, start=1)]
        if todos:
            todo_mod.todo_write(todos)
        if permission_engine.mode == PermissionMode.PLAN:
            permission_engine.set_mode(PermissionMode.ACCEPT_EDITS)
        _write_plan_state({"status": "approved", "title": plan_title, "steps": plan_steps, "updated_at": _now_iso()})
        emit_telemetry("plan_action", {"action": act, "steps": len(plan_steps)}, telemetry_file=TELEMETRY_FILE)
        self._record_activity("plan", f"Plan {act}d ({len(plan_steps)} steps).")
        return {
            "status": "approved",
            "edited": act == "edit",
            "mode": permission_engine.mode.value,
            "steps": plan_steps,
            "todos": todos,
        }

    def rewind(self, target_turn: int | None = None) -> dict:
        msg, restored = checkpoints_mod.rewind_last(target_turn=target_turn)
        with self._lock:
            if restored is not None and self.agent is not None:
                self.agent.messages = restored
            if restored is not None:
                sess = load_last_session() or {}
                new_turn = target_turn if target_turn is not None else max(0, int(sess.get("turn_count", 1)) - 1)
                if self.agent is not None:
                    self.agent.turn_count = new_turn
                save_session(
                    restored,
                    float(sess.get("total_cost_usd", 0.0) or 0.0),
                    int(sess.get("total_tokens", 0) or 0),
                    turn_count=new_turn,
                    permission_mode=permission_engine.mode.value,
                )
            self._record_activity("rewind", msg)
        emit_telemetry("rewind", {"target_turn": target_turn, "message": msg}, telemetry_file=TELEMETRY_FILE)
        cps, file_cp_count = _get_checkpoints_snapshot()
        return {
            "status": "ok",
            "message": msg,
            "restored_messages_count": len(restored) if restored is not None else None,
            "checkpoints": cps,
            "file_checkpoints_count": file_cp_count,
        }

    def get_full_status(self) -> dict:
        base = get_dashboard_state()
        events = base["events"]
        with self._lock:
            turn_count = self.agent.turn_count if self.agent is not None and self.agent.turn_count > base["turn_count"] else base["turn_count"]
            tokens = self.router.total_tokens if self.router is not None and self.router.total_tokens > base["total_tokens"] else base["total_tokens"]
            cost_usd = self.router.total_cost_usd if self.router is not None and self.router.total_cost_usd > base["total_cost_usd"] else base["total_cost_usd"]
            budget_cap = self.router.budget_cap_usd if self.router is not None else 0.60
            cache_hit = self.router.cache_tracker.cache_hit_rate if self.router is not None else 0.0
            active_model = self.router.get_model_for_role("default") if self.router is not None else DEFAULT_MODELS[0]
            models = list(self.router.models) if self.router is not None else list(DEFAULT_MODELS)
            role_models = dict(self.router.role_models) if self.router is not None else {}

            runtime_snapshot = {
                "running": self.running,
                "run_id": self.run_id,
                "workspace": self.workspace,
                "current_prompt": self.current_prompt,
                "flow_stage": self.flow_stage,
                "flow_stages_seen": list(self.flow_stages_seen),
                "activity": list(self.activity),
                "assistant_stream": self.assistant_stream,
                "final_output": self.final_output,
                "last_error": self.last_error,
            }
            failover_status = dict(self.failover_info)
            rt_sec = list(self.security_events)

        checkpoints, file_cp_count = _get_checkpoints_snapshot()
        todos = todo_mod.todo_read().get("todos", [])
        return {
            **base,
            **runtime_snapshot,
            "turn_count": turn_count,
            "total_tokens": tokens,
            "total_cost_usd": cost_usd,
            "permission_mode": permission_engine.mode.value,
            "router": {
                "active_model": active_model,
                "models": models,
                "role_models": role_models,
                "budget_cap_usd": budget_cap,
                "cache_hit_rate": cache_hit,
                "failover_status": failover_status,
            },
            "symbol_index": _get_symbol_index_status(),
            "plan": _get_plan_state(),
            "todos": todos,
            "checkpoints": checkpoints,
            "file_checkpoints_count": file_cp_count,
            "security_events": _collect_security_events(rt_sec, events),
        }


def _parse_json_body(raw_bytes: bytes) -> dict:
    if not raw_bytes:
        return {}
    data = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Request body must be a JSON object.")
    return data


def create_dashboard_app() -> Starlette:
    runtime = DashboardRuntime()

    async def homepage(request: Request):
        return HTMLResponse(DASHBOARD_HTML)

    async def api_state(request: Request):
        return JSONResponse(get_dashboard_state())

    async def api_status(request: Request):
        return JSONResponse(runtime.get_full_status())

    async def api_run(request: Request):
        try:
            body = _parse_json_body(await request.body())
            res = runtime.start_run(
                prompt=body.get("prompt", ""),
                workspace=body.get("workspace"),
                permission_mode=body.get("permission_mode") or body.get("mode"),
            )
            return JSONResponse(res, status_code=202)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        except PermissionError as e:
            return JSONResponse({"error": str(e)}, status_code=403)
        except RuntimeError as e:
            return JSONResponse({"error": str(e)}, status_code=409)

    async def api_interrupt(request: Request):
        return JSONResponse(runtime.interrupt())

    async def api_mode(request: Request):
        try:
            body = _parse_json_body(await request.body())
            mode_val = body.get("mode", "")
            new_mode = runtime.set_mode(mode_val)
            return JSONResponse({"status": "ok", "mode": new_mode})
        except ValueError as e:
            return JSONResponse({"error": f"Invalid permission mode: {e}"}, status_code=400)
        except PermissionError as e:
            return JSONResponse({"error": str(e)}, status_code=403)

    async def api_plan_action(request: Request):
        try:
            body = _parse_json_body(await request.body())
            raw_steps = body.get("steps")
            if isinstance(raw_steps, str):
                raw_steps = [s.strip() for s in re.split(r"[;\n]+", raw_steps) if s.strip()]
            res = runtime.handle_plan_action(
                action=body.get("action", ""),
                steps=raw_steps,
                title=body.get("title"),
                approve=bool(body.get("approve", True)),
            )
            return JSONResponse(res)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)

    async def api_telemetry(request: Request):
        events = _read_jsonl_tail(TELEMETRY_FILE, limit=150)
        otel_spans = _read_jsonl_tail(OTEL_SPANS_FILE, limit=150)
        with runtime._lock:
            rt_sec = list(runtime.security_events)
        sec_events = _collect_security_events(rt_sec, events)
        return JSONResponse(
            {
                "events": events,
                "otel_spans": otel_spans,
                "security_events": sec_events,
                "summary": {
                    "events_count": len(events),
                    "otel_spans_count": len(otel_spans),
                    "security_events_count": len(sec_events),
                },
            }
        )

    async def api_rewind(request: Request):
        try:
            body = _parse_json_body(await request.body())
            turn = body.get("turn")
            target_turn = int(turn) if turn is not None else None
            return JSONResponse(runtime.rewind(target_turn=target_turn))
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)

    async def api_subagents(request: Request):
        return JSONResponse(get_subagents_and_worktrees())

    app = Starlette(
        routes=[
            Route("/", homepage),
            Route("/api/state", api_state),
            Route("/api/status", api_status),
            Route("/api/run", api_run, methods=["POST"]),
            Route("/api/interrupt", api_interrupt, methods=["POST"]),
            Route("/api/mode", api_mode, methods=["POST"]),
            Route("/api/plan/action", api_plan_action, methods=["POST"]),
            Route("/api/telemetry", api_telemetry),
            Route("/api/rewind", api_rewind, methods=["POST"]),
            Route("/api/subagents", api_subagents),
        ]
    )
    app.state.runtime = runtime
    return app


def start_dashboard(host: str = "127.0.0.1", port: int = 8765) -> None:
    import uvicorn

    uvicorn.run(create_dashboard_app(), host=host, port=port, log_level="warning")
