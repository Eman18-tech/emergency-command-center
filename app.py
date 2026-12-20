"""
app.py  -  AI Emergency Command Center (web interface)
------------------------------------------------------
Start it from a terminal inside the project folder:

    python -m streamlit run app.py

The user types emergency reports (one per line). The system
    1. predicts the type and derives urgency via the rubric (two-stage),
    2. ranks the reports with a priority queue (who needs help first),
    3. presents a dispatch board with a top ticket, queue, mix bar, and reasoning.
"""

import html
import re
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import pandas as pd
import streamlit as st

# Make sure Python can find the "src" folder.
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.classifier import TextClassifier              # noqa: E402
from src.data_loader import (                           # noqa: E402
    load_dataset, assign_urgency, matched_urgency_words,
    BASE_URGENCY, URGENCY_LEVELS,
)
from src.priority import rank_incidents                # noqa: E402

TYPE_LABELS = {
    "fire": "Fire",
    "search_and_rescue": "Search and rescue",
    "medical_help": "Medical help",
    "infrastructure": "Infrastructure",
    "shelter_and_buildings": "Shelter and buildings",
    "food_and_water": "Food and water",
}

URGENCY_VAR = {
    "Critical": "var(--critical)",
    "High": "var(--high)",
    "Medium": "var(--medium)",
    "Low": "var(--low)",
}

# Hex tokens matching CSS variables in inject_css() and .streamlit/config.toml
CONSOLE_BG = "#121114"
PANEL_BG = "#1B191E"
RULE_COLOR = "#332C32"
PHOSPHOR_COLOR = "#F2EEEB"
DIM_COLOR = "#A1989B"
URGENCY_HEX = {
    "Critical": "#E63946",
    "High": "#F48C06",
    "Medium": "#F2C94C",
    "Low": "#2FBF71",
}

SAMPLE_REPORTS = "\n".join([
    "Two people trapped under collapsed wall near the main market",
    "Kitchen fire spreading fast on Oak Street, thick smoke",
    "Elderly man injured and bleeding outside bus station",
    "No clean drinking water for forty families at school shelter",
    "Roof damaged by wind, temporary shelter needed for tonight",
    "Power lines down and street lights out along 5th Avenue",
])

PLACEHOLDER_TEXT = "\n".join([
    "Two people trapped under collapsed wall near the main market",
    "Power lines down along 5th Avenue",
    "No clean drinking water at the school shelter",
])


def format_type(label):
    """Map raw model type label to plain sentence-case text."""
    return TYPE_LABELS.get(label, str(label).replace("_", " ").capitalize())


def _urgency_svg(urgency):
    """Small inline SVG shape paired with text label (never color alone)."""
    color = URGENCY_VAR[urgency]
    if urgency == "Critical":
        shape = f'<polygon points="6,1 11,10 1,10" fill="{color}"/>'
    elif urgency == "High":
        shape = f'<polygon points="6,1 11,6 6,11 1,6" fill="{color}"/>'
    elif urgency == "Medium":
        shape = f'<rect x="1.5" y="4" width="9" height="4" fill="{color}"/>'
    else:
        shape = f'<circle cx="6" cy="6" r="4" fill="{color}"/>'
    return (
        '<svg class="urg-icon" width="12" height="12" viewBox="0 0 12 12" '
        f'aria-hidden="true">{shape}</svg>'
    )


def _format_age(ranked_dt):
    """Human-readable relative age since last analysis."""
    minutes = max(0, int((datetime.now() - ranked_dt).total_seconds() // 60))
    if minutes == 0:
        return "just now"
    if minutes == 1:
        return "1 min ago"
    return f"{minutes} min ago"


def inject_css():
    """Inject dispatch-board design tokens, typography, and component styles."""
    st.html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700&family=Public+Sans:wght@400;500;600&display=swap');

:root {
  --console: #121114;
  --panel: #1B191E;
  --panel-alert: #281418;
  --rule: #332C32;
  --phosphor: #F2EEEB;
  --dim: #A1989B;
  --critical: #E63946;
  --high: #F48C06;
  --medium: #F2C94C;
  --low: #2FBF71;
  --font-display: 'Barlow Condensed', system-ui, sans-serif;
  --font-body: 'Public Sans', system-ui, sans-serif;
}

/* Base app surface & hide Streamlit chrome completely */
html, body, [data-testid="stApp"], [data-testid="stAppViewContainer"] {
  background-color: var(--console);
  color: var(--phosphor);
  font-family: var(--font-body);
  font-size: 14px;
  line-height: 1.5;
}

[data-testid="stApp"] {
  border-top: 3px solid var(--critical);
}

header,
[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stAppDeployButton"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"],
#MainMenu,
footer {
  display: none !important;
  visibility: hidden !important;
  height: 0 !important;
}

.block-container,
[data-testid="stMainBlockContainer"] {
  max-width: 1180px;
  padding-top: 1.35rem !important;
  padding-bottom: 3rem;
}

/* Focus accessibility */
:focus-visible {
  outline: 2px solid var(--phosphor) !important;
  outline-offset: 2px !important;
}

/* Header */
.board-header {
  display: flex;
  justify-content: space-between;
  align-items: flex-end;
  gap: 1.5rem;
  padding-bottom: 1rem;
  border-bottom: 1px solid var(--rule);
  margin-bottom: 1.25rem;
}

.board-title {
  font-family: var(--font-display);
  font-size: 40px;
  font-weight: 700;
  line-height: 1.05;
  color: var(--phosphor);
  margin: 0;
}

.board-subtitle {
  font-family: var(--font-body);
  font-size: 14px;
  color: var(--dim);
  margin: 0.2rem 0 0 0;
}

.board-status {
  text-align: right;
  font-size: 12.5px;
  color: var(--dim);
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}

.board-status-line {
  display: flex;
  align-items: center;
  justify-content: flex-end;
  gap: 0.45rem;
  color: var(--phosphor);
  font-weight: 500;
}

.status-dot {
  display: inline-block;
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background-color: var(--phosphor);
  flex-shrink: 0;
}

.status-dot.is-critical {
  background-color: var(--critical);
}

/* Input area & buttons */
[data-testid="stTextArea"] label p {
  font-family: var(--font-body);
  font-size: 14px;
  font-weight: 600;
  color: var(--phosphor);
}

[data-testid="stTextArea"] textarea {
  background-color: var(--panel);
  color: var(--phosphor);
  border: 1px solid var(--rule);
  border-radius: 6px;
  font-family: var(--font-body);
  font-size: 14px;
  line-height: 1.5;
}

[data-testid="stTextArea"] textarea::placeholder {
  color: var(--dim);
}

[data-testid="stTextArea"] textarea:focus {
  border-color: var(--phosphor);
  box-shadow: none;
}

[data-testid="stButton"] button[kind="primary"] {
  background-color: var(--critical);
  color: #FFFFFF;
  border: 1px solid var(--critical);
  border-radius: 6px;
  font-family: var(--font-body);
  font-size: 14px;
  font-weight: 600;
  padding: 0.45rem 1.1rem;
  transition: transform 120ms ease, background-color 120ms ease;
}

[data-testid="stButton"] button[kind="primary"]:hover {
  background-color: #C92A37;
  border-color: #C92A37;
  color: #FFFFFF;
}

[data-testid="stButton"] button[kind="primary"]:active {
  transform: translateY(1px);
}

[data-testid="stButton"] button[kind="secondary"] {
  background-color: transparent;
  color: var(--phosphor);
  border: 1px solid transparent;
  border-radius: 6px;
  font-family: var(--font-body);
  font-size: 14px;
  font-weight: 500;
  padding: 0.45rem 0.5rem;
  text-decoration: underline;
  text-underline-offset: 3px;
  text-decoration-color: var(--rule);
  transition: transform 120ms ease, text-decoration-color 140ms ease;
}

[data-testid="stButton"] button[kind="secondary"]:hover {
  background-color: transparent;
  color: var(--phosphor);
  border-color: transparent;
  text-decoration-color: var(--phosphor);
}

[data-testid="stButton"] button[kind="secondary"]:active {
  transform: translateY(1px);
}

/* Section headings */
.section-heading {
  font-family: var(--font-body);
  font-size: 18px;
  font-weight: 600;
  color: var(--phosphor);
  margin: 1.5rem 0 0.65rem 0;
}

/* Notice banner (non-red so red stays reserved for Critical) */
.notice-bar {
  background-color: var(--panel);
  border: 1px solid var(--rule);
  border-left: 4px solid var(--phosphor);
  border-radius: 2px;
  padding: 0.7rem 0.95rem;
  color: var(--phosphor);
  font-size: 14px;
  margin: 0.75rem 0;
}

/* Empty state */
.empty-panel {
  background-color: var(--panel);
  border: 1px solid var(--rule);
  border-radius: 2px;
  padding: 1.5rem;
  margin-top: 1.25rem;
  max-width: 720px;
}

.empty-panel p {
  margin: 0;
  color: var(--phosphor);
  font-size: 14px;
  line-height: 1.5;
}

.empty-panel .empty-sub {
  color: var(--dim);
  font-size: 12.5px;
  margin-top: 0.4rem;
}

/* Handle-first triage ticket */
.ticket {
  position: relative;
  background-color: var(--panel);
  border: 1px solid var(--rule);
  border-left: 10px solid var(--urg-color);
  border-radius: 2px;
  padding: 1.15rem 1.4rem;
  display: grid;
  grid-template-columns: auto minmax(0, 1fr) 260px;
  gap: 1.4rem;
  align-items: center;
  margin-bottom: 0.5rem;
}

.ticket.is-critical {
  background-color: var(--panel-alert);
  border-color: var(--critical);
  border-left-color: transparent;
}

.ticket.is-critical::before {
  content: "";
  position: absolute;
  top: -1px;
  bottom: -1px;
  left: -10px;
  width: 10px;
  background-color: var(--critical);
}

.ticket-rank {
  font-family: var(--font-display);
  font-size: 64px;
  font-weight: 700;
  line-height: 0.9;
  color: var(--phosphor);
  font-variant-numeric: tabular-nums;
  min-width: 34px;
}

.ticket.is-critical .ticket-rank {
  color: var(--critical);
}

.ticket-kicker {
  display: flex;
  align-items: center;
  gap: 0.55rem;
  font-size: 12.5px;
  color: var(--dim);
  margin-bottom: 0.35rem;
}

.alert-badge {
  display: inline-flex;
  align-items: center;
  gap: 0.32rem;
  background-color: var(--critical);
  color: #FFFFFF;
  font-size: 12px;
  font-weight: 600;
  line-height: 1;
  padding: 0.28rem 0.55rem;
  border-radius: 2px;
}

.alert-badge.is-other {
  background-color: transparent;
  color: var(--urg-color);
  border: 1px solid var(--urg-color);
}

.ticket-type {
  font-family: var(--font-display);
  font-size: 28px;
  font-weight: 700;
  line-height: 1.15;
  color: var(--phosphor);
  margin: 0 0 0.35rem 0;
}

.ticket-quote {
  font-size: 14px;
  line-height: 1.5;
  color: var(--phosphor);
  max-width: 72ch;
  margin: 0 0 0.45rem 0;
}

.ticket-urgency {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  font-size: 13px;
  font-weight: 600;
  color: var(--urg-color);
}

.urg-icon {
  display: inline-block;
  flex-shrink: 0;
  vertical-align: middle;
}

.ticket-bars {
  display: flex;
  flex-direction: column;
  gap: 0.7rem;
}

.conf-row-label {
  display: flex;
  justify-content: space-between;
  font-size: 12.5px;
  color: var(--dim);
  margin-bottom: 0.25rem;
  font-variant-numeric: tabular-nums;
}

.conf-row-label span:last-child {
  color: var(--phosphor);
  font-weight: 600;
}

.conf-track {
  width: 100%;
  height: 4px;
  background-color: var(--rule);
  border-radius: 1px;
  overflow: hidden;
}

.conf-fill {
  height: 100%;
}

/* Queue + Mix split */
.board-split {
  display: grid;
  grid-template-columns: minmax(0, 2.2fr) minmax(240px, 1fr);
  gap: 2rem;
  align-items: start;
}

.queue-list {
  border-top: 1px solid var(--rule);
}

.queue-row {
  position: relative;
  display: grid;
  grid-template-columns: 32px 150px 92px minmax(0, 1fr) 54px;
  gap: 0.75rem;
  align-items: center;
  padding: 0.65rem 0.75rem;
  border-bottom: 1px solid var(--rule);
  border-left: 6px solid var(--urg-color);
  border-radius: 2px;
  transition: background-color 140ms ease;
}

.queue-row.is-critical {
  border-left-color: transparent;
}

.queue-row.is-critical::before {
  content: "";
  position: absolute;
  top: 0;
  bottom: -1px;
  left: -6px;
  width: 6px;
  background-color: var(--critical);
}

.queue-row:hover {
  background-color: var(--panel);
}

.q-rank {
  font-family: var(--font-display);
  font-size: 24px;
  font-weight: 700;
  line-height: 1;
  color: var(--phosphor);
  font-variant-numeric: tabular-nums;
}

.q-type {
  font-size: 14px;
  font-weight: 500;
  color: var(--phosphor);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.q-urg {
  display: inline-flex;
  align-items: center;
  gap: 0.3rem;
  font-size: 12.5px;
  font-weight: 600;
  color: var(--urg-color);
  white-space: nowrap;
}

.q-text {
  font-size: 13.5px;
  color: var(--dim);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.q-conf {
  font-family: var(--font-body);
  font-size: 13px;
  font-weight: 600;
  color: var(--phosphor);
  text-align: right;
  font-variant-numeric: tabular-nums;
}

.queue-empty {
  padding: 0.75rem 0;
  font-size: 13px;
  color: var(--dim);
  border-top: 1px solid var(--rule);
  border-bottom: 1px solid var(--rule);
}

/* Mix panel */
.mix-panel {
  border-top: 1px solid var(--rule);
  padding-top: 0.85rem;
}

.mix-bar {
  display: flex;
  width: 100%;
  height: 14px;
  background-color: var(--rule);
  border-radius: 2px;
  overflow: hidden;
  margin-bottom: 0.65rem;
}

.mix-seg {
  height: 100%;
}

.mix-counts {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 0.35rem 0.85rem;
  font-size: 12.5px;
  color: var(--dim);
  font-variant-numeric: tabular-nums;
  margin-bottom: 1.15rem;
}

.mix-count-item {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
}

.mix-count-num {
  color: var(--phosphor);
  font-weight: 600;
}

.mix-types-heading {
  font-size: 13px;
  font-weight: 600;
  color: var(--phosphor);
  margin: 0 0 0.45rem 0;
}

.mix-type-row {
  display: flex;
  justify-content: space-between;
  font-size: 13px;
  padding: 0.32rem 0;
  border-bottom: 1px solid var(--rule);
  font-variant-numeric: tabular-nums;
}

.mix-type-row span:first-child {
  color: var(--dim);
}

.mix-type-row span:last-child {
  color: var(--phosphor);
  font-weight: 600;
}

/* Expanders ("Why this order" and "Edit reports") */
[data-testid="stExpander"] {
  background-color: transparent;
  border: 1px solid var(--rule);
  border-radius: 2px;
  margin-bottom: 0.45rem;
}

[data-testid="stExpander"] summary {
  font-family: var(--font-body);
  font-size: 14px;
  font-weight: 500;
  color: var(--phosphor);
  transition: background-color 140ms ease;
}

[data-testid="stExpander"] summary:hover {
  background-color: var(--panel);
}

[data-testid="stExpanderDetails"] {
  border-top: 1px solid var(--rule);
  padding-top: 0.75rem;
  transition: opacity 160ms ease;
}

.kw-quote {
  font-size: 14px;
  line-height: 1.6;
  color: var(--phosphor);
  margin: 0 0 0.65rem 0;
  max-width: 78ch;
}

.kw-mark {
  background-color: rgba(228, 235, 230, 0.09);
  color: var(--phosphor);
  padding: 0 2px;
  border-bottom: 2px solid var(--urg-color);
  border-radius: 1px;
}

.reason-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 0.4rem 1.4rem;
  font-size: 12.5px;
  color: var(--dim);
  font-variant-numeric: tabular-nums;
  margin-bottom: 0.45rem;
}

.reason-meta strong {
  color: var(--phosphor);
  font-weight: 600;
}

.reason-sentence {
  font-size: 13.5px;
  color: var(--phosphor);
  margin: 0 0 0.55rem 0;
  max-width: 78ch;
}

.reason-warn {
  font-size: 12.5px;
  color: var(--dim);
  border-left: 3px solid var(--phosphor);
  padding-left: 0.6rem;
  margin: 0.35rem 0 0.65rem 0;
}

.prob-list {
  margin-top: 0.4rem;
  max-width: 420px;
}

.prob-row {
  display: grid;
  grid-template-columns: 165px minmax(0, 1fr) 44px;
  gap: 0.65rem;
  align-items: center;
  font-size: 12.5px;
  padding: 0.2rem 0;
  font-variant-numeric: tabular-nums;
}

.prob-row-name {
  color: var(--dim);
}

.prob-row-val {
  color: var(--phosphor);
  text-align: right;
}

/* Status widget matching console (keep st.status container visible) */
[data-testid="stStatusContainer"] {
  background-color: var(--panel);
  border: 1px solid var(--rule);
  border-radius: 2px;
}

/* Motion: strictly Critical pulse + one-shot ticket re-rank flash */
@keyframes critical-pulse {
  0%, 100% { opacity: 1; }
  50% { opacity: 0.55; }
}

@keyframes rerank-flash {
  0% { outline: 2px solid var(--urg-color); outline-offset: 2px; }
  100% { outline: 2px solid transparent; outline-offset: 2px; }
}

@media (prefers-reduced-motion: no-preference) {
  .status-dot.is-critical,
  .ticket.is-critical::before,
  .queue-row.is-critical::before {
    animation: critical-pulse 2.4s ease-in-out infinite;
  }

  .ticket.did-rerank {
    animation: rerank-flash 600ms ease-out 1;
  }
}

/* Responsive stacking below 900px */
@media (max-width: 900px) {
  .board-header {
    flex-direction: column;
    align-items: flex-start;
  }
  .board-status {
    text-align: left;
  }
  .board-status-line {
    justify-content: flex-start;
  }
  .ticket {
    grid-template-columns: auto minmax(0, 1fr);
    gap: 0.9rem;
  }
  .ticket-bars {
    grid-column: 1 / -1;
  }
  .board-split {
    grid-template-columns: 1fr;
    gap: 0.5rem;
  }
  .queue-row {
    grid-template-columns: 28px 1fr 48px;
  }
  .q-urg,
  .q-text {
    grid-column: 2 / -1;
  }
}
</style>
""")


def render_header(queue_count, ranked_dt, has_critical):
    """Build the dispatch-board header with live timestamp and queue count."""
    if ranked_dt is None:
        status_line = "Nothing ranked yet"
        sub_line = "0 reports in queue"
    else:
        timestamp = ranked_dt.strftime("%H:%M:%S")
        age = _format_age(ranked_dt)
        noun = "report" if queue_count == 1 else "reports"
        status_line = f"Last ranked {timestamp}"
        sub_line = f"{queue_count} {noun} in queue ({age})"
    dot_cls = "status-dot is-critical" if has_critical else "status-dot"
    return (
        '<header class="board-header">'
        '<div>'
        '<h1 class="board-title">AI Emergency Command Center</h1>'
        '<p class="board-subtitle">Who needs help first?</p>'
        '</div>'
        '<div class="board-status">'
        f'<div class="board-status-line"><span class="{dot_cls}" aria-hidden="true"></span>'
        f'<span>{html.escape(status_line)}</span></div>'
        f'<div>{html.escape(sub_line)}</div>'
        '</div>'
        '</header>'
    )


def render_empty_state():
    """Invitation shown before any reports are ranked."""
    return (
        '<div class="empty-panel">'
        '<p>Paste reports above, one per line, then choose Rank reports. '
        'Or load sample reports to see how it works.</p>'
        '<p class="empty-sub">Each report is classified by emergency type, '
        'scored for urgency, and ordered so the highest priority appears first.</p>'
        '</div>'
    )


def render_ticket(incident, flash=False):
    """Build the #1 'Handle first' triage ticket HTML."""
    urgency = incident["urgency"]
    urg_color = URGENCY_VAR[urgency]
    urg_pct = round(incident["urgency_confidence"] * 100)
    type_pct = round(incident["type_confidence"] * 100)
    classes = ["ticket"]
    if urgency == "Critical":
        classes.append("is-critical")
    if flash:
        classes.append("did-rerank")
    class_attr = " ".join(classes)
    safe_type = html.escape(format_type(incident["type"]))
    safe_text = html.escape(incident["text"])
    safe_urg = html.escape(urgency)
    alert_badge = (
        '<span class="alert-badge">'
        '<svg width="10" height="10" viewBox="0 0 12 12" aria-hidden="true">'
        '<polygon points="6,1 11,10 1,10" fill="#FFFFFF"/></svg>'
        'Red alert</span>'
        if urgency == "Critical"
        else f'<span class="alert-badge is-other">Top priority</span>'
    )
    return (
        f'<section class="{class_attr}" style="--urg-color:{urg_color}" aria-label="Handle first">'
        '<div class="ticket-rank">1</div>'
        '<div>'
        f'<div class="ticket-kicker">{alert_badge}<span>Handle first</span></div>'
        f'<h2 class="ticket-type">{safe_type}</h2>'
        f'<p class="ticket-quote">&ldquo;{safe_text}&rdquo;</p>'
        f'<span class="ticket-urgency">{_urgency_svg(urgency)}{safe_urg}</span>'
        '</div>'
        '<div class="ticket-bars">'
        '<div>'
        f'<div class="conf-row-label"><span>Urgency confidence</span><span>{urg_pct}%</span></div>'
        f'<div class="conf-track"><div class="conf-fill" style="width:{urg_pct}%;background:{urg_color};"></div></div>'
        '</div>'
        '<div>'
        f'<div class="conf-row-label"><span>Type confidence</span><span>{type_pct}%</span></div>'
        f'<div class="conf-track"><div class="conf-fill" style="width:{type_pct}%;background:var(--phosphor);"></div></div>'
        '</div>'
        '</div>'
        '</section>'
    )


def render_row(rank, incident):
    """Build a single compact queue row HTML."""
    urgency = incident["urgency"]
    urg_color = URGENCY_VAR[urgency]
    urg_pct = round(incident["urgency_confidence"] * 100)
    row_cls = "queue-row is-critical" if urgency == "Critical" else "queue-row"
    safe_type = html.escape(format_type(incident["type"]))
    safe_text = html.escape(incident["text"])
    safe_urg = html.escape(urgency)
    return (
        f'<div class="{row_cls}" style="--urg-color:{urg_color}">'
        f'<div class="q-rank">{rank}</div>'
        f'<div class="q-type">{safe_type}</div>'
        f'<div class="q-urg">{_urgency_svg(urgency)}{safe_urg}</div>'
        f'<div class="q-text" title="{safe_text}">&ldquo;{safe_text}&rdquo;</div>'
        f'<div class="q-conf">{urg_pct}%</div>'
        '</div>'
    )


def render_queue(incidents):
    """Render ranks 2..N as sharp dispatch rows."""
    if len(incidents) <= 1:
        return '<div class="queue-empty">No other reports in the queue.</div>'
    rows = "".join(render_row(rank, inc) for rank, inc in enumerate(incidents[1:], start=2))
    return f'<div class="queue-list">{rows}</div>'


def render_mix(incidents):
    """Render one stacked horizontal urgency bar plus descending plain type counts."""
    total = len(incidents)
    urg_counts = pd.Series([i["urgency"] for i in incidents]).value_counts()
    levels = list(reversed(URGENCY_LEVELS))  # Critical, High, Medium, Low

    segments = []
    labels = []
    for level in levels:
        cnt = int(urg_counts.get(level, 0))
        color = URGENCY_VAR[level]
        if cnt > 0 and total > 0:
            pct = (cnt / total) * 100
            segments.append(
                f'<div class="mix-seg" style="width:{pct:.2f}%;background:{color};" '
                f'title="{cnt} {html.escape(level)}"></div>'
            )
        labels.append(
            f'<div class="mix-count-item">{_urgency_svg(level)}'
            f'<span class="mix-count-num">{cnt}</span><span>{html.escape(level)}</span></div>'
        )

    type_counts = pd.Series([format_type(i["type"]) for i in incidents]).value_counts()
    type_rows = "".join(
        f'<div class="mix-type-row"><span>{html.escape(name)}</span><span>{int(cnt)}</span></div>'
        for name, cnt in type_counts.items()
    )
    return (
        '<div class="mix-panel">'
        f'<div class="mix-bar" role="img" aria-label="Urgency distribution">{"".join(segments)}</div>'
        f'<div class="mix-counts">{"".join(labels)}</div>'
        '<div class="mix-types-heading">Types</div>'
        f'<div>{type_rows}</div>'
        '</div>'
    )


def build_confidence_chart(incidents):
    """Build a dark-theme horizontal bar chart of urgency confidence by rank."""
    if not incidents:
        return None

    count = len(incidents)
    labels = [
        f"{rank}. {format_type(inc['type'])}"
        for rank, inc in enumerate(incidents, start=1)
    ]
    values = [max(0.0, min(100.0, inc["urgency_confidence"] * 100.0)) for inc in incidents]
    colors = [URGENCY_HEX[inc["urgency"]] for inc in incidents]
    positions = list(range(count))

    fig_height = max(2.2, 0.36 * count + 1.35) if count > 1 else 2.2
    bar_height = 0.42 if count == 1 else 0.62
    y_fontsize = 8.5 if count > 20 else 9.5

    fig, ax = plt.subplots(figsize=(9.5, fig_height))
    fig.patch.set_facecolor(CONSOLE_BG)
    ax.set_facecolor(PANEL_BG)

    bars = ax.barh(positions, values, height=bar_height, color=colors, edgecolor="none", zorder=3)
    ax.set_yticks(positions)
    ax.set_yticklabels(labels, color=PHOSPHOR_COLOR, fontsize=y_fontsize)
    ax.invert_yaxis()  # Rank 1 at the top
    if count > 1:
        ax.set_ylim(count - 0.35, -0.65)

    ax.set_xlim(0, 110)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], color=DIM_COLOR, fontsize=9)
    ax.set_xlabel("Urgency confidence (%)", color=DIM_COLOR, fontsize=9.5, labelpad=6)
    ax.set_ylabel("Ranked report", color=DIM_COLOR, fontsize=9.5, labelpad=8)
    ax.set_title(
        "Urgency confidence by ranked report",
        loc="left",
        color=PHOSPHOR_COLOR,
        fontsize=11.5,
        fontweight="bold",
        pad=14,
    )

    ax.xaxis.grid(True, color=RULE_COLOR, linewidth=0.7, alpha=0.65, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(RULE_COLOR)
        ax.spines[spine].set_linewidth(0.8)
    ax.tick_params(axis="both", length=0, pad=6)

    label_fontsize = 8 if count > 20 else 8.8
    for bar, val in zip(bars, values):
        ax.text(
            val + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"{round(val)}%",
            va="center",
            ha="left",
            color=PHOSPHOR_COLOR,
            fontsize=label_fontsize,
            fontweight="bold",
        )

    present_levels = [lvl for lvl in reversed(URGENCY_LEVELS) if any(i["urgency"] == lvl for i in incidents)]
    handles = [Patch(facecolor=URGENCY_HEX[lvl], edgecolor="none", label=lvl) for lvl in present_levels]
    ax.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(1.0, 1.0 + min(0.28, 0.48 / fig_height)),
        ncol=len(handles),
        frameon=False,
        fontsize=8.5,
        labelcolor=DIM_COLOR,
        handlelength=1.1,
        handletextpad=0.45,
        columnspacing=1.1,
    )

    fig.tight_layout()
    return fig


def highlight_keywords(text, keywords, urgency):
    """Return HTML-escaped report text with matched keywords underlined inline."""
    clean_kws = sorted({k.strip() for k in keywords if k and k.strip()}, key=len, reverse=True)
    if not clean_kws:
        return html.escape(text)
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(kw) for kw in clean_kws) + r")\b",
        flags=re.IGNORECASE,
    )
    parts = []
    cursor = 0
    urg_color = URGENCY_VAR[urgency]
    for match in pattern.finditer(text):
        parts.append(html.escape(text[cursor:match.start()]))
        matched = html.escape(match.group(0))
        parts.append(f'<mark class="kw-mark" style="--urg-color:{urg_color}">{matched}</mark>')
        cursor = match.end()
    parts.append(html.escape(text[cursor:]))
    return "".join(parts)


def _reason_sentence(incident):
    """Plain-language sentence explaining what drove the urgency level."""
    urgency = incident["urgency"]
    display_type = format_type(incident["type"])
    crit, high = matched_urgency_words(incident["text"])
    if crit:
        words = ", ".join(crit)
        return (
            f"Flagged {urgency} because the report contains immediate-danger "
            f"word(s): {words}."
        )
    if high and BASE_URGENCY[incident["type"]] in ("Low", "Medium"):
        words = ", ".join(high)
        return (
            f"Raised to {urgency} from the base urgency for {display_type} "
            f"because of escalation word(s): {words}."
        )
    return f"Assigned {urgency} from the base urgency for {display_type}."


def render_reason_body(incident):
    """Build the HTML body shown inside each 'Why this order' expander."""
    matched = list(dict.fromkeys(incident["type_words"] + incident["urgency_words"]))
    highlighted = highlight_keywords(incident["text"], matched, incident["urgency"])
    matched_text = ", ".join(matched) if matched else "none"
    urg_pct = round(incident["urgency_confidence"] * 100)
    type_pct = round(incident["type_confidence"] * 100)
    warn_html = ""
    if incident["known_words"] == 0:
        warn_html = (
            '<div class="reason-warn">'
            'The model does not recognize any word in this report, so the type estimate is uncertain.'
            '</div>'
        )
    probs = sorted(
        incident["type_probabilities"].items(),
        key=lambda item: item[1],
        reverse=True,
    )
    prob_rows = "".join(
        '<div class="prob-row">'
        f'<span class="prob-row-name">{html.escape(format_type(cls))}</span>'
        f'<div class="conf-track"><div class="conf-fill" '
        f'style="width:{round(p * 100)}%;background:var(--phosphor);"></div></div>'
        f'<span class="prob-row-val">{round(p * 100)}%</span>'
        '</div>'
        for cls, p in probs
    )
    return (
        f'<p class="kw-quote">&ldquo;{highlighted}&rdquo;</p>'
        f'{warn_html}'
        '<div class="reason-meta">'
        f'<span>Matched words: <strong>{html.escape(matched_text)}</strong></span>'
        f'<span>Urgency confidence: <strong>{urg_pct}%</strong></span>'
        f'<span>Type confidence: <strong>{type_pct}%</strong></span>'
        '</div>'
        f'<p class="reason-sentence">{html.escape(_reason_sentence(incident))}</p>'
        f'<div class="prob-list">{prob_rows}</div>'
    )


# ---------------------------------------------------------------------------
# Model loading & analysis (unchanged logic and signatures)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    df = load_dataset()
    type_model = TextClassifier("type")
    type_model.train(df["text"], df["type"])
    return type_model


def analyze(reports, type_model):
    """Predict type, derive urgency via rubric (two-stage), then rank them."""
    incidents = []
    for text in reports:
        type_result = type_model.predict(text)
        critical_words, high_words = matched_urgency_words(text)
        urgency = assign_urgency(text, type_result["label"])
        if critical_words:
            urgency_confidence = 1.0
            urgency_reason = f"critical keyword(s): {', '.join(critical_words)}"
        else:
            urgency_confidence = sum(
                p for t, p in type_result["probabilities"].items()
                if assign_urgency(text, t) == urgency
            )
            urgency_reason = f"base urgency for '{type_result['label']}'"
            if high_words and BASE_URGENCY[type_result["label"]] in ("Low", "Medium"):
                urgency_reason += f" (upgraded by: {', '.join(high_words)})"
        incidents.append({
            "text": text,
            "type": type_result["label"],
            "type_confidence": type_result["confidence"],
            "type_probabilities": type_result["probabilities"],
            "type_words": type_model.explain(text, type_result["label"]),
            "urgency": urgency,
            "urgency_confidence": urgency_confidence,
            "urgency_words": critical_words + high_words,
            "urgency_reason": urgency_reason,
            "known_words": type_result["known_words"],
        })
    return rank_incidents(incidents)          # most urgent first


def _load_samples():
    st.session_state["reports_input"] = SAMPLE_REPORTS


@st.fragment(run_every="30s")
def _header_fragment():
    incidents = st.session_state.get("incidents") or []
    ranked_dt = st.session_state.get("ranked_dt")
    has_critical = any(i["urgency"] == "Critical" for i in incidents)
    st.html(render_header(len(incidents), ranked_dt, has_critical))


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Emergency Command Center",
    layout="wide",
    initial_sidebar_state="collapsed",
)
inject_css()

st.session_state.setdefault("reports_input", "")
st.session_state.setdefault("incidents", None)
st.session_state.setdefault("ranked_dt", None)
st.session_state.setdefault("prev_top_text", None)
st.session_state.setdefault("flash_ticket", False)
st.session_state.setdefault("input_error", "")

_header_fragment()

type_model = load_model()


def _run_ranking():
    raw_text = st.session_state.get("reports_input", "")
    reports = [line.strip() for line in raw_text.split("\n") if line.strip()]
    if not reports:
        st.session_state["input_error"] = "No reports found. Enter at least one line and try again."
        return
    st.session_state["input_error"] = ""
    noun = "report" if len(reports) == 1 else "reports"
    with st.status("Ranking reports...", expanded=True) as status:
        st.write(f"Reading {len(reports)} {noun}")
        st.write("Classifying type")
        st.write("Scoring urgency")
        incidents = analyze(reports, type_model)
        st.write("Ordering the queue")
        status.update(label=f"Ranked {len(incidents)} {noun}", state="complete", expanded=False)

    prev_top = st.session_state.get("prev_top_text")
    new_top = incidents[0]["text"]
    st.session_state["flash_ticket"] = prev_top is not None and new_top != prev_top
    st.session_state["prev_top_text"] = new_top
    st.session_state["incidents"] = incidents
    st.session_state["ranked_dt"] = datetime.now()


def _render_input_controls():
    st.text_area(
        "Incoming reports",
        key="reports_input",
        height=150,
        help="One report per line.",
        placeholder=PLACEHOLDER_TEXT,
    )
    btn_col1, btn_col2, _ = st.columns([1.2, 1.8, 5])
    rank_clicked = btn_col1.button("Rank reports", type="primary")
    btn_col2.button("Load sample reports", type="secondary", on_click=_load_samples)
    if st.session_state.get("input_error"):
        st.html(f'<div class="notice-bar">{html.escape(st.session_state["input_error"])}</div>')
    return rank_clicked


has_results = bool(st.session_state.get("incidents"))
if has_results:
    with st.expander("Edit reports", expanded=False):
        rank_clicked = _render_input_controls()
else:
    rank_clicked = _render_input_controls()

if rank_clicked:
    _run_ranking()
    st.rerun()

incidents = st.session_state.get("incidents")
if not incidents:
    st.html(render_empty_state())
else:
    flash = bool(st.session_state.get("flash_ticket"))
    st.html(render_ticket(incidents[0], flash=flash))
    st.session_state["flash_ticket"] = False

    st.html(
        '<div class="board-split">'
        f'<div><div class="section-heading">Queue</div>{render_queue(incidents)}</div>'
        f'<div><div class="section-heading">Mix</div>{render_mix(incidents)}</div>'
        '</div>'
    )

    st.html('<div class="section-heading">Urgency confidence</div>')
    chart_fig = build_confidence_chart(incidents)
    if chart_fig is not None:
        st.pyplot(chart_fig, use_container_width=True)
        plt.close(chart_fig)

    st.html('<div class="section-heading">Why this order</div>')
    for rank, inc in enumerate(incidents, start=1):
        title = f"{rank}. {format_type(inc['type'])}, {inc['urgency']}"
        with st.expander(title, expanded=False):
            st.html(render_reason_body(inc))
