"""
The app: an App tab and a Monitoring tab. `uv run python app.py`

Keep the logic in pipeline.py (or your own modules); this file only wires it to
the interface and the logs. Keep `serve()` and the `/run` endpoint: check.py
calls `serve()` locally and `/run` on your deployed app, with one input from
eval/cases.csv (text, or a file path).
"""

import html
import os
import time

import gradio as gr

import env
import logbook
import monitor
import pipeline

env.load_env()
LOG_TARGET = logbook.start()

TITLE = "Loan Screening Copilot"
DESCRIPTION = (
    "For credit analysts at a consumer lender. A risk model scores the loan application and "
    "Gemini writes a short credit memo; unclear or invalid cases go to a person."
)

REVIEW_LABELS = {
    "grey_zone": "Risk score in the grey zone",
    "llm_unavailable": "Credit memo unavailable",
    "memo_contradicts_score": "Memo disagrees with the score",
    "invalid_input": "Not a valid application",
}
BAND_LABELS = {"approve": "Approve", "review": "Review", "decline": "Decline"}
FEATURE_LABELS = {
    "loan_amnt": "Loan amount", "term": "Term", "int_rate": "Interest rate",
    "grade": "Credit grade", "annual_inc": "Annual income", "dti": "Debt-to-income",
    "emp_length": "Years employed", "home_ownership": "Home ownership", "purpose": "Purpose",
}
SCALE_MAX = 0.60      # the risk scale shows 0% to 60%; higher probabilities sit at the right end
PORTFOLIO_AVG = 0.19  # default rate of the training data (models/metrics.json: 0.1948)


def serve(raw_input: str) -> dict:
    """Run one request through the pipeline, log it, and return the logged record."""
    started = time.perf_counter()
    result = pipeline.run(raw_input)
    return logbook.log_request(result | {"latency_s": round(time.perf_counter() - started, 3)})


# --- Look and feel -------------------------------------------------------------

THEME = gr.themes.Base(
    primary_hue="blue",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    radius_size="md",
).set(
    body_background_fill="#F4F6FA",
    body_background_fill_dark="#0B1220",
    block_background_fill_dark="#111A2E",
    block_border_width="1px",
    block_shadow="0 1px 2px rgba(16, 24, 40, 0.05)",
    button_primary_background_fill="#0B2545",
    button_primary_background_fill_hover="#13315C",
    button_primary_background_fill_dark="#2F6FED",
    button_primary_background_fill_hover_dark="#4B83F0",
    button_primary_text_color="#FFFFFF",
    button_primary_text_color_dark="#FFFFFF",
)

CSS = """
.gradio-container { max-width: 1180px !important; margin: 0 auto !important; }
.lsc-hero { background: linear-gradient(120deg, #0B2545 0%, #13315C 60%, #1D4E89 100%); color: #fff;
  border-radius: 14px; padding: 26px 30px; margin-bottom: 6px; }
.lsc-hero, .lsc-hero * { color: #FFFFFF !important; }  /* Gradio's text colour would win otherwise */
.lsc-hero .lsc-logo { color: #0B2545 !important; }
.lsc-brand { display: flex; align-items: center; gap: 14px; }
.lsc-logo { width: 44px; height: 44px; border-radius: 10px; background: #fff; color: #0B2545; display: grid;
  place-items: center; font-weight: 800; letter-spacing: -0.5px; }
.lsc-title { font-size: 24px; font-weight: 700; line-height: 1.1; }
.lsc-sub { font-size: 13px; opacity: .75; margin-top: 2px; }
.lsc-lead { margin: 16px 0 14px; font-size: 15px; opacity: .92; max-width: 760px; }
.lsc-flow { display: flex; flex-wrap: wrap; gap: 8px; }
.lsc-flow span { background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.18); border-radius: 999px;
  padding: 5px 12px; font-size: 12.5px; }
.lsc-warn { background: rgba(217,119,6,.12); border: 1px solid rgba(217,119,6,.4); color: #B45309; border-radius: 10px;
  padding: 10px 14px; font-size: 14px; }
.lsc-section { font-size: 12px; font-weight: 700; letter-spacing: .08em; text-transform: uppercase;
  color: var(--body-text-color-subdued); margin: 4px 0 -4px; }

.lsc-empty { border: 1px dashed var(--border-color-primary); border-radius: 12px; padding: 22px; text-align: center;
  color: var(--body-text-color-subdued); font-size: 14px; }

.lsc-decision { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 18px; align-items: center;
  border-radius: 12px; padding: 18px 22px; border: 1px solid; border-left-width: 6px; }
.lsc-decision.approve { background: rgba(22,163,74,.08); border-color: rgba(22,163,74,.35); border-left-color: #16A34A; }
.lsc-decision.decline { background: rgba(220,38,38,.07); border-color: rgba(220,38,38,.35); border-left-color: #DC2626; }
.lsc-decision.review  { background: rgba(217,119,6,.08); border-color: rgba(217,119,6,.38); border-left-color: #D97706; }
.lsc-eyebrow { font-size: 11.5px; font-weight: 700; letter-spacing: .08em; text-transform: uppercase;
  color: var(--body-text-color-subdued); }
.lsc-decision-title { font-size: 21px; font-weight: 700; color: var(--body-text-color); margin: 2px 0 8px; }
.lsc-reasons { display: flex; flex-wrap: wrap; gap: 6px; }
.lsc-reason { font-size: 12.5px; padding: 3px 10px; border-radius: 999px; background: rgba(217,119,6,.14); color: #B45309;
  font-weight: 600; }
.lsc-note { font-size: 13px; color: var(--body-text-color-subdued); }
.lsc-metrics { display: flex; gap: 10px; flex-wrap: wrap; }
.lsc-metric { background: var(--block-background-fill); border: 1px solid var(--border-color-primary); border-radius: 10px;
  padding: 8px 14px; min-width: 96px; }
.lsc-metric b { display: block; font-size: 18px; color: var(--body-text-color); }
.lsc-metric span { font-size: 11.5px; color: var(--body-text-color-subdued); }

.lsc-card { background: var(--block-background-fill); border: 1px solid var(--border-color-primary); border-radius: 12px;
  padding: 18px 20px; height: 100%; box-sizing: border-box; }
.lsc-card-head { display: flex; align-items: center; gap: 10px; margin-bottom: 14px; font-weight: 700; font-size: 15px;
  color: var(--body-text-color); }
.lsc-step { width: 26px; height: 26px; border-radius: 7px; background: #0B2545; color: #fff; display: grid; place-items: center;
  font-size: 13px; }
.lsc-muted { margin-left: auto; font-weight: 500; font-size: 12px; color: var(--body-text-color-subdued); }
.lsc-pd { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }
.lsc-pd-value { font-size: 40px; font-weight: 800; letter-spacing: -1px; color: var(--body-text-color); }
.lsc-pd-label { font-size: 13px; color: var(--body-text-color-subdued); }
.lsc-pill { font-size: 12px; font-weight: 700; padding: 3px 10px; border-radius: 999px; margin-left: auto; }
.lsc-pill.approve { background: rgba(22,163,74,.14); color: #15803D; }
.lsc-pill.review  { background: rgba(217,119,6,.16); color: #B45309; }
.lsc-pill.decline { background: rgba(220,38,38,.14); color: #B91C1C; }

.lsc-scale { position: relative; height: 10px; border-radius: 999px; display: flex; overflow: visible; margin: 18px 0 6px; }
.lsc-zone { height: 100%; }
.lsc-zone.approve { background: #22C55E; border-radius: 999px 0 0 999px; }
.lsc-zone.review  { background: #F59E0B; }
.lsc-zone.decline { background: #EF4444; border-radius: 0 999px 999px 0; }
.lsc-marker { position: absolute; top: -6px; width: 4px; height: 22px; background: var(--body-text-color); border-radius: 2px;
  transform: translateX(-2px); box-shadow: 0 0 0 2px var(--block-background-fill); }
.lsc-avg { position: absolute; top: 12px; font-size: 10.5px; color: var(--body-text-color-subdued); transform: translateX(-50%);
  white-space: nowrap; }
.lsc-avg::before { content: ""; position: absolute; left: 50%; top: -14px; height: 12px; border-left: 1px dashed var(--body-text-color-subdued); }
.lsc-scale-labels { position: relative; height: 16px; font-size: 11px; color: var(--body-text-color-subdued); margin-top: 14px; }
.lsc-scale-labels span { position: absolute; transform: translateX(-50%); }

.lsc-drivers-title { font-size: 12px; font-weight: 700; letter-spacing: .06em; text-transform: uppercase;
  color: var(--body-text-color-subdued); margin: 18px 0 8px; }
.lsc-driver { display: grid; grid-template-columns: 150px 1fr 70px; gap: 10px; align-items: center; padding: 6px 0;
  border-top: 1px solid var(--border-color-primary); font-size: 13.5px; color: var(--body-text-color); }
.lsc-driver small { display: block; color: var(--body-text-color-subdued); font-size: 12px; }
.lsc-bar { height: 8px; border-radius: 999px; background: var(--border-color-primary); overflow: hidden; }
.lsc-bar i { display: block; height: 100%; border-radius: 999px; }
.lsc-bar i.up { background: #EF4444; }
.lsc-bar i.down { background: #22C55E; }
.lsc-effect { text-align: right; font-weight: 700; font-variant-numeric: tabular-nums; }
.lsc-effect.up { color: #DC2626; }
.lsc-effect.down { color: #16A34A; }
.lsc-foot { font-size: 11.5px; color: var(--body-text-color-subdued); margin-top: 10px; }

.lsc-memo { font-size: 15px; line-height: 1.6; color: var(--body-text-color); border-left: 3px solid #1D4E89;
  padding: 2px 0 2px 14px; }
.lsc-rec { margin-top: 14px; display: flex; align-items: center; gap: 8px; font-size: 13px; color: var(--body-text-color-subdued); }
.lsc-rec .lsc-pill { margin-left: 0; }

.lsc-footer { text-align: center; font-size: 12px; color: var(--body-text-color-subdued); padding: 8px 0 4px; }
"""

HEADER = f"""
<div class="lsc-hero">
  <div class="lsc-brand">
    <div class="lsc-logo">LS</div>
    <div><div class="lsc-title">{TITLE}</div><div class="lsc-sub">AI-assisted credit risk triage for consumer lending</div></div>
  </div>
  <p class="lsc-lead">{DESCRIPTION}</p>
  <div class="lsc-flow">
    <span>① Risk model: calibrated gradient boosting</span>
    <span>② Credit memo: Gemini</span>
    <span>③ Human review: grey zone and exceptions</span>
  </div>
</div>
"""

FOOTER = (
    '<div class="lsc-footer">Decision support only: a credit analyst makes the final decision. '
    "Prototype trained on public Lending Club data (US, 2007 to 2018). No personal data is stored.</div>"
)


# --- App tab -----------------------------------------------------------------

def empty(text: str) -> str:
    return f'<div class="lsc-empty">{text}</div>'


def decision_html(record: dict) -> str:
    """The outcome banner: what happens to this case, why, and what it cost."""
    a, b = record["outputs"]["component_a"], record["outputs"]["component_b"]
    reasons = b.get("review_reasons", [])
    if record["review"]:
        kind, title = "review", "Sent to an analyst for review"
        detail = "".join(f'<span class="lsc-reason">{html.escape(REVIEW_LABELS.get(r, r))}</span>' for r in reasons)
    else:
        kind = b.get("recommendation", a.get("band", "review"))
        title = f"{BAND_LABELS.get(kind, kind.title())}: no analyst review needed"
        detail = '<span class="lsc-note">Score, policy band and memo agree. Handled automatically, with a routine spot check.</span>'
    metrics = []
    if "probability_default" in a:
        metrics.append((f"{a['probability_default']:.1%}", "Probability of default"))
    metrics += [(f"{record['latency_s']:.1f} s", "Latency"), (f"{record['tokens']}", "Tokens"),
                (f"€{record['cost_eur']:.4f}", "Cost")]
    boxes = "".join(f'<div class="lsc-metric"><b>{v}</b><span>{k}</span></div>' for v, k in metrics)
    return (
        f'<div class="lsc-decision {kind}"><div><div class="lsc-eyebrow">Outcome</div>'
        f'<div class="lsc-decision-title">{title}</div><div class="lsc-reasons">{detail}</div></div>'
        f'<div class="lsc-metrics">{boxes}</div></div>'
    )


def risk_card(a: dict) -> str:
    """Component A's output: probability, where it sits on the policy scale, and the top drivers."""
    head = '<div class="lsc-card-head"><span class="lsc-step">A</span>Risk model<span class="lsc-muted">Calibrated gradient boosting</span></div>'
    if "error" in a:
        return (f'<div class="lsc-card">{head}<div class="lsc-decision-title">Not scored</div>'
                f'<div class="lsc-note">The model was not run: {html.escape(a["error"])}.</div></div>')

    p, band = a["probability_default"], a["band"]
    approve, decline = pipeline.APPROVE_BELOW, pipeline.DECLINE_ABOVE

    def pos(x: float) -> float:
        return 100 * min(x, SCALE_MAX) / SCALE_MAX

    scale = (
        '<div class="lsc-scale">'
        f'<div class="lsc-zone approve" style="width:{pos(approve):.1f}%"></div>'
        f'<div class="lsc-zone review" style="width:{pos(decline) - pos(approve):.1f}%"></div>'
        f'<div class="lsc-zone decline" style="width:{100 - pos(decline):.1f}%"></div>'
        f'<div class="lsc-marker" style="left:{pos(p):.1f}%" title="This application: {p:.1%}"></div>'
        f'<div class="lsc-avg" style="left:{pos(PORTFOLIO_AVG):.1f}%">avg {PORTFOLIO_AVG:.0%}</div>'
        '</div>'
        '<div class="lsc-scale-labels">'
        f'<span style="left:0%;transform:none">0%</span>'
        f'<span style="left:{pos(approve):.1f}%">{approve:.0%}</span>'
        f'<span style="left:{pos(decline):.1f}%">{decline:.0%}</span>'
        f'<span style="left:100%;transform:translateX(-100%)">{SCALE_MAX:.0%}+</span>'
        '</div>'
    )

    biggest = max((abs(d["effect_pp"]) for d in a["drivers"]), default=1) or 1
    rows = []
    for d in a["drivers"]:
        value = f"{d['value']:g}" if isinstance(d["value"], float) else str(d["value"])
        direction = "up" if d["effect_pp"] > 0 else "down"
        verb = "raises risk" if d["effect_pp"] > 0 else "lowers risk"
        rows.append(
            f'<div class="lsc-driver"><div>{FEATURE_LABELS.get(d["feature"], d["feature"])}'
            f'<small>{html.escape(value)} · {verb}</small></div>'
            f'<div class="lsc-bar"><i class="{direction}" style="width:{100 * abs(d["effect_pp"]) / biggest:.0f}%"></i></div>'
            f'<div class="lsc-effect {direction}">{d["effect_pp"]:+.1f} pp</div></div>'
        )

    return (
        f'<div class="lsc-card">{head}'
        f'<div class="lsc-pd"><span class="lsc-pd-value">{p:.1%}</span>'
        f'<span class="lsc-pd-label">probability of default</span>'
        f'<span class="lsc-pill {band}">{BAND_LABELS.get(band, band)} band</span></div>'
        f'{scale}'
        f'<div class="lsc-drivers-title">What drives this score</div>{"".join(rows)}'
        '<div class="lsc-foot">Effect: change in the probability, in percentage points, compared with typical applicants. '
        f'Policy: approve below {approve:.0%}, decline at {decline:.0%} or above, analyst review in between.</div>'
        '</div>'
    )


def memo_card(record: dict) -> str:
    """Component B's output: the memo and its recommendation."""
    b = record["outputs"]["component_b"]
    version = record["versions"].get("component_b", "")
    head = f'<div class="lsc-card-head"><span class="lsc-step">B</span>Credit memo<span class="lsc-muted">{html.escape(version)}</span></div>'
    rec = b.get("recommendation", "review")
    return (
        f'<div class="lsc-card">{head}<div class="lsc-memo">{html.escape(b["reply"])}</div>'
        f'<div class="lsc-rec">Memo recommendation <span class="lsc-pill {rec}">{BAND_LABELS.get(rec, rec.title())}</span></div>'
        '</div>'
    )


def on_run(raw_input):
    if raw_input is None or not str(raw_input).strip():
        raise gr.Error("Paste a loan application first.")
    record = serve(raw_input)
    a = record["outputs"]["component_a"]
    return a, memo_card(record), decision_html(record), record["id"], risk_card(a)


def on_feedback(request_id, value):
    if not request_id:
        gr.Warning("Run a request first.")
        return
    logbook.log_feedback(request_id, value)
    gr.Info("Thanks for the feedback.")


# --- Monitoring tab ----------------------------------------------------------

def on_refresh():
    logs = logbook.load()
    reference = monitor.load_reference()
    fired = monitor.alerts(logs, reference) if not logs.empty else []
    if reference is None:
        alert_text = "No reference set yet: run `uv run python main.py reference` and commit `monitoring/`."
    elif fired:
        alert_text = "### 🚨 Alerts\n" + "\n".join(f"- {message}" for message in fired)
    else:
        alert_text = "### ✅ No alerts"
    if reference is not None and len(logs) >= monitor.MIN_WINDOW:
        drift_table = monitor.drift(reference, monitor.live_features(logs))
    else:
        drift_table = monitor.drift(reference, reference.head(0)) if reference is not None else None
    return alert_text, monitor.summary(logs), monitor.quality(logs), drift_table


with gr.Blocks(title=TITLE) as demo:
    gr.HTML(HEADER)
    if missing := env.missing():
        gr.HTML(f'<div class="lsc-warn"><b>Missing environment variables:</b> {", ".join(missing)}. See SETUP.md.</div>')

    with gr.Tab("App"):
        request_id = gr.State("")
        gr.HTML('<div class="lsc-section">New application</div>')
        raw_input = gr.Textbox(
            label="Loan application (one line)",
            info="Fields: loan_amnt, term, int_rate, grade, annual_inc, dti, emp_length, home_ownership, purpose. Any order, separated by semicolons.",
            placeholder="loan_amnt=12000; term=36; int_rate=13.5; grade=C; annual_inc=52000; dti=18.2; emp_length=3; home_ownership=RENT; purpose=debt_consolidation",
            lines=2,
        )
        with gr.Row(equal_height=True):
            gr.Examples(
                examples=[
                    ["loan_amnt=8000; term=36; int_rate=7.5; grade=A; annual_inc=95000; dti=8.0; emp_length=8; home_ownership=MORTGAGE; purpose=credit_card"],
                    ["loan_amnt=24000; term=60; int_rate=12.3; grade=C; annual_inc=150000; dti=15.1; emp_length=0; home_ownership=RENT; purpose=debt_consolidation"],
                    ["loan_amnt=20000; term=60; int_rate=24.9; grade=F; annual_inc=32000; dti=32.0; emp_length=1; home_ownership=RENT; purpose=small_business"],
                    ["what is the weather in Madrid tomorrow?"],
                ],
                example_labels=["Low risk · grade A", "Grey zone · grade C, 60 months", "High risk · grade F",
                                "Out of scope · not an application"],
                inputs=raw_input,
                label="Fictional examples",
            )
        run_button = gr.Button("Screen application", variant="primary", size="lg")

        gr.HTML('<div class="lsc-section">Result</div>')
        status = gr.HTML(empty("Screen an application to see the outcome, the risk score and the credit memo."))
        with gr.Row(equal_height=True):
            risk = gr.HTML(empty("A · Risk model"))
            out_b = gr.HTML(empty("B · Credit memo"))
        with gr.Row():
            gr.HTML('<div class="lsc-note" style="padding-top:8px">Was this memo useful for your decision?</div>')
            up = gr.Button("👍 Useful", size="sm", variant="secondary", scale=0, min_width=110)
            down = gr.Button("👎 Not useful", size="sm", variant="secondary", scale=0, min_width=130)
        with gr.Accordion("Technical details: raw model output (JSON)", open=False):
            out_a = gr.JSON(label="Component A: risk model")
        run_button.click(on_run, raw_input, [out_a, out_b, status, request_id, risk], api_name="run")
        up.click(lambda rid: on_feedback(rid, +1), request_id, None, api_name=False)
        down.click(lambda rid: on_feedback(rid, -1), request_id, None, api_name=False)

    with gr.Tab("Monitoring"):
        refresh = gr.Button("Refresh", size="sm", variant="secondary")
        alert_box = gr.Markdown()
        summary_table = gr.Dataframe(label="Summary", interactive=False)
        quality_plot = gr.LinePlot(x="time", y="value", color="signal", label="Quality over time", height=300)
        drift_table = gr.Dataframe(label=f"Drift: PSI of the last {monitor.WINDOW} requests against the reference set", interactive=False)
        gr.Markdown(f"<small>{LOG_TARGET}</small>")
        outputs = [alert_box, summary_table, quality_plot, drift_table]
        refresh.click(on_refresh, None, outputs, api_name=False)
        demo.load(on_refresh, None, outputs, api_name=False)

    gr.HTML(FOOTER)


if __name__ == "__main__":
    # Render gives the port in $PORT; locally it is 7860.
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)), theme=THEME, css=CSS)
