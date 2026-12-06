import base64
import csv
import html
import io
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from vtf.agents.economy import load_ledger, verify_ledger_consistency
from vtf.agents.messages import AnalysisReport, ModelRunSummary
from vtf.config import RunConfig
from vtf.schemas import ModelResponse, Task, Verdict, read_jsonl
from vtf.secrets.redact import redact_structure, redact_text
from vtf.stats import (
    CellStat,
    DiagnosisReport,
    McNemarResult,
    ModelDiagnosis,
    SanityCheckReport,
    classify_task_error,
    compare_all_models_mcnemar,
    compute_cell_stats,
    sample_status_for,
    wilson_confidence_interval,
)


class RunMeta(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    schema_version: str = "1.0"
    run_id: str
    run_kind: Literal["benchmark", "pipeline", "diagnosis"]
    created_at: str
    seed: int
    n_tasks: int = Field(ge=0)
    models: list[str]
    families: list[str] | None = None
    skills: list[str] | None = None
    difficulty_preset: str | None = None
    knobs: dict[str, Any] = Field(default_factory=dict)
    agent_mode: str | None = None
    economy_enabled: bool = False
    artifacts: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class GeneratedReportArtifacts:
    run_dir: Path
    report_html_path: Path
    summary_csv_path: Path
    tasks_csv_path: Path
    bundle_json_path: Path
    html_bytes: int
    failure_examples_embedded: int


def save_run_meta(run_dir: Path, meta: RunMeta) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "run_meta.json"
    safe = redact_structure(meta.model_dump(mode="json"))
    path.write_text(json.dumps(safe, indent=2, allow_nan=False), encoding="utf-8")
    return path


def load_run_meta(run_dir: Path) -> RunMeta | None:
    path = run_dir / "run_meta.json"
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    return RunMeta.model_validate(raw)


def resolve_run_dir(run_id_or_path: str | Path, *, runs_dir: Path | None = None) -> Path:
    candidate = Path(run_id_or_path)
    if candidate.exists() and candidate.is_dir():
        return candidate
    base = runs_dir or RunConfig().runs_dir
    resolved = base / str(run_id_or_path)
    if resolved.exists() and resolved.is_dir():
        return resolved
    raise FileNotFoundError(
        f"Run directory not found for {run_id_or_path!r} (checked {candidate} and {resolved})"
    )


def _encode_thumbnail_data_uri(
    image_path: Path,
    *,
    max_width: int = 360,
    embed_all: bool = False,
) -> str | None:
    if not image_path.exists():
        return None
    if embed_all:
        raw = image_path.read_bytes()
        encoded = base64.b64encode(raw).decode("ascii")
        return f"data:image/png;base64,{encoded}"
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        if rgb.width > max_width:
            new_h = max(1, int(round(rgb.height * (max_width / rgb.width))))
            rgb = rgb.resize((max_width, new_h), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=70, optimize=True)
        encoded = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"


def _render_svg_bar_chart(
    title: str,
    rows: Sequence[tuple[str, float, int, str]],
    *,
    bar_color: str = "#2563eb",
) -> str:
    if not rows:
        return f"<div class='card'><h3>{html.escape(title)}</h3><p>No data.</p></div>"
    row_h = 28
    top_pad = 12
    label_w = 180
    bar_max_w = 290
    right_pad = 150
    width = label_w + bar_max_w + right_pad
    height = top_pad * 2 + len(rows) * row_h

    bars: list[str] = []
    for idx, (label, acc, total, status) in enumerate(rows):
        y = top_pad + idx * row_h
        clamped = max(0.0, min(1.0, acc))
        fill_w = max(2, int(round(clamped * bar_max_w)))
        safe_label = html.escape(label[:26])
        stat_text = f"{clamped * 100:.1f}% (n={total}, {status})"
        bars.append(
            f"<text x='4' y='{y + 16}' font-size='12' fill='#1e293b'>{safe_label}</text>"
            f"<rect x='{label_w}' y='{y + 4}' width='{bar_max_w}' height='16' "
            f"rx='3' fill='#e2e8f0'/>"
            f"<rect x='{label_w}' y='{y + 4}' width='{fill_w}' height='16' "
            f"rx='3' fill='{bar_color}'/>"
            f"<text x='{label_w + bar_max_w + 8}' y='{y + 16}' font-size='11' "
            f"fill='#334155'>{html.escape(stat_text)}</text>"
        )
    svg = (
        f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {width} {height}' "
        f"style='width:100%;max-width:{width}px;height:auto'>"
        + "".join(bars)
        + "</svg>"
    )
    return f"<div class='card'><h3>{html.escape(title)}</h3>{svg}</div>"


def _synthesize_summaries(
    responses: list[ModelResponse],
    verdicts: list[Verdict],
) -> tuple[list[ModelRunSummary], dict[str, list[Verdict]]]:
    resp_by_key: dict[tuple[str, str], ModelResponse] = {}
    for r in responses:
        if r.task_id:
            resp_by_key[(f"{r.provider}:{r.model_id}", r.task_id)] = r

    verdicts_by_model: dict[str, list[Verdict]] = {}
    for v in verdicts:
        spec = f"{v.provider}:{v.model_id}"
        verdicts_by_model.setdefault(spec, []).append(v)

    summaries: list[ModelRunSummary] = []
    for spec in sorted(verdicts_by_model):
        vs = verdicts_by_model[spec]
        total = len(vs)
        correct = sum(1 for v in vs if v.outcome == "correct")
        incorrect = sum(1 for v in vs if v.outcome == "incorrect")
        refused = sum(1 for v in vs if v.outcome == "refused")
        unparseable = sum(1 for v in vs if v.outcome == "unparseable")
        error = sum(1 for v in vs if v.outcome == "error")
        cost = 0.0
        lat_sum = 0.0
        lat_n = 0
        for v in vs:
            matched_resp = resp_by_key.get((spec, v.task_id))
            if matched_resp is not None:
                if not matched_resp.cached and matched_resp.cost_usd:
                    cost += matched_resp.cost_usd
                lat_sum += matched_resp.latency_ms
                lat_n += 1
        summaries.append(
            ModelRunSummary(
                model_spec=spec,
                total=total,
                correct=correct,
                incorrect=incorrect,
                refused=refused,
                unparseable=unparseable,
                error=error,
                accuracy=round(correct / total, 4) if total else 0.0,
                total_cost_usd=round(cost, 6),
                avg_latency_ms=round(lat_sum / lat_n, 3) if lat_n else 0.0,
            )
        )
    return summaries, verdicts_by_model


def _load_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    return raw if isinstance(raw, dict) else None


def build_run_report(
    run_id_or_path: str | Path,
    *,
    runs_dir: Path | None = None,
    out_path: Path | None = None,
    embed_all: bool = False,
    max_failures: int = 10,
) -> GeneratedReportArtifacts:
    run_dir = resolve_run_dir(run_id_or_path, runs_dir=runs_dir)
    meta = load_run_meta(run_dir)

    tasks = read_jsonl(run_dir / "tasks.jsonl", Task)
    responses = read_jsonl(run_dir / "responses.jsonl", ModelResponse)
    verdicts = read_jsonl(run_dir / "verdicts.jsonl", Verdict)

    analysis_raw = _load_optional_json(run_dir / "analysis.json")
    analysis: AnalysisReport | None = (
        AnalysisReport.model_validate(analysis_raw) if analysis_raw is not None else None
    )
    sanity_raw = _load_optional_json(run_dir / "sanity_report.json")
    sanity: SanityCheckReport | None = (
        SanityCheckReport.model_validate(sanity_raw)
        if sanity_raw is not None
        else (analysis.sanity_report if analysis is not None else None)
    )
    diagnosis_raw = _load_optional_json(run_dir / "diagnosis.json")
    diagnosis_report: DiagnosisReport | None = (
        DiagnosisReport.model_validate(diagnosis_raw)
        if diagnosis_raw is not None
        else (analysis.diagnosis_report if analysis is not None else None)
    )
    planted_raw = _load_optional_json(run_dir / "planted_report.json") or _load_optional_json(
        run_dir / "planted_corpus" / "planted_report.json"
    )

    ledger_path = run_dir / "ledger.jsonl"
    ledger_entries = load_ledger(ledger_path) if ledger_path.exists() else []
    ledger_ok, ledger_mismatches = (
        verify_ledger_consistency(ledger_path) if ledger_path.exists() else (True, {})
    )

    if analysis is not None:
        summaries = analysis.summaries
        _, verdicts_by_model = _synthesize_summaries(responses, verdicts)
        cell_stats: list[CellStat] = (
            analysis.cell_stats
            if analysis.cell_stats
            else compute_cell_stats(tasks, verdicts_by_model)
        )
        mcnemar: list[McNemarResult] = (
            analysis.mcnemar_comparisons
            if analysis.mcnemar_comparisons
            else compare_all_models_mcnemar(tasks, verdicts_by_model)
        )
        model_diagnoses: list[ModelDiagnosis] = analysis.model_diagnoses
        economy_summary = analysis.economy_summary
        economy_comparison = analysis.economy_comparison
    else:
        summaries, verdicts_by_model = _synthesize_summaries(responses, verdicts)
        cell_stats = compute_cell_stats(tasks, verdicts_by_model)
        mcnemar = compare_all_models_mcnemar(tasks, verdicts_by_model)
        model_diagnoses = []
        economy_summary = None
        economy_comparison = None

    task_by_id = {t.task_id: t for t in tasks}
    run_id = meta.run_id if meta is not None else run_dir.name
    created_at = meta.created_at if meta is not None else datetime.now(UTC).isoformat()
    schema_version = meta.schema_version if meta is not None else "1.0"

    exports_dir = run_dir / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    summary_csv_path = exports_dir / "summary.csv"
    with summary_csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "model_spec",
                "total",
                "correct",
                "incorrect",
                "refused",
                "unparseable",
                "error",
                "accuracy",
                "ci_low",
                "ci_high",
                "sample_status",
                "total_cost_usd",
                "avg_latency_ms",
            ]
        )
        for s in summaries:
            ci_lo, ci_hi = wilson_confidence_interval(s.correct, s.total)
            writer.writerow(
                [
                    s.model_spec,
                    s.total,
                    s.correct,
                    s.incorrect,
                    s.refused,
                    s.unparseable,
                    s.error,
                    f"{s.accuracy:.4f}",
                    f"{ci_lo:.4f}",
                    f"{ci_hi:.4f}",
                    sample_status_for(s.total),
                    f"{s.total_cost_usd:.6f}",
                    f"{s.avg_latency_ms:.3f}",
                ]
            )

    tasks_csv_path = exports_dir / "tasks_results.csv"
    with tasks_csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "task_id",
                "model_spec",
                "family",
                "skill",
                "answer_type",
                "expected_answer",
                "parsed_answer",
                "outcome",
                "correct",
                "error_taxonomy",
                "n_items",
                "min_gap_pct",
            ]
        )
        for v in verdicts:
            task = task_by_id.get(v.task_id)
            err_cat = classify_task_error(task, v) if task is not None else None
            diff = task.difficulty if task is not None else {}
            writer.writerow(
                [
                    v.task_id,
                    f"{v.provider}:{v.model_id}",
                    task.family if task is not None else "",
                    task.skill if task is not None else "",
                    task.answer_type if task is not None else "",
                    str(v.expected_answer),
                    "" if v.parsed_answer is None else str(v.parsed_answer),
                    v.outcome,
                    v.correct,
                    err_cat or "",
                    diff.get("n_items", ""),
                    diff.get("min_gap_pct", ""),
                ]
            )

    failure_cards_data: list[dict[str, Any]] = []
    failing_verdicts = [v for v in verdicts if not v.correct]
    chosen_failures = failing_verdicts if embed_all else failing_verdicts[: max(0, max_failures)]
    for v in chosen_failures:
        task = task_by_id.get(v.task_id)
        if task is None:
            continue
        img_uri = _encode_thumbnail_data_uri(run_dir / task.image_path, embed_all=embed_all)
        failure_label: str = classify_task_error(task, v) or v.outcome
        failure_cards_data.append(
            {
                "task_id": v.task_id,
                "model": f"{v.provider}:{v.model_id}",
                "family": task.family,
                "skill": task.skill,
                "question": redact_text(task.question),
                "expected": str(v.expected_answer),
                "parsed": "" if v.parsed_answer is None else str(v.parsed_answer),
                "outcome": v.outcome,
                "error_taxonomy": failure_label,
                "raw_text": redact_text(v.raw_text[:240]),
                "image_uri": img_uri,
            }
        )

    bundle_payload = redact_structure(
        {
            "run_meta": meta.model_dump(mode="json") if meta is not None else None,
            "run_id": run_id,
            "schema_version": schema_version,
            "summaries": [s.model_dump(mode="json") for s in summaries],
            "cell_stats": [c.model_dump(mode="json") for c in cell_stats],
            "mcnemar_comparisons": [m.model_dump(mode="json") for m in mcnemar],
            "sanity_report": sanity.model_dump(mode="json") if sanity is not None else None,
            "economy_summary": (
                {k: v.model_dump(mode="json") for k, v in economy_summary.items()}
                if economy_summary is not None
                else None
            ),
            "economy_comparison": (
                economy_comparison.model_dump(mode="json")
                if economy_comparison is not None
                else None
            ),
            "planted_error_report": planted_raw,
            "diagnosis_report": (
                diagnosis_report.model_dump(mode="json")
                if diagnosis_report is not None
                else None
            ),
            "model_diagnoses": [d.model_dump(mode="json") for d in model_diagnoses],
            "ledger_summary": {
                "entries": len(ledger_entries),
                "balanced": ledger_ok,
                "mismatches": ledger_mismatches,
            },
            "sampled_failures": [
                {k: val for k, val in item.items() if k != "image_uri"}
                for item in failure_cards_data
            ],
        }
    )
    bundle_json_path = exports_dir / "report_bundle.json"
    bundle_json_path.write_text(
        json.dumps(bundle_payload, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    skill_rows = [
        (c.label, c.accuracy, c.total, c.sample_status)
        for c in cell_stats
        if c.group == "skill"
    ]
    family_rows = [
        (c.label, c.accuracy, c.total, c.sample_status)
        for c in cell_stats
        if c.group == "family"
    ]
    diff_rows: list[tuple[str, float, int, str]] = []
    tier_counts: dict[str, tuple[int, int]] = {}
    for v in verdicts:
        task = task_by_id.get(v.task_id)
        if task is None:
            continue
        gap = task.difficulty.get("min_gap_pct")
        if isinstance(gap, int | float) and gap <= 4.0:
            tier = "hard (gap<=4%)"
        elif isinstance(gap, int | float) and gap <= 10.0:
            tier = "medium (4<gap<=10%)"
        else:
            tier = "easy (gap>10%)"
        ok_c, tot_c = tier_counts.get(tier, (0, 0))
        tier_counts[tier] = (ok_c + (1 if v.correct else 0), tot_c + 1)
    for tier_name, (ok_c, tot_c) in sorted(tier_counts.items()):
        diff_rows.append(
            (tier_name, ok_c / tot_c if tot_c else 0.0, tot_c, sample_status_for(tot_c))
        )

    leaderboard_rows_html = ""
    for s in summaries:
        ci_lo, ci_hi = wilson_confidence_interval(s.correct, s.total)
        status_str = sample_status_for(s.total)
        leaderboard_rows_html += (
            "<tr>"
            f"<td>{html.escape(s.model_spec)}</td>"
            f"<td>{s.total}</td>"
            f"<td>{s.correct}</td>"
            f"<td>{s.incorrect}</td>"
            f"<td>{s.refused}</td>"
            f"<td>{s.unparseable}</td>"
            f"<td>{s.error}</td>"
            f"<td><b>{s.accuracy * 100:.1f}%</b></td>"
            f"<td>[{ci_lo * 100:.1f}%, {ci_hi * 100:.1f}%]</td>"
            f"<td>{html.escape(status_str)}</td>"
            f"<td>{s.avg_latency_ms:.1f} ms</td>"
            f"<td>${s.total_cost_usd:.4f}</td>"
            "</tr>"
        )

    if sanity is not None:
        sanity_badge = "PASS (VALID)" if sanity.valid else "BLOCKED (INVALID)"
        sanity_class = "badge-ok" if sanity.valid else "badge-fail"
        base_rows = "".join(
            "<tr>"
            f"<td>{html.escape(b.baseline)}</td>"
            f"<td>{html.escape(b.mode)}</td>"
            f"<td>{b.total}</td>"
            f"<td>{b.accuracy * 100:.1f}%</td>"
            f"<td>{b.expected_chance * 100:.1f}%</td>"
            f"<td>{html.escape(b.sample_status)}</td>"
            f"<td>{'PASS' if b.passed else html.escape(b.component_to_investigate or 'FAIL')}</td>"
            "</tr>"
            for b in sanity.baselines
        )
        sanity_html = (
            f"<div class='card'><h2>Sanity & Self-Validation "
            f"<span class='badge {sanity_class}'>{sanity_badge}</span></h2>"
            "<table><tr><th>Baseline</th><th>Mode</th><th>N</th><th>Acc</th>"
            "<th>Chance</th><th>Sample Status</th><th>Outcome</th></tr>"
            f"{base_rows}</table></div>"
        )
    else:
        sanity_html = (
            "<div class='card'><h2>Sanity & Self-Validation</h2>"
            "<p>No sanity_report.json recorded for this run.</p></div>"
        )

    economy_html = ""
    if economy_summary or ledger_entries or economy_comparison:
        acct_rows = ""
        if economy_summary:
            acct_rows = "".join(
                "<tr>"
                f"<td>{html.escape(name)}</td>"
                f"<td>{acct.credits:.1f}</td>"
                f"<td>{acct.reputation:.2f}</td>"
                f"<td>{html.escape(acct.status)}</td>"
                f"<td>{acct.rewards_earned}</td>"
                f"<td>{acct.penalties_incurred}</td>"
                f"<td>{acct.self_reports}</td>"
                f"<td>{acct.suspensions_count}</td>"
                "</tr>"
                for name, acct in sorted(economy_summary.items())
            )
        comp_html = ""
        if economy_comparison is not None:
            wo_bad = economy_comparison.without_economy.bad_item_rate
            wi_bad = economy_comparison.with_economy.bad_item_rate
            comp_html = (
                f"<p><b>With vs Without Economy:</b> without={wo_bad:.1%} "
                f"bad rate, with={wi_bad:.1%}, "
                f"reduction={economy_comparison.bad_rate_reduction:.1%}, "
                f"ledger_balanced={economy_comparison.ledger_balanced}</p>"
            )
        economy_html = (
            "<div class='card'><h2>Economy & Accountability Summary</h2>"
            f"<p>Ledger entries: {len(ledger_entries)} | Balanced: {ledger_ok}</p>"
            f"{comp_html}"
            + (
                "<table><tr><th>Agent</th><th>Credits</th><th>Reputation</th><th>Status</th>"
                "<th>Rewards</th><th>Penalties</th><th>Self-Reports</th><th>Suspensions</th></tr>"
                f"{acct_rows}</table>"
                if acct_rows
                else ""
            )
            + "</div>"
        )

    planted_html = ""
    if planted_raw is not None:
        catch_pct = float(planted_raw.get("catch_rate", 0.0)) * 100
        fa_pct = float(planted_raw.get("false_alarm_rate", 0.0)) * 100
        planted_html = (
            "<div class='card'><h2>Planted-Error Supervisor Evaluation</h2>"
            f"<p>Catch Rate: <b>{catch_pct:.1f}%</b> "
            f"({planted_raw.get('caught', 0)}/{planted_raw.get('total_planted', 0)}) | "
            f"False Alarm Rate: <b>{fa_pct:.1f}%</b></p>"
            "</div>"
        )

    diag_list = (
        diagnosis_report.model_diagnoses
        if diagnosis_report is not None and diagnosis_report.model_diagnoses
        else model_diagnoses
    )
    diag_html = ""
    if diag_list or mcnemar:
        findings_blocks = "".join(
            "<div class='subcard'>"
            f"<h4>{html.escape(d.model_spec)} "
            f"(Acc {d.overall_accuracy * 100:.1f}%, n={d.total_tasks})</h4>"
            f"<p>Error Taxonomy: {html.escape(json.dumps(d.error_taxonomy or {}))}</p>"
            "<ul>"
            + "".join(f"<li>{html.escape(f)}</li>" for f in d.actionable_findings)
            + "</ul></div>"
            for d in diag_list
        )
        mc_rows = "".join(
            "<tr>"
            f"<td>{html.escape(m.model_a)} vs {html.escape(m.model_b)}</td>"
            f"<td>{html.escape(m.scope)}</td>"
            f"<td>{m.n_paired} ({html.escape(m.sample_status)})</td>"
            f"<td>{m.a_only_correct}/{m.b_only_correct}</td>"
            f"<td>{m.p_value:.4g}</td>"
            f"<td>{html.escape(m.favored_model or 'tie/ns')}</td>"
            "</tr>"
            for m in mcnemar
        )
        mc_table = (
            "<h3>Paired McNemar Significance Tests</h3>"
            "<table><tr><th>Pair</th><th>Scope</th><th>N (Status)</th>"
            "<th>Discordant (A/B)</th><th>p-value</th><th>Favored</th></tr>"
            f"{mc_rows}</table>"
            if mc_rows
            else ""
        )
        diag_html = (
            "<div class='card'><h2>Failure Diagnosis & Significance</h2>"
            f"{findings_blocks}{mc_table}</div>"
        )

    failures_html = ""
    if failure_cards_data:
        items_html = "".join(
            "<div class='failure-item'>"
            + (
                f"<img src='{item['image_uri']}' alt='{html.escape(item['task_id'])}'/>"
                if item["image_uri"]
                else "<div class='no-img'>Image missing</div>"
            )
            + "<div class='failure-meta'>"
            + f"<div><b>{html.escape(item['task_id'])}</b> | {html.escape(item['model'])} | "
            + f"{html.escape(item['family'])}/{html.escape(item['skill'])} | "
            + f"<span class='badge badge-fail'>{html.escape(item['error_taxonomy'])}</span></div>"
            + f"<p><b>Q:</b> {html.escape(item['question'])}</p>"
            + f"<p><b>Expected:</b> {html.escape(item['expected'])} | "
            + f"<b>Parsed:</b> {html.escape(item['parsed'])} | "
            + f"<b>Outcome:</b> {html.escape(item['outcome'])}</p>"
            + f"<p class='raw-snippet'><b>Raw:</b> {html.escape(item['raw_text'])}</p>"
            + "</div></div>"
            for item in failure_cards_data
        )
        failures_html = (
            f"<div class='card'><h2>Sampled Failure Cases ({len(failure_cards_data)} of "
            f"{len(failing_verdicts)} failures"
            f"{', embed-all' if embed_all else ', compressed thumbnails'})</h2>"
            f"{items_html}</div>"
        )

    meta_summary = (
        f"Run ID: <b>{html.escape(run_id)}</b> | Schema v{html.escape(schema_version)} | "
        f"Tasks: {len(tasks)} | Generated: {html.escape(created_at)}"
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Visual Task Factory Report — {html.escape(run_id)}</title>
<style>
body{{font-family:system-ui,sans-serif;background:#f8fafc;color:#0f172a;margin:0;padding:24px}}
.container{{max-width:1180px;margin:0 auto}}
.header{{background:#0f172a;color:#f8fafc;padding:20px 24px;border-radius:10px;margin-bottom:18px}}
.header h1{{margin:0 0 6px 0;font-size:22px}}
.card{{background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:18px;margin-bottom:16px}}
.subcard{{border-top:1px solid #e2e8f0;padding-top:10px;margin-top:10px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:16px}}
table{{width:100%;border-collapse:collapse;font-size:13px;margin-top:8px}}
th,td{{border-bottom:1px solid #e2e8f0;padding:8px 10px;text-align:left}}
th{{background:#f1f5f9;font-weight:600}}
.badge{{display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px;font-weight:600}}
.badge-ok{{background:#dcfce7;color:#166534}}
.badge-fail{{background:#fee2e2;color:#991b1b}}
.failure-item{{display:flex;gap:16px;border-top:1px solid #e2e8f0;padding:14px 0}}
.failure-item img{{max-width:300px;border:1px solid #cbd5e1;border-radius:6px}}
.failure-meta{{flex:1;font-size:13px}}
.raw-snippet{{color:#475569;font-family:monospace;font-size:12px;word-break:break-word}}
.no-img{{width:180px;height:120px;background:#f1f5f9;display:flex;
  align-items:center;justify-content:center;color:#64748b;border-radius:6px}}
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <h1>Visual Task Factory — Benchmark Report</h1>
    <div>{meta_summary}</div>
  </div>
  <div class="card">
    <h2>Leaderboard</h2>
    <table>
      <tr>
        <th>Model</th><th>N</th><th>OK</th><th>Wrong</th><th>Ref</th>
        <th>Unp</th><th>Err</th><th>Accuracy</th><th>95% CI</th>
        <th>Sample Status</th><th>Latency</th><th>Cost</th>
      </tr>
      {leaderboard_rows_html}
    </table>
  </div>
  {sanity_html}
  <div class="grid">
    {_render_svg_bar_chart("Accuracy by Skill", skill_rows, bar_color="#2563eb")}
    {_render_svg_bar_chart("Accuracy by Chart Family", family_rows, bar_color="#0f766e")}
    {_render_svg_bar_chart("Accuracy by Difficulty Gap", diff_rows, bar_color="#7c3aed")}
  </div>
  {diag_html}
  {planted_html}
  {economy_html}
  {failures_html}
</div>
</body>
</html>
"""
    report_html_path = out_path or (run_dir / "report.html")
    report_html_path.parent.mkdir(parents=True, exist_ok=True)
    report_html_path.write_text(html_doc, encoding="utf-8")

    return GeneratedReportArtifacts(
        run_dir=run_dir,
        report_html_path=report_html_path,
        summary_csv_path=summary_csv_path,
        tasks_csv_path=tasks_csv_path,
        bundle_json_path=bundle_json_path,
        html_bytes=len(html_doc.encode("utf-8")),
        failure_examples_embedded=len(failure_cards_data),
    )
