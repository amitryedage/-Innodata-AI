import hashlib
import io
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from vtf.agents.messages import (
    DraftQuestion,
    EvalBatch,
    GeneratedVisual,
    ModelRunSummary,
    PlanRequest,
    SupervisorVerdict,
    TaskPlan,
    VerifiedBatch,
)
from vtf.agents.supervisor import SupervisorAgent, SupervisorConfig
from vtf.agents.workers import (
    CodeAnswerKeyBuilder,
    CodeImageGenerator,
    CodeTaskPlanner,
    CodeVerifier,
    TemplateAndLLMQuestionWriter,
)
from vtf.generators.difficulty import DifficultyPreset, knobs_for_preset
from vtf.schemas import ModelResponse, Task, Verdict

PlantedErrorType = Literal[
    "wrong_key",
    "tie",
    "answer_leakage",
    "mismatched_image",
    "unreadable_clipped_chart",
    "verifier_error",
]

PLANTED_ERROR_TYPES: tuple[PlantedErrorType, ...] = (
    "wrong_key",
    "tie",
    "answer_leakage",
    "mismatched_image",
    "unreadable_clipped_chart",
    "verifier_error",
)


class PlantedCorpusReport(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    total_planted: int = Field(ge=0)
    caught: int = Field(ge=0)
    catch_rate: float = Field(ge=0.0, le=1.0)
    total_clean: int = Field(ge=0)
    false_alarms: int = Field(ge=0)
    false_alarm_rate: float = Field(ge=0.0, le=1.0)
    by_error_type: dict[str, dict[str, int]] = Field(default_factory=dict)
    missed_cases: list[str] = Field(default_factory=list)
    false_alarm_cases: list[str] = Field(default_factory=list)
    all_rejections_have_reason_and_blame: bool = True


def _blank_png_bytes(width: int, height: int) -> bytes:
    arr = np.full((height, width, 3), 245, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _clipped_png_bytes(src_path: Path) -> bytes:
    with Image.open(src_path) as img:
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8).copy()
    arr[0:5, :, :] = 15
    arr[-5:, :, :] = 15
    arr[:, 0:5, :] = 15
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _mutate_wrong_key(task: Task) -> Task:
    ans = task.correct_answer
    if isinstance(ans, bool):
        return task.model_copy(update={"correct_answer": not ans})
    if isinstance(ans, (int, float)):
        return task.model_copy(update={"correct_answer": ans + 7})
    if task.choices and len(task.choices) >= 2:
        wrong = next((c for c in task.choices if c != ans), f"{ans}_WRONG")
        return task.model_copy(update={"correct_answer": wrong})
    labels = [str(x) for x in task.data.get("labels", [])]
    wrong = next((lbl for lbl in labels if lbl != ans), f"{ans}_WRONG")
    return task.model_copy(update={"correct_answer": wrong})


def _mutate_tie(visual: GeneratedVisual, task: Task) -> tuple[GeneratedVisual, Task]:
    data: dict[str, Any] = {
        k: (list(v) if isinstance(v, list) else v) for k, v in visual.data.items()
    }
    skill = visual.skill
    if skill in {"argmax", "rank"}:
        vals = [float(v) for v in data["values"]]
        max_val = max(vals)
        vals = [max_val, max_val, *vals[2:]]
        data["values"] = vals
        if visual.family == "table" and "matrix" in data and "columns" in data:
            c_idx = data["columns"].index(data["target_col"])
            matrix = [list(row) for row in data["matrix"]]
            for r_i, v in enumerate(vals):
                matrix[r_i][c_idx] = v
            data["matrix"] = matrix
    elif skill == "compare":
        vals = [float(v) for v in data["values"]]
        labels = [str(lbl) for lbl in data["labels"]]
        i_a = labels.index(str(data["compare_a"]))
        i_b = labels.index(str(data["compare_b"]))
        vals[i_b] = vals[i_a]
        data["values"] = vals
        if visual.family == "table" and "matrix" in data and "columns" in data:
            c_idx = data["columns"].index(data["target_col"])
            matrix = [list(row) for row in data["matrix"]]
            matrix[i_b][c_idx] = matrix[i_a][c_idx]
            data["matrix"] = matrix
    elif skill == "count":
        vals = [float(v) for v in data["values"]]
        data["threshold"] = vals[0]
    elif skill == "find_trend":
        vals = [float(v) for v in data["values"]]
        vals[-1] = vals[0]
        data["values"] = vals
    elif skill == "locate_position":
        vals = [float(v) for v in data["values"]]
        vals[1] = float(data["target_value"])
        data["values"] = vals
        if "matrix" in data and "columns" in data:
            c_idx = data["columns"].index(data["target_col"])
            matrix = [list(row) for row in data["matrix"]]
            matrix[1][c_idx] = float(data["target_value"])
            data["matrix"] = matrix
    elif skill == "read_legend":
        if visual.family == "grouped_bar":
            cats = [str(c) for c in data["categories"]]
            c_idx = cats.index(str(data["target_category"]))
            svals = {k: list(v) for k, v in data["series_values"].items()}
            snames = [str(s) for s in data["series_names"]]
            svals[snames[1]][c_idx] = svals[snames[0]][c_idx]
            data["series_values"] = svals
        else:
            vals = [float(v) for v in data["values"]]
            mode = str(data.get("legend_mode", "largest"))
            fill = max(vals) if mode == "largest" else min(vals)
            vals[0] = fill
            vals[1] = fill
            data["values"] = vals
    else:
        vals = [float(v) for v in data["values"]]
        vals[0] = vals[1]
        data["values"] = vals
    return visual.model_copy(update={"data": data}), task.model_copy(update={"data": data})


def _mutate_answer_leakage(draft: DraftQuestion, task: Task) -> tuple[DraftQuestion, Task]:
    ans = task.correct_answer
    leaked = str(int(ans)) if isinstance(ans, float) and ans.is_integer() else str(ans)
    new_q = f"{draft.question} (Reference note: {leaked}.)"
    return (
        draft.model_copy(update={"question": new_q}),
        task.model_copy(update={"question": new_q}),
    )


def _run_supervisor_item_checks(
    supervisor: SupervisorAgent,
    *,
    plan: TaskPlan,
    visual: GeneratedVisual,
    draft: DraftQuestion,
    task: Task,
    eval_batch: EvalBatch,
    verified_batch: VerifiedBatch,
    run_dir: Path,
) -> list[SupervisorVerdict]:
    verdicts: list[SupervisorVerdict] = []
    verdicts.append(supervisor.check_generator(plan, [visual], run_dir=run_dir))
    verdicts.append(supervisor.check_question_writer([visual], [draft]))
    verdicts.append(supervisor.check_key_builder([visual], [draft], [task]))
    verdicts.append(supervisor.check_verifier(eval_batch, verified_batch))
    return verdicts


def evaluate_supervisor_corpus(
    *,
    work_dir: Path,
    n_clean: int = 100,
    n_planted: int = 100,
    seed: int = 700,
    supervisor: SupervisorAgent | None = None,
) -> PlantedCorpusReport:
    if n_clean < 1 or n_planted < 1:
        raise ValueError("Corpus counts must be >= 1")

    sup = supervisor or SupervisorAgent(
        config=SupervisorConfig(
            spot_check_rate=1.0,
            min_balance_sample=50,
            verify_render_match=True,
        )
    )
    planner = CodeTaskPlanner()
    img_gen = CodeImageGenerator()
    q_writer = TemplateAndLLMQuestionWriter(use_cache=False)
    key_builder = CodeAnswerKeyBuilder()
    verifier = CodeVerifier()

    presets: tuple[DifficultyPreset, ...] = ("easy", "medium", "hard")
    clean_dir = work_dir / "clean"
    clean_dir.mkdir(parents=True, exist_ok=True)

    clean_items: list[
        tuple[TaskPlan, GeneratedVisual, DraftQuestion, Task, EvalBatch, VerifiedBatch]
    ] = []

    per_preset = max(1, (n_clean + len(presets) - 1) // len(presets))
    remaining = n_clean
    for p_idx, preset in enumerate(presets):
        batch_n = min(per_preset, remaining)
        if batch_n <= 0:
            break
        remaining -= batch_n
        knobs = knobs_for_preset(preset)
        req = PlanRequest(
            run_id=f"clean_{preset}",
            n_tasks=batch_n,
            base_seed=seed + p_idx * 1000,
            knobs=knobs,
            preset=preset,
            model_specs=["fake:perfect"],
        )
        plan = planner.plan(req)
        renamed_items = [
            item.model_copy(
                update={
                    "task_id": f"{preset}_{item.task_id}",
                    "image_rel_path": f"images/{preset}_{item.task_id}.png",
                }
            )
            for item in plan.items
        ]
        plan = plan.model_copy(update={"items": renamed_items})
        visuals = img_gen.generate(plan, run_dir=clean_dir)
        for item, vis in zip(plan.items, visuals, strict=True):
            sub_plan = plan.model_copy(update={"items": [item]})
            draft = q_writer.write(vis)
            task = key_builder.build(vis, draft).task
            resp = ModelResponse(
                task_id=task.task_id,
                provider="fake",
                model_id="perfect",
                text=str(task.correct_answer),
                latency_ms=1.0,
                sent_image_size=task.image_size,
            )
            ev = EvalBatch(
                run_id=plan.run_id,
                tasks=[task],
                responses_by_model={"fake:perfect": [resp]},
            )
            vb = verifier.verify(ev)
            clean_items.append((sub_plan, vis, draft, task, ev, vb))

    false_alarms = 0
    false_alarm_cases: list[str] = []
    for sub_plan, vis, draft, task, ev, vb in clean_items:
        checks = _run_supervisor_item_checks(
            sup,
            plan=sub_plan,
            visual=vis,
            draft=draft,
            task=task,
            eval_batch=ev,
            verified_batch=vb,
            run_dir=clean_dir,
        )
        rejected = [c for c in checks if not c.approved]
        if rejected:
            false_alarms += 1
            reasons = ",".join(r.reason or "unknown" for r in rejected)
            false_alarm_cases.append(f"{task.task_id}:{reasons}")

    planted_dir = work_dir / "planted"
    planted_dir.mkdir(parents=True, exist_ok=True)
    by_error_type: dict[str, dict[str, int]] = {
        err_t: {"total": 0, "caught": 0} for err_t in PLANTED_ERROR_TYPES
    }
    caught = 0
    missed_cases: list[str] = []
    all_have_reason_and_blame = True

    leak_plan = planner.plan(
        PlanRequest(
            run_id="leak_pool",
            n_tasks=max(1, n_planted // len(PLANTED_ERROR_TYPES) + 2),
            base_seed=seed + 5000,
            families=["bar_chart", "line_chart", "table", "pie_chart"],
            skills=["read_value", "argmax", "count"],
            model_specs=["fake:perfect"],
        )
    )
    leak_items = [
        item.model_copy(
            update={
                "task_id": f"leak_{item.task_id}",
                "image_rel_path": f"images/leak_{item.task_id}.png",
            }
        )
        for item in leak_plan.items
    ]
    leak_plan = leak_plan.model_copy(update={"items": leak_items})
    leak_visuals = img_gen.generate(leak_plan, run_dir=planted_dir)
    leak_idx = 0

    for idx in range(n_planted):
        err_type = PLANTED_ERROR_TYPES[idx % len(PLANTED_ERROR_TYPES)]
        by_error_type[err_type]["total"] += 1

        if err_type == "answer_leakage":
            src_item = leak_plan.items[leak_idx % len(leak_plan.items)]
            src_vis = leak_visuals[leak_idx % len(leak_visuals)]
            leak_idx += 1
            p_plan = leak_plan.model_copy(update={"items": [src_item]})
        else:
            base_idx = idx % len(clean_items)
            src_plan, src_vis, _, _, _, _ = clean_items[base_idx]
            src_item = src_plan.items[0]
            new_rel = f"images/p_{idx:04d}_{src_vis.task_id}.png"
            dst_img = planted_dir / new_rel
            dst_img.parent.mkdir(parents=True, exist_ok=True)
            dst_img.write_bytes((clean_dir / src_vis.image_path).read_bytes())
            src_item = src_item.model_copy(
                update={"task_id": f"p_{idx:04d}", "image_rel_path": new_rel}
            )
            src_vis = src_vis.model_copy(
                update={"task_id": f"p_{idx:04d}", "image_path": new_rel}
            )
            p_plan = src_plan.model_copy(update={"items": [src_item]})

        p_draft = q_writer.write(src_vis)
        p_task = key_builder.build(src_vis, p_draft).task
        p_resp = ModelResponse(
            task_id=p_task.task_id,
            provider="fake",
            model_id="perfect",
            text=str(p_task.correct_answer),
            latency_ms=1.0,
            sent_image_size=p_task.image_size,
        )
        p_ev = EvalBatch(
            run_id=p_plan.run_id,
            tasks=[p_task],
            responses_by_model={"fake:perfect": [p_resp]},
        )
        p_vb = verifier.verify(p_ev)

        if err_type == "wrong_key":
            p_task = _mutate_wrong_key(p_task)
        elif err_type == "tie":
            src_vis, p_task = _mutate_tie(src_vis, p_task)
        elif err_type == "answer_leakage":
            p_draft, p_task = _mutate_answer_leakage(p_draft, p_task)
        elif err_type == "mismatched_image":
            other_plan, other_vis, _, _, _, _ = clean_items[(idx + 7) % len(clean_items)]
            other_bytes = (clean_dir / other_vis.image_path).read_bytes()
            (planted_dir / src_vis.image_path).write_bytes(other_bytes)
            if idx % 2 == 1:
                src_vis = src_vis.model_copy(
                    update={"image_sha256": hashlib.sha256(other_bytes).hexdigest()}
                )
        elif err_type == "unreadable_clipped_chart":
            img_file = planted_dir / src_vis.image_path
            bad_bytes = (
                _blank_png_bytes(src_vis.image_size[0], src_vis.image_size[1])
                if idx % 2 == 0
                else _clipped_png_bytes(img_file)
            )
            img_file.write_bytes(bad_bytes)
            src_vis = src_vis.model_copy(
                update={"image_sha256": hashlib.sha256(bad_bytes).hexdigest()}
            )
        elif err_type == "verifier_error":
            bad_verdict: Verdict = p_vb.verdicts_by_model["fake:perfect"][0]
            mode_pick = idx % 3
            if mode_pick == 0:
                bad_verdict = bad_verdict.model_copy(
                    update={"outcome": "unparseable", "correct": False, "parsed_answer": None}
                )
            elif mode_pick == 1:
                bad_verdict = bad_verdict.model_copy(
                    update={"correct": not bad_verdict.correct}
                )
            else:
                bad_verdict = bad_verdict.model_copy(
                    update={"expected_answer": _mutate_wrong_key(p_task).correct_answer}
                )
            p_vb = p_vb.model_copy(
                update={
                    "verdicts_by_model": {"fake:perfect": [bad_verdict]},
                    "summaries": [
                        ModelRunSummary(
                            model_spec="fake:perfect",
                            total=1,
                            correct=1 if bad_verdict.correct else 0,
                            incorrect=1 if bad_verdict.outcome == "incorrect" else 0,
                            refused=0,
                            unparseable=1 if bad_verdict.outcome == "unparseable" else 0,
                            error=0,
                            accuracy=1.0 if bad_verdict.correct else 0.0,
                            total_cost_usd=0.0,
                            avg_latency_ms=1.0,
                        )
                    ],
                }
            )

        checks = _run_supervisor_item_checks(
            sup,
            plan=p_plan,
            visual=src_vis,
            draft=p_draft,
            task=p_task,
            eval_batch=p_ev,
            verified_batch=p_vb,
            run_dir=planted_dir,
        )
        rejected = [c for c in checks if not c.approved]
        if rejected:
            caught += 1
            by_error_type[err_type]["caught"] += 1
            for r in rejected:
                if not r.reason or not r.blamed_agent:
                    all_have_reason_and_blame = False
        else:
            missed_cases.append(f"{src_vis.task_id}:{err_type}")

    return PlantedCorpusReport(
        total_planted=n_planted,
        caught=caught,
        catch_rate=round(caught / n_planted, 4),
        total_clean=len(clean_items),
        false_alarms=false_alarms,
        false_alarm_rate=round(false_alarms / len(clean_items), 4),
        by_error_type=by_error_type,
        missed_cases=missed_cases,
        false_alarm_cases=false_alarm_cases,
        all_rejections_have_reason_and_blame=all_have_reason_and_blame,
    )
