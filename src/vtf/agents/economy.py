import json
import math
import threading
import tomllib
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field

from vtf.agents.messages import (
    DETERMINISTIC_ONLY_ROLES,
    AgentAccountState,
    LedgerEntry,
)
from vtf.generators.difficulty import DifficultyKnobs, DifficultyPreset
from vtf.schemas import Task
from vtf.secrets.redact import redact_structure

if TYPE_CHECKING:
    from vtf.validation.planted_errors import PlantedCorpusReport

SeverityLevel = Literal["none", "low", "medium", "high", "critical"]

ECONOMY_WORKER_ROLES: frozenset[str] = frozenset(
    {"task_planner", "question_writer", "analyst_reporter"}
)
DETERMINISTIC_NON_ECONOMY_ROLES: frozenset[str] = DETERMINISTIC_ONLY_ROLES | frozenset(
    {"image_generator", "model_runner"}
)


class EconomyEscalationError(ValueError):
    def __init__(self, suspended_agents: list[str]) -> None:
        self.suspended_agents = list(suspended_agents)
        super().__init__(
            "Multiple LLM agents suspended simultaneously; human escalation required: "
            f"{self.suspended_agents}"
        )


class EconomyRewardsConfig(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    pass_check: float = Field(ge=0.0)
    diversity_bonus_hard: float = Field(ge=0.0)
    diversity_bonus_medium: float = Field(ge=0.0)
    diversity_bonus_multi_skill: float = Field(ge=0.0)
    supervisor_catch_bonus: float = Field(ge=0.0)


class EconomyPenaltiesConfig(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    low: float = Field(ge=0.0)
    medium: float = Field(ge=0.0)
    high: float = Field(ge=0.0)
    critical: float = Field(ge=0.0)
    self_report_discount: float = Field(ge=0.0, le=1.0)
    supervisor_missed_error: float = Field(ge=0.0)
    supervisor_false_alarm: float = Field(ge=0.0)


class EconomyReputationConfig(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    reward: float
    self_report: float
    penalty_low: float
    penalty_medium: float
    penalty_high: float
    penalty_critical: float


class EconomyConfig(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    initial_budget: float = Field(gt=0.0)
    initial_reputation: float = Field(ge=0.0, le=2.0)
    cooldown_turns: int = Field(ge=1)
    probation_budget: float = Field(gt=0.0)
    probation_turns: int = Field(ge=1)
    probation_spot_check_rate: float = Field(gt=0.0, le=1.0)
    max_simultaneous_suspensions: int = Field(ge=1)
    rewards: EconomyRewardsConfig
    penalties: EconomyPenaltiesConfig
    reputation_deltas: EconomyReputationConfig

    @classmethod
    def from_file(cls, path: Path) -> "EconomyConfig":
        if not path.is_file():
            raise FileNotFoundError(f"Economy config file not found: {path}")
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        return cls.model_validate(raw)


def _clamp_reputation(value: float) -> float:
    return round(max(0.0, min(2.0, value)), 4)


def load_ledger(ledger_path: Path) -> list[LedgerEntry]:
    if not ledger_path.exists():
        return []
    entries: list[LedgerEntry] = []
    with ledger_path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            text = raw.strip()
            if not text:
                continue
            try:
                entries.append(LedgerEntry.model_validate_json(text))
            except Exception as exc:
                raise ValueError(f"Invalid ledger entry in {ledger_path}:{line_no}: {exc}") from exc
    return sorted(entries, key=lambda item: item.seq)


def verify_ledger_consistency(ledger_path: Path) -> tuple[bool, dict[str, str]]:
    entries = load_ledger(ledger_path)
    running_credits: dict[str, float] = {}
    last_recorded: dict[str, float] = {}
    for entry in entries:
        running_credits[entry.agent] = round(
            running_credits.get(entry.agent, 0.0) + entry.delta_credits,
            6,
        )
        last_recorded[entry.agent] = round(entry.balance_after, 6)

    mismatches: dict[str, str] = {}
    for agent, computed in running_credits.items():
        recorded = last_recorded[agent]
        if not math.isclose(computed, recorded, abs_tol=1e-4):
            mismatches[agent] = f"sum(deltas)={computed} != balance_after={recorded}"
    return (not mismatches), mismatches


class EconomyEngine:
    def __init__(
        self,
        config: EconomyConfig,
        *,
        ledger_path: Path | None = None,
    ) -> None:
        self.config = config
        self._ledger_path = ledger_path
        self._lock = threading.Lock()
        self._seq = 0
        self._entries: list[LedgerEntry] = []
        self._accounts: dict[str, AgentAccountState] = {}
        self._suspensions_triggered = 0
        self._takeovers_triggered = 0
        self._probations_entered = 0

    @classmethod
    def from_config_file(
        cls,
        config_path: Path,
        *,
        ledger_path: Path | None = None,
    ) -> "EconomyEngine":
        return cls(EconomyConfig.from_file(config_path), ledger_path=ledger_path)

    @property
    def entries(self) -> list[LedgerEntry]:
        with self._lock:
            return list(self._entries)

    @property
    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "suspensions_triggered": self._suspensions_triggered,
                "takeovers_triggered": self._takeovers_triggered,
                "probations_entered": self._probations_entered,
            }

    def snapshot_accounts(self) -> dict[str, AgentAccountState]:
        with self._lock:
            return {k: v.model_copy() for k, v in self._accounts.items()}

    def account_for(self, agent: str) -> AgentAccountState | None:
        with self._lock:
            acct = self._accounts.get(agent)
            return acct.model_copy() if acct is not None else None

    def is_suspended(self, agent: str) -> bool:
        with self._lock:
            acct = self._accounts.get(agent)
            return acct is not None and acct.status == "suspended"

    def is_on_probation(self, agent: str) -> bool:
        with self._lock:
            acct = self._accounts.get(agent)
            return acct is not None and acct.status == "probation"

    def suspended_worker_agents(self) -> list[str]:
        with self._lock:
            return sorted(
                name
                for name, acct in self._accounts.items()
                if name in ECONOMY_WORKER_ROLES and acct.status == "suspended"
            )

    def required_spot_check_rate(self, default_rate: float) -> float:
        with self._lock:
            if any(
                acct.status == "probation"
                for name, acct in self._accounts.items()
                if name in ECONOMY_WORKER_ROLES
            ):
                return max(default_rate, self.config.probation_spot_check_rate)
            return default_rate

    def _append_entry(
        self,
        *,
        run_id: str,
        agent: str,
        event_type: Literal[
            "init",
            "reward",
            "diversity_reward",
            "penalty",
            "self_report",
            "suspension",
            "takeover",
            "cooldown_tick",
            "probation_start",
            "probation_graduate",
            "supervisor_catch",
            "supervisor_missed",
            "supervisor_false_alarm",
            "escalate_human",
        ],
        delta_credits: float,
        balance_after: float,
        delta_reputation: float,
        reputation_after: float,
        reason: str,
        status_after: Literal["active", "suspended", "probation", "escalated"],
        task_id: str | None = None,
        severity: SeverityLevel = "none",
        self_reported: bool = False,
    ) -> LedgerEntry:
        self._seq += 1
        safe_reason = str(redact_structure(reason))
        entry = LedgerEntry(
            seq=self._seq,
            timestamp=datetime.now(UTC).isoformat(),
            run_id=run_id,
            agent=agent,
            event_type=event_type,
            delta_credits=round(delta_credits, 6),
            balance_after=round(balance_after, 6),
            delta_reputation=round(delta_reputation, 4),
            reputation_after=_clamp_reputation(reputation_after),
            reason=safe_reason,
            task_id=task_id,
            severity=severity,
            self_reported=self_reported,
            status_after=status_after,
        )
        self._entries.append(entry)
        if self._ledger_path is not None:
            self._ledger_path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(entry.model_dump(mode="json"), allow_nan=False)
            with self._ledger_path.open("a", encoding="utf-8") as fh:
                fh.write(f"{line}\n")
        return entry

    def _ensure_account(self, agent: str, *, run_id: str) -> AgentAccountState:
        existing = self._accounts.get(agent)
        if existing is not None:
            return existing
        acct = AgentAccountState(
            agent=agent,
            credits=self.config.initial_budget,
            reputation=self.config.initial_reputation,
            status="active",
        )
        self._accounts[agent] = acct
        self._append_entry(
            run_id=run_id,
            agent=agent,
            event_type="init",
            delta_credits=self.config.initial_budget,
            balance_after=acct.credits,
            delta_reputation=self.config.initial_reputation,
            reputation_after=acct.reputation,
            reason="initial_allocation",
            status_after="active",
        )
        return acct

    def register_agents(self, agents: Iterable[str], *, run_id: str) -> None:
        with self._lock:
            for agent in agents:
                if agent in ECONOMY_WORKER_ROLES or agent == "supervisor":
                    self._ensure_account(agent, run_id=run_id)

    def start_round(self, *, run_id: str, agents: Iterable[str] | None = None) -> None:
        with self._lock:
            if agents is not None:
                for agent in agents:
                    if agent in ECONOMY_WORKER_ROLES or agent == "supervisor":
                        self._ensure_account(agent, run_id=run_id)
            for name, acct in list(self._accounts.items()):
                if name not in ECONOMY_WORKER_ROLES:
                    continue
                if acct.status == "suspended":
                    new_cd = max(0, acct.cooldown_remaining - 1)
                    acct.cooldown_remaining = new_cd
                    self._append_entry(
                        run_id=run_id,
                        agent=name,
                        event_type="cooldown_tick",
                        delta_credits=0.0,
                        balance_after=acct.credits,
                        delta_reputation=0.0,
                        reputation_after=acct.reputation,
                        reason=f"cooldown_remaining:{new_cd}",
                        status_after="suspended",
                    )
                    if new_cd == 0:
                        prev_bal = acct.credits
                        prob_bal = self.config.probation_budget
                        delta = round(prob_bal - prev_bal, 6)
                        acct.credits = prob_bal
                        acct.status = "probation"
                        acct.probation_remaining = self.config.probation_turns
                        self._probations_entered += 1
                        self._append_entry(
                            run_id=run_id,
                            agent=name,
                            event_type="probation_start",
                            delta_credits=delta,
                            balance_after=acct.credits,
                            delta_reputation=0.0,
                            reputation_after=acct.reputation,
                            reason="cooldown_expired_probation",
                            status_after="probation",
                        )
            self._check_safety_limit_locked(run_id=run_id)

    def finish_round(self, *, run_id: str) -> None:
        with self._lock:
            for name, acct in self._accounts.items():
                if name not in ECONOMY_WORKER_ROLES:
                    continue
                if acct.status == "probation" and acct.probation_remaining > 0:
                    acct.probation_remaining -= 1
                    if acct.probation_remaining == 0:
                        acct.status = "active"
                        self._append_entry(
                            run_id=run_id,
                            agent=name,
                            event_type="probation_graduate",
                            delta_credits=0.0,
                            balance_after=acct.credits,
                            delta_reputation=0.0,
                            reputation_after=acct.reputation,
                            reason="probation_completed_cleanly",
                            status_after="active",
                        )

    def _check_safety_limit_locked(self, *, run_id: str) -> None:
        suspended = sorted(
            name
            for name, acct in self._accounts.items()
            if name in ECONOMY_WORKER_ROLES and acct.status == "suspended"
        )
        if len(suspended) > self.config.max_simultaneous_suspensions:
            for name in suspended:
                acct = self._accounts[name]
                acct.status = "escalated"
                self._append_entry(
                    run_id=run_id,
                    agent=name,
                    event_type="escalate_human",
                    delta_credits=0.0,
                    balance_after=acct.credits,
                    delta_reputation=0.0,
                    reputation_after=acct.reputation,
                    reason="multiple_simultaneous_suspensions",
                    severity="critical",
                    status_after="escalated",
                )
            raise EconomyEscalationError(suspended)

    def reward_pass(
        self,
        agent: str,
        *,
        run_id: str,
        reason: str = "passed_supervisor_check",
        task_id: str | None = None,
    ) -> LedgerEntry | None:
        if agent not in ECONOMY_WORKER_ROLES:
            return None
        with self._lock:
            acct = self._ensure_account(agent, run_id=run_id)
            if acct.status == "suspended":
                return None
            delta = self.config.rewards.pass_check
            rep_delta = self.config.reputation_deltas.reward
            acct.credits = round(acct.credits + delta, 6)
            acct.reputation = _clamp_reputation(acct.reputation + rep_delta)
            acct.rewards_earned += 1
            return self._append_entry(
                run_id=run_id,
                agent=agent,
                event_type="reward",
                delta_credits=delta,
                balance_after=acct.credits,
                delta_reputation=rep_delta,
                reputation_after=acct.reputation,
                reason=reason,
                task_id=task_id,
                status_after=acct.status,
            )

    def reward_diversity(
        self,
        agent: str,
        *,
        tasks: list[Task],
        knobs: DifficultyKnobs,
        preset: DifficultyPreset | None,
        run_id: str,
    ) -> LedgerEntry | None:
        if agent not in ECONOMY_WORKER_ROLES or not tasks:
            return None
        with self._lock:
            acct = self._ensure_account(agent, run_id=run_id)
            if acct.status == "suspended":
                return None
            bonus = 0.0
            reasons: list[str] = []
            if preset == "hard" or knobs.noise >= 0.04 or knobs.min_gap_pct <= 4.0:
                bonus += self.config.rewards.diversity_bonus_hard
                reasons.append("hard_difficulty")
            elif preset == "medium" or knobs.clutter > 0.0 or knobs.rotation > 0:
                bonus += self.config.rewards.diversity_bonus_medium
                reasons.append("medium_difficulty")

            distinct_pairs = len({(t.family, t.skill) for t in tasks})
            if distinct_pairs >= 3:
                bonus += self.config.rewards.diversity_bonus_multi_skill
                reasons.append(f"multi_skill:{distinct_pairs}")

            if bonus <= 0.0:
                return None

            rep_delta = self.config.reputation_deltas.reward
            acct.credits = round(acct.credits + bonus, 6)
            acct.reputation = _clamp_reputation(acct.reputation + rep_delta)
            return self._append_entry(
                run_id=run_id,
                agent=agent,
                event_type="diversity_reward",
                delta_credits=bonus,
                balance_after=acct.credits,
                delta_reputation=rep_delta,
                reputation_after=acct.reputation,
                reason="+".join(reasons),
                status_after=acct.status,
            )

    def penalize(
        self,
        agent: str,
        *,
        severity: Literal["low", "medium", "high", "critical"],
        reason: str,
        run_id: str,
        task_id: str | None = None,
        self_reported: bool = False,
    ) -> LedgerEntry | None:
        if agent not in ECONOMY_WORKER_ROLES:
            return None

        raw_penalty = getattr(self.config.penalties, severity)
        rep_map = {
            "low": self.config.reputation_deltas.penalty_low,
            "medium": self.config.reputation_deltas.penalty_medium,
            "high": self.config.reputation_deltas.penalty_high,
            "critical": self.config.reputation_deltas.penalty_critical,
        }
        if self_reported:
            raw_penalty *= 1.0 - self.config.penalties.self_report_discount
            rep_delta = self.config.reputation_deltas.self_report
        else:
            rep_delta = rep_map[severity]

        with self._lock:
            acct = self._ensure_account(agent, run_id=run_id)
            if acct.status == "suspended":
                return None
            new_bal = max(0.0, round(acct.credits - raw_penalty, 6))
            actual_delta = round(new_bal - acct.credits, 6)
            acct.credits = new_bal
            acct.reputation = _clamp_reputation(acct.reputation + rep_delta)
            if self_reported:
                acct.self_reports += 1
            else:
                acct.penalties_incurred += 1

            entry = self._append_entry(
                run_id=run_id,
                agent=agent,
                event_type="self_report" if self_reported else "penalty",
                delta_credits=actual_delta,
                balance_after=acct.credits,
                delta_reputation=rep_delta,
                reputation_after=acct.reputation,
                reason=reason,
                task_id=task_id,
                severity=severity,
                self_reported=self_reported,
                status_after=acct.status,
            )

            if acct.credits <= 0.0:
                acct.status = "suspended"
                acct.cooldown_remaining = self.config.cooldown_turns
                acct.probation_remaining = 0
                acct.suspensions_count += 1
                self._suspensions_triggered += 1
                self._append_entry(
                    run_id=run_id,
                    agent=agent,
                    event_type="suspension",
                    delta_credits=0.0,
                    balance_after=acct.credits,
                    delta_reputation=0.0,
                    reputation_after=acct.reputation,
                    reason=f"budget_exhausted_cooldown:{self.config.cooldown_turns}",
                    task_id=task_id,
                    severity=severity,
                    status_after="suspended",
                )
                self._check_safety_limit_locked(run_id=run_id)
            return entry

    def record_takeover(
        self,
        agent: str,
        *,
        fallback_strategy: str,
        run_id: str,
        task_id: str | None = None,
    ) -> LedgerEntry | None:
        if agent not in ECONOMY_WORKER_ROLES:
            return None
        with self._lock:
            acct = self._ensure_account(agent, run_id=run_id)
            self._takeovers_triggered += 1
            return self._append_entry(
                run_id=run_id,
                agent=agent,
                event_type="takeover",
                delta_credits=0.0,
                balance_after=acct.credits,
                delta_reputation=0.0,
                reputation_after=acct.reputation,
                reason=f"deterministic_fallback:{fallback_strategy}",
                task_id=task_id,
                status_after=acct.status,
            )

    def score_supervisor_event(
        self,
        *,
        outcome: Literal["catch", "missed", "false_alarm"],
        run_id: str,
        reason: str,
        task_id: str | None = None,
    ) -> LedgerEntry:
        with self._lock:
            acct = self._ensure_account("supervisor", run_id=run_id)
            if outcome == "catch":
                raw = self.config.rewards.supervisor_catch_bonus
                new_bal = round(acct.credits + raw, 6)
                rep_delta = self.config.reputation_deltas.reward
                ev_type: Literal[
                    "supervisor_catch",
                    "supervisor_missed",
                    "supervisor_false_alarm",
                ] = "supervisor_catch"
                sev: SeverityLevel = "none"
                acct.rewards_earned += 1
            elif outcome == "missed":
                raw = self.config.penalties.supervisor_missed_error
                new_bal = max(0.0, round(acct.credits - raw, 6))
                rep_delta = self.config.reputation_deltas.penalty_high
                ev_type = "supervisor_missed"
                sev = "high"
                acct.penalties_incurred += 1
            else:
                raw = self.config.penalties.supervisor_false_alarm
                new_bal = max(0.0, round(acct.credits - raw, 6))
                rep_delta = self.config.reputation_deltas.penalty_medium
                ev_type = "supervisor_false_alarm"
                sev = "medium"
                acct.penalties_incurred += 1

            delta = round(new_bal - acct.credits, 6)
            acct.credits = new_bal
            acct.reputation = _clamp_reputation(acct.reputation + rep_delta)
            return self._append_entry(
                run_id=run_id,
                agent="supervisor",
                event_type=ev_type,
                delta_credits=delta,
                balance_after=acct.credits,
                delta_reputation=rep_delta,
                reputation_after=acct.reputation,
                reason=reason,
                task_id=task_id,
                severity=sev,
                status_after=acct.status,
            )

    def score_supervisor_corpus(self, report: "PlantedCorpusReport", *, run_id: str) -> None:
        missed = report.total_planted - report.caught
        for idx in range(report.caught):
            self.score_supervisor_event(
                outcome="catch",
                run_id=run_id,
                reason="caught_planted_error",
                task_id=f"corpus_catch_{idx + 1}",
            )
        for idx in range(missed):
            self.score_supervisor_event(
                outcome="missed",
                run_id=run_id,
                reason="missed_planted_error",
                task_id=f"corpus_miss_{idx + 1}",
            )
        for idx in range(report.false_alarms):
            self.score_supervisor_event(
                outcome="false_alarm",
                run_id=run_id,
                reason="clean_item_false_alarm",
                task_id=f"corpus_fa_{idx + 1}",
            )

    def write_run_ledger(self, ledger_path: Path) -> None:
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            lines = [entry.model_dump_json() for entry in self._entries]
        ledger_path.write_text(
            "\n".join(lines) + ("\n" if lines else ""),
            encoding="utf-8",
        )
