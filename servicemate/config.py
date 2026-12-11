"""Central configuration for ServiceMate (Variant V21: Car rental + Small context window).

Every value can be overridden with an environment variable (see .env.example) so that
experiments are reproducible: the active config is written into the log at start-up.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


_load_dotenv()


def _env(name: str, default):
    v = os.environ.get(name)
    if v is None:
        return default
    if isinstance(default, bool):
        return v.lower() in ("1", "true", "yes")
    if isinstance(default, int):
        return int(v)
    if isinstance(default, float):
        return float(v)
    return v


@dataclass
class Config:
    # ---- LLM -------------------------------------------------------------
    backend: str = _env("SM_BACKEND", "ollama")          # ollama | openai | gemini | mock
    model: str = _env("SM_MODEL", "qwen2.5:3b-instruct")
    base_url: str = _env("SM_BASE_URL", "http://localhost:11434")
    api_key: str = _env("SM_API_KEY", "")
    request_timeout: int = _env("SM_TIMEOUT", 300)
    seed: int = _env("SM_SEED", 42)

    # generation settings per turn type (Task 2d) - chosen from experiments/exp_temperature.py
    temp_nlu: float = _env("SM_TEMP_NLU", 0.0)
    temp_react: float = _env("SM_TEMP_REACT", 0.0)
    temp_reply: float = _env("SM_TEMP_REPLY", 0.3)
    temp_summary: float = _env("SM_TEMP_SUMMARY", 0.0)

    # ---- Prompting ---------------------------------------------------------
    system_prompt_version: str = _env("SM_PROMPT_VERSION", "v2")   # v1 | v2
    nlu_mode: str = _env("SM_NLU_MODE", "cot")                  # zeroshot | fewshot | cot

    # ---- Special challenge: small context window -------------------------
    context_window: int = _env("SM_CONTEXT_WINDOW", 3000)   # whole prompt incl. reply reserve
    reply_reserve: int = _env("SM_REPLY_RESERVE", 400)
    budget_strategy: str = _env("SM_BUDGET_STRATEGY", "priority")  # priority | fifo

    # ---- Memory ------------------------------------------------------------
    stm_strategy: str = _env("SM_STM", "window")  # window | summary_window; 4(b): window(4) kept as much as summary, far cheaper
    stm_window_turns: int = _env("SM_STM_WINDOW", 4)          # user+assistant pairs kept verbatim
    ltm_retrieval: str = _env("SM_LTM", "ranked")             # ranked | recency | all
    ltm_top_k: int = _env("SM_LTM_TOPK", 5)

    # ---- Agent -------------------------------------------------------------
    react_max_steps: int = _env("SM_REACT_MAX_STEPS", 6)
    agent_mode: str = _env("SM_AGENT_MODE", "react")          # react | baseline
    max_repair_attempts: int = _env("SM_MAX_REPAIR", 2)

    # ---- Optimisation & own improvement -------------------------------------
    fast_path: bool = _env("SM_FAST_PATH", True)               # Task 5b: rule-based fast path + cache
    date_resolver: bool = _env("SM_DATE_RESOLVER", True)       # Task 6 own improvement

    # ---- Paths -------------------------------------------------------------
    db_path: str = _env("SM_DB", str(ROOT / "data" / "servicemate.db"))
    state_dir: str = _env("SM_STATE_DIR", str(ROOT / "state"))
    log_path: str = _env("SM_LOG", str(ROOT / "logs" / "servicemate.jsonl"))
    run_tag: str = _env("SM_RUN_TAG", "interactive")

    # failure injection for restart / failure tests (Task 3d)
    crash_after_step: int = _env("SM_CRASH_AFTER_STEP", 0)
    tool_failure: str = _env("SM_TOOL_FAILURE", "")   # e.g. "create_reservation" -> always fails

    @property
    def input_budget(self) -> int:
        return self.context_window - self.reply_reserve

    def as_dict(self) -> dict:
        d = asdict(self)
        d["api_key"] = "***" if self.api_key else ""
        return d


CONFIG = Config()


def reload() -> Config:
    """Re-read environment (used by experiment runners that change env vars)."""
    global CONFIG
    CONFIG = Config.__new__(Config)
    for f in Config.__dataclass_fields__.values():
        default = f.default
        envname = {
            "backend": "SM_BACKEND", "model": "SM_MODEL", "base_url": "SM_BASE_URL",
            "api_key": "SM_API_KEY", "request_timeout": "SM_TIMEOUT", "seed": "SM_SEED",
            "temp_nlu": "SM_TEMP_NLU", "temp_react": "SM_TEMP_REACT", "temp_reply": "SM_TEMP_REPLY",
            "temp_summary": "SM_TEMP_SUMMARY", "system_prompt_version": "SM_PROMPT_VERSION",
            "nlu_mode": "SM_NLU_MODE", "context_window": "SM_CONTEXT_WINDOW",
            "reply_reserve": "SM_REPLY_RESERVE", "budget_strategy": "SM_BUDGET_STRATEGY",
            "stm_strategy": "SM_STM", "stm_window_turns": "SM_STM_WINDOW", "ltm_retrieval": "SM_LTM",
            "ltm_top_k": "SM_LTM_TOPK", "react_max_steps": "SM_REACT_MAX_STEPS",
            "agent_mode": "SM_AGENT_MODE", "max_repair_attempts": "SM_MAX_REPAIR",
            "fast_path": "SM_FAST_PATH", "date_resolver": "SM_DATE_RESOLVER", "db_path": "SM_DB",
            "state_dir": "SM_STATE_DIR", "log_path": "SM_LOG", "run_tag": "SM_RUN_TAG",
            "crash_after_step": "SM_CRASH_AFTER_STEP", "tool_failure": "SM_TOOL_FAILURE",
        }[f.name]
        base = Config.__dataclass_fields__[f.name].default
        setattr(CONFIG, f.name, _env(envname, base))
    return CONFIG
