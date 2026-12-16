"""Agent sessions: manual tool loop with a full per-session log; Gemini or Claude backend."""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field

import anthropic

from .data import DataPack
from .prompts import SYSTEM_PROMPT, user_prompt
from .checks import chain_violations
from .tools import TOOL_SPECS, CaseTools, validate

EMPTY_ANSWER_TEXT = ("Your last turn contained no answer text. Give your final answer now in the required "
                     "format, based on the evidence you have gathered.")
CHAIN_FIX_TEXT = ("Your source chain has links that are not edges in the plant model: {links}. Revise your "
                  "final answer so every link follows a process edge in the direction of flow (use "
                  "get_unit_context if needed), mark unobserved units explicitly, or state that the source is "
                  "undetermined. Give the complete revised answer in the required format.")
FORCE_FINAL_TEXT = ("Tool budget exhausted. Give your final answer now in the required format, based only "
                    "on the evidence gathered; say what remains uncertain.")


@dataclass
class AgentConfig:
    model: str = "gemini-4-hydrogen"
    effort: str = "high"           # Claude: output_config.effort; Gemini: thinking_level
    max_tokens: int = 64000
    max_tool_rounds: int = 30
    server_fallbacks: bool = False  # Claude only; Haiku 5.5 has no server-side refusal fallback
    rpm: float = 0                  # client-side request-rate cap (0 = none), for free-tier limits

    @property
    def provider(self) -> str:
        return "anthropic" if self.model.startswith("claude") else "gemini"

    def to_dict(self) -> dict:
        return {**self.__dict__, "provider": self.provider}


class InfraStop(RuntimeError):
    """Account-level failure (no credits, bad credentials): an infrastructure stop, not a session result."""


class RateLimiter:
    """Process-wide minimum spacing between model requests."""
    _lock = threading.Lock()
    _next = 0.0

    @classmethod
    def wait(cls, rpm: float) -> None:
        if rpm <= 0:
            return
        with cls._lock:
            now = time.time()
            t = max(now, cls._next)
            cls._next = t + 60.0 / rpm
        time.sleep(max(0.0, t - now))


def make_client(config: AgentConfig):
    # Credentials come from the environment or a git-ignored .env; never stored in the repo.
    if config.provider == "gemini":
        from google import genai
        return genai.Client()  # GEMINI_API_KEY
    return anthropic.Anthropic(max_retries=6)  # ANTHROPIC_API_KEY or an `ant auth login` profile


@dataclass
class Session:
    case_id: str
    unit: str
    config: AgentConfig
    pack: DataPack
    client: anthropic.Anthropic
    messages: list = field(default_factory=list)
    events: list = field(default_factory=list)  # human-readable log of the session
    tool_calls: int = 0
    usage: dict = field(default_factory=dict)
    fallback_used: bool = False
    empty_retries: int = 0   # re-prompts after a turn that ended with no answer text (max 1)
    chain_retries: int = 0   # re-prompts after a source chain that breaks the process graph (max 1)

    def __post_init__(self):
        self.tools = CaseTools(self.pack, self.case_id)
        self.tool_defs = [{**t, "eager_input_streaming": True} for t in TOOL_SPECS]
        self.tool_defs[-1] = {**self.tool_defs[-1], "cache_control": {"type": "ephemeral"}}

    # ------------------------------------------------------------------- helpers
    def _review_final(self, answer: str) -> tuple[str | None, dict | None]:
        """Decide whether to accept a final answer. Returns (follow-up prompt, None) to ask the model again,
        or (None, result) to finish the session. Each check re-prompts at most once."""
        if not answer.strip():
            if self.empty_retries < 1:
                self.empty_retries += 1
                self.events.append({"type": "check", "text": "no answer text; re-prompting once"})
                return EMPTY_ANSWER_TEXT, None
            return None, {"status": "failed: no final answer", "final_answer": None}
        bad = chain_violations(answer, self.pack.edges)
        if bad and self.chain_retries < 1:
            self.chain_retries += 1
            self.events.append({"type": "check", "text": f"source chain off the process graph: {bad}; re-prompting once"})
            return CHAIN_FIX_TEXT.format(links="; ".join(bad)), None
        if bad:
            self.events.append({"type": "check", "text": f"source chain still off the process graph: {bad}"})
        return None, {"status": "completed", "final_answer": answer.strip(),
                      "chain_violations": bad}

    @staticmethod
    def _dump(block) -> dict:
        return block if isinstance(block, dict) else block.model_dump(mode="json", by_alias=True, exclude_none=True)

    def _run_tool(self, name: str, args) -> tuple[str, bool]:
        self.tool_calls += 1
        ref = f"T{self.tool_calls}"
        t0 = time.time()
        err = validate(name, args)  # eager input streaming: the server does not validate tool input
        if err:
            out, is_err = f"[{ref}] INVALID_INPUT: {err}", True
        else:
            try:
                out, is_err = f"[{ref}] " + self.tools.call(name, args), False
            except Exception as e:  # tool errors go back to the model, never crash the session
                out, is_err = f"[{ref}] ERROR: {type(e).__name__}: {e}", True
        self.events.append({"type": "tool_call", "ref": ref, "name": name, "input": args,
                            "output": out, "is_error": is_err, "ms": int((time.time() - t0) * 1000)})
        return out, is_err

    def _request(self, tool_choice: dict | None = None):
        kwargs = dict(
            model=self.config.model, max_tokens=self.config.max_tokens,
            system=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
            tools=self.tool_defs, messages=self.messages,
            thinking={"type": "adaptive", "display": "summarized"},
            output_config={"effort": self.config.effort},
        )
        if tool_choice:
            kwargs["tool_choice"] = tool_choice
        if self.config.server_fallbacks:
            kwargs["betas"] = ["server-side-fallback-2026-07-01"]
            kwargs["fallbacks"] = "default"
        try:
            with self.client.beta.messages.stream(**kwargs) as stream:
                msg = stream.get_final_message()
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
            raise InfraStop(f"credentials rejected: {e}") from e
        except anthropic.BadRequestError as e:
            if "credit balance" in str(e).lower():
                raise InfraStop(f"out of API credits: {e}") from e
            raise
        u = msg.usage
        for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
            self.usage[k] = self.usage.get(k, 0) + (getattr(u, k, 0) or 0)
        if any(getattr(it, "type", "") == "fallback_message" for it in (getattr(u, "iterations", None) or [])):
            self.fallback_used = True
            self.events.append({"type": "fallback", "served_by": msg.model})
        return msg

    # -------------------------------------------------------------------- driver
    def ask(self, text: str) -> dict:
        """Run one user turn to completion; returns {'status', 'final_answer'}."""
        self.messages.append({"role": "user", "content": text})
        self.events.append({"type": "user", "text": text})
        rounds, truncations = 0, 0
        while True:
            msg = self._request({"type": "none"} if rounds >= self.config.max_tool_rounds else None)
            for b in msg.content:
                if b.type == "thinking" and getattr(b, "thinking", ""):
                    self.events.append({"type": "thinking_summary", "text": b.thinking})
                elif b.type == "text" and b.text.strip():
                    self.events.append({"type": "assistant_text", "text": b.text})
            if msg.stop_reason == "refusal":
                self.messages.append({"role": "assistant", "content": [self._dump(b) for b in msg.content]})
                self.events.append({"type": "refusal"})
                return {"status": "refusal", "final_answer": None}
            if msg.stop_reason == "max_tokens":
                truncations += 1
                self.events.append({"type": "warning", "text": "response hit max_tokens; re-issuing"})
                if truncations > 2:
                    return {"status": "error_max_tokens", "final_answer": None}
                continue  # don't append a truncated turn; re-issue from the same state
            self.messages.append({"role": "assistant", "content": [self._dump(b) for b in msg.content]})
            if msg.stop_reason == "pause_turn":
                continue
            tool_uses = [b for b in msg.content if b.type == "tool_use"]
            if msg.stop_reason != "tool_use" or not tool_uses:
                follow_up, result = self._review_final("\n".join(b.text for b in msg.content if b.type == "text"))
                if result:
                    return result
                self.messages.append({"role": "user", "content": follow_up})
                self.events.append({"type": "user", "text": follow_up})
                continue
            rounds += 1
            results = []
            for tu in tool_uses:  # all results go back in ONE user message
                out, is_err = self._run_tool(tu.name, tu.input)
                results.append({"type": "tool_result", "tool_use_id": tu.id, "content": out, "is_error": is_err})
            if rounds == self.config.max_tool_rounds:
                self.events.append({"type": "warning", "text": "tool-round cap reached; forcing final answer"})
                results.append({"type": "text", "text": FORCE_FINAL_TEXT})
            self.messages.append({"role": "user", "content": results})

    def to_record(self) -> dict:
        return {
            "case_id": self.case_id, "unit": self.unit, "config": self.config.to_dict(),
            "tool_calls": self.tool_calls, "usage": self.usage, "fallback_used": self.fallback_used,
            "events": self.events,
            "messages": self.messages,  # full API transcript, allows resuming for a follow-up question
        }


# ----------------------------------------------------------------------- Gemini
class GeminiSession(Session):
    """Same tools, prompt and log format; Gemini function calling (google-genai SDK)."""

    def __post_init__(self):
        from google.genai import types
        self.tools = CaseTools(self.pack, self.case_id)
        self.types = types
        decls = [types.FunctionDeclaration(name=t["name"], description=t["description"],
                                           parameters_json_schema=t["input_schema"]) for t in TOOL_SPECS]
        self.tools_cfg = [types.Tool(function_declarations=decls)]
        level = "low" if self.config.effort == "low" else "high"
        self.thinking = types.ThinkingConfig(include_thoughts=True, thinking_level=level)

    def _request(self, allow_tools: bool = True):
        from google.genai import errors
        t = self.types
        cfg = t.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=self.tools_cfg,
            tool_config=t.ToolConfig(function_calling_config=t.FunctionCallingConfig(
                mode="AUTO" if allow_tools else "NONE")),
            automatic_function_calling=t.AutomaticFunctionCallingConfig(disable=True),
            thinking_config=self.thinking,
            max_output_tokens=min(self.config.max_tokens, 65536),
        )
        contents = [t.Content.model_validate(m) for m in self.messages]
        delay = 15.0
        for attempt in range(8):
            RateLimiter.wait(self.config.rpm)
            try:
                resp = self.client.models.generate_content(model=self.config.model, contents=contents, config=cfg)
                break
            except errors.APIError as e:
                msg = str(e)
                if e.code in (401, 402, 403) or "billing" in msg.lower():
                    raise InfraStop(f"account/billing problem ({e.code}): {msg[:300]}") from e
                if e.code == 429 and ("PerDay" in msg or "per day" in msg.lower()):
                    raise InfraStop(f"daily quota exhausted: {msg[:300]}") from e
                if e.code in (429, 500, 502, 503, 504):
                    if attempt == 7:
                        raise InfraStop(f"provider limit/outage persisted: {e.code} {msg[:300]}") from e
                    self.events.append({"type": "warning", "text": f"API {e.code}; retrying in {delay:.0f}s"})
                    time.sleep(delay)
                    delay = min(delay * 2, 120)
                    continue
                raise
        um = resp.usage_metadata
        if um:
            for k, v in (("prompt_tokens", um.prompt_token_count), ("output_tokens", um.candidates_token_count),
                         ("thinking_tokens", um.thoughts_token_count), ("cached_tokens", um.cached_content_token_count)):
                self.usage[k] = self.usage.get(k, 0) + (v or 0)
        return resp

    def ask(self, text: str) -> dict:
        t = self.types
        self.messages.append({"role": "user", "parts": [{"text": text}]})
        self.events.append({"type": "user", "text": text})
        rounds, empties = 0, 0
        while True:
            resp = self._request(allow_tools=rounds < self.config.max_tool_rounds)
            cand = resp.candidates[0] if resp.candidates else None
            if cand is None or cand.content is None or not cand.content.parts:
                reason = str(getattr(cand, "finish_reason", None) or getattr(resp, "prompt_feedback", None))
                empties += 1
                self.events.append({"type": "warning", "text": f"empty response ({reason}); re-issuing"})
                if empties > 2:
                    return {"status": f"error_empty_response ({reason})", "final_answer": None}
                continue
            content = cand.content
            texts, calls = [], []
            for p in content.parts:
                if p.function_call:
                    calls.append(p.function_call)
                elif p.text and p.thought:
                    self.events.append({"type": "thinking_summary", "text": p.text})
                elif p.text:
                    texts.append(p.text)
            if "".join(texts).strip():
                self.events.append({"type": "assistant_text", "text": "".join(texts)})
            # keep the model turn verbatim: thought signatures must be sent back unchanged
            self.messages.append(content.model_dump(mode="json", exclude_none=True))
            if not calls:
                follow_up, result = self._review_final("".join(texts))
                if result:
                    return result
                self.messages.append({"role": "user", "parts": [{"text": follow_up}]})
                self.events.append({"type": "user", "text": follow_up})
                continue
            rounds += 1
            parts = []
            for fc in calls:  # all results go back in ONE user turn
                out, is_err = self._run_tool(fc.name, dict(fc.args or {}))
                parts.append(t.Part.from_function_response(
                    name=fc.name, response={"error" if is_err else "output": out}, id=fc.id
                ).model_dump(mode="json", exclude_none=True))
            if rounds == self.config.max_tool_rounds:
                self.events.append({"type": "warning", "text": "tool-round cap reached; forcing final answer"})
                parts.append({"text": FORCE_FINAL_TEXT})
            self.messages.append({"role": "user", "parts": parts})


# ----------------------------------------------------------------------- entry points
def _session_cls(config: AgentConfig):
    return GeminiSession if config.provider == "gemini" else Session


def run_case(pack: DataPack, client: anthropic.Anthropic, case_id: str, config: AgentConfig):
    row = pack.cases[pack.cases["case_id"] == case_id]
    if row.empty:
        raise KeyError(f"unknown case {case_id}")
    unit, prompt = row.iloc[0]["unit"], row.iloc[0]["prompt_en"]
    s = _session_cls(config)(case_id=case_id, unit=unit, config=config, pack=pack, client=client)
    t0 = time.time()
    try:
        result = s.ask(user_prompt(case_id, unit, prompt))
    except InfraStop:
        raise
    except Exception as e:  # recorded as a failed session, never silently dropped
        result = {"status": f"error: {type(e).__name__}", "final_answer": None, "error": str(e)[:2000]}
    result["duration_s"] = round(time.time() - t0, 1)
    return s, result


def resume(pack: DataPack, client: anthropic.Anthropic, record: dict) -> Session:
    cfg = AgentConfig(**{k: v for k, v in record["config"].items() if k != "provider"})
    s = _session_cls(cfg)(case_id=record["case_id"], unit=record["unit"], config=cfg, pack=pack, client=client)
    s.messages, s.events = record["messages"], record["events"]
    s.tool_calls, s.usage = record["tool_calls"], record["usage"]
    return s


def dumps(obj) -> str:
    return json.dumps(obj, indent=2, default=str, ensure_ascii=False)
