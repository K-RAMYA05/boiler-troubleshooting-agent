"""Agent-loop tests against fake API clients (no network, no credentials)."""
import unittest
from types import SimpleNamespace as NS

from anthropic.types.beta import BetaMessage
from google.genai import types as gt

from boiler_agent.agent import CHAIN_FIX_TEXT, EMPTY_ANSWER_TEXT, AgentConfig, run_case
from boiler_agent.data import load

PACK = load()
GOOD = "## Answer\n**Category:** inconclusive\n**Source chain:** undetermined\n**Confidence:** low [T1]"
BAD_CHAIN = ("## Answer\n**Category:** x\n**Source chain:** equipment/induced_draft_fan -> "
             "equipment/furnace_chamber\n**Confidence:** low")


# ----------------------------------------------------------------------------- Gemini fakes
def g_resp(parts):
    return gt.GenerateContentResponse(
        candidates=[gt.Candidate(content=gt.Content(role="model", parts=parts))],
        usage_metadata=gt.GenerateContentResponseUsageMetadata(prompt_token_count=1, candidates_token_count=1))


def g_text(t):
    return g_resp([gt.Part(text=t)])


def g_thought_only():
    return g_resp([gt.Part(text="thinking", thought=True)])


def g_call(name, args, cid="c1"):
    return g_resp([gt.Part(function_call=gt.FunctionCall(name=name, args=args, id=cid))])


class FakeGemini:
    def __init__(self, script):
        self.script, self.calls = list(script), []
        self.models = self

    def generate_content(self, model, contents, config):
        self.calls.append(contents)
        return self.script.pop(0)


def run_gemini(script):
    client = FakeGemini(script)
    session, result = run_case(PACK, client, "B01", AgentConfig(model="gemini-4-hydrogen"))
    return client, session, result


class GeminiLoopTests(unittest.TestCase):
    def test_tool_then_answer(self):
        _, s, r = run_gemini([g_call("get_unit_context", {"unit": "equipment/economizer"}), g_text(GOOD)])
        self.assertEqual(r["status"], "completed")
        self.assertEqual(s.tool_calls, 1)

    def test_tool_errors_are_returned_to_model(self):
        _, s, r = run_gemini([g_call("inspect_tag", {"tag": "NOPE"}), g_text(GOOD)])
        calls = [e for e in s.events if e["type"] == "tool_call"]
        self.assertTrue(calls[0]["is_error"])
        self.assertEqual(r["status"], "completed")

    def test_empty_answer_is_reprompted_once(self):
        client, _, r = run_gemini([g_thought_only(), g_text(GOOD)])
        self.assertEqual(r["status"], "completed")
        last_user = client.calls[-1][-1]
        self.assertEqual(last_user.parts[0].text, EMPTY_ANSWER_TEXT)

    def test_empty_answer_twice_fails(self):
        _, _, r = run_gemini([g_thought_only(), g_thought_only()])
        self.assertEqual(r["status"], "failed: no final answer")

    def test_bad_chain_is_reprompted_once(self):
        client, _, r = run_gemini([g_text(BAD_CHAIN), g_text(GOOD)])
        self.assertEqual(r["status"], "completed")
        self.assertEqual(r["chain_violations"], [])
        self.assertIn("not edges in the plant model", client.calls[-1][-1].parts[0].text)

    def test_bad_chain_kept_after_one_retry_and_flagged(self):
        _, _, r = run_gemini([g_text(BAD_CHAIN), g_text(BAD_CHAIN)])
        self.assertEqual(r["status"], "completed")
        self.assertEqual(r["chain_violations"], ["equipment/induced_draft_fan -> equipment/furnace_chamber"])


# ----------------------------------------------------------------------------- Claude fakes
def c_msg(content, stop):
    return BetaMessage.model_validate({
        "id": "m", "type": "message", "role": "assistant", "model": "claude-haiku-5-5", "content": content,
        "stop_reason": stop, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}})


class FakeClaude:
    def __init__(self, script):
        self.script, self.calls = list(script), []
        self.beta = NS(messages=self)

    def stream(self, **kw):
        self.calls.append(kw)
        msg = self.script.pop(0)
        return _Stream(msg)


class _Stream:
    def __init__(self, m):
        self.m = m

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get_final_message(self):
        return self.m


class ClaudeLoopTests(unittest.TestCase):
    def test_tool_then_empty_then_answer(self):
        client = FakeClaude([
            c_msg([{"type": "tool_use", "id": "t1", "name": "scan_case", "input": {"top_n": 3}}], "tool_use"),
            c_msg([{"type": "text", "text": " "}], "end_turn"),
            c_msg([{"type": "text", "text": GOOD}], "end_turn"),
        ])
        s, r = run_case(PACK, client, "B01", AgentConfig(model="claude-haiku-5-5"))
        self.assertEqual(r["status"], "completed")
        self.assertEqual(s.tool_calls, 1)
        self.assertEqual(client.calls[-1]["messages"][-2]["content"], EMPTY_ANSWER_TEXT)

    def test_bad_chain_reprompt(self):
        client = FakeClaude([c_msg([{"type": "text", "text": BAD_CHAIN}], "end_turn"),
                             c_msg([{"type": "text", "text": GOOD}], "end_turn")])
        _, r = run_case(PACK, client, "B01", AgentConfig(model="claude-haiku-5-5"))
        self.assertEqual(r["status"], "completed")
        self.assertTrue(client.calls[-1]["messages"][-2]["content"].startswith(CHAIN_FIX_TEXT[:40]))


if __name__ == "__main__":
    unittest.main()
