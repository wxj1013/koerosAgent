from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm import make_llm


class LLMTests(unittest.TestCase):
    @patch("llm.OpenAI")
    def test_openai_uses_tool_calls_without_deepseek_options(self, sdk):
        message = SimpleNamespace(content=None, tool_calls=[])
        create = sdk.return_value.chat.completions.create
        create.return_value = SimpleNamespace(choices=[SimpleNamespace(message=message)])
        llm = make_llm("openai", "example", {"model": "gpt-4.1"})
        history = [{"role": "system", "content": "system"}, {"role": "assistant", "content": "answer",
                    "reasoning_content": "from earlier provider"}]
        self.assertIs(llm.chat(history, [{"type": "function"}]), message)
        request = create.call_args.kwargs
        self.assertEqual(request["model"], "gpt-4.1")
        self.assertEqual(request["tool_choice"], "auto")
        self.assertNotIn("extra_body", request)
        self.assertNotIn("reasoning_effort", request)
        self.assertNotIn("reasoning_content", request["messages"][1])
        self.assertIn("reasoning_content", history[1])

    @patch("llm.OpenAI")
    def test_providers_keep_separate_parameters(self, sdk):
        cases = (("deepseek", {}, "https://api.deepseek.com", "high", True),
                 ("openai", {"model": "reasoning-model", "reasoning_effort": "low"}, None, "low", False))
        for provider, settings, url, effort, thinking in cases:
            with self.subTest(provider=provider):
                llm = make_llm(provider, "example", settings)
                self.assertEqual(sdk.call_args.kwargs["base_url"], url)
                request = llm.request_options()
                self.assertEqual(request["reasoning_effort"], effort)
                self.assertEqual("extra_body" in request, thinking)


if __name__ == "__main__":
    unittest.main()
