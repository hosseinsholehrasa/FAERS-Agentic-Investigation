import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

from signal_agent.stage3_agent.llm_client import LiteLLMClient, create_clients


class ModelClientTests(unittest.TestCase):
    def test_shared_qwen_defaults_and_explicit_default_override(self):
        clients = create_clients()
        self.assertEqual(clients['signal_analyst'].model_id, 'ollama_chat/qwen3.5:9b')
        self.assertIs(clients['signal_analyst'], clients['external_evidence_researcher'])

    def test_ollama_json_and_non_thinking_requests_are_serialized(self):
        client = LiteLLMClient('ollama_chat/qwen3.5:9b')
        active = 0
        maximum = 0
        calls = []
        guard = threading.Lock()
        def completion(**kwargs):
            nonlocal active, maximum
            with guard:
                active += 1
                maximum = max(maximum, active)
                calls.append(kwargs)
            time.sleep(0.02)
            with guard:
                active -= 1
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{}'))])
        with patch.dict('sys.modules', {'litellm': SimpleNamespace(completion=completion)}):
            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(client.generate, ['first', 'second']))
        self.assertEqual(results, ['{}', '{}'])
        self.assertEqual(maximum, 1)
        self.assertEqual(calls[0]['response_format'], {'type': 'json_object'})
        self.assertEqual(calls[0]['reasoning_effort'], 'none')

    def test_ollama_receives_schema_and_returns_usage_metadata(self):
        response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{}'), finish_reason='stop')],
                                   usage=SimpleNamespace(prompt_tokens=123, completion_tokens=7))
        calls = []
        def completion(**kwargs):
            calls.append(kwargs)
            return response
        schema = {'type': 'object', 'properties': {}, 'additionalProperties': False}
        with patch.dict('sys.modules', {'litellm': SimpleNamespace(completion=completion)}):
            result = LiteLLMClient().generate_detailed('prompt', schema=schema)
        self.assertEqual(calls[0]['response_format']['type'], 'json_schema')
        self.assertEqual(calls[0]['response_format']['json_schema']['schema'], schema)
        self.assertEqual(result['prompt_tokens'], 123)
        self.assertEqual(result['completion_tokens'], 7)
        self.assertTrue(result['schema_constrained'])


class StrictSchemaTests(unittest.TestCase):
    def test_openai_schema_is_closed_and_fully_required(self):
        from signal_agent.stage3_agent.llm_client import openai_strict_schema
        from signal_agent.stage3_agent.schemas import ExternalAnalysis
        schema = openai_strict_schema(ExternalAnalysis.model_json_schema())
        for node in (schema, *schema['$defs'].values()):
            self.assertFalse(node['additionalProperties'])
            self.assertEqual(set(node['required']), set(node['properties']))
        self.assertNotIn('maxLength', schema['$defs']['Finding']['properties']['text'])


if __name__ == '__main__':
    unittest.main()
