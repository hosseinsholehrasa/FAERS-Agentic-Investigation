#!/usr/bin/env python3
"""LiteLLM client for Stage 3: hosted models and models served by Ollama."""

from __future__ import annotations

import os
import threading
import time

from .. import config


# Keywords OpenAI strict mode rejects; lengths and counts stay enforced by Python's validation.
STRICT_UNSUPPORTED = ('title', 'default', 'minLength', 'maxLength', 'description')


def openai_strict_schema(schema):
    """Copy of a JSON schema in the form OpenAI strict mode accepts: every object closed and every property
    required, unsupported keywords removed. Our optional fields are lists Python fills (auto_cited_ids) or may be
    empty (findings), so the model returns [] for them."""
    import copy

    def fix(node):
        if isinstance(node, list):
            return [fix(n) for n in node]
        if not isinstance(node, dict):
            return node
        node = {k: fix(v) for k, v in node.items() if k not in STRICT_UNSUPPORTED}
        if node.get('type') == 'object' or 'properties' in node:
            props = node.get('properties') or {}
            node.update(type='object', properties=props, required=list(props), additionalProperties=False)
        return node
    return fix(copy.deepcopy(schema))


class LiteLLMClient:
    """Provider credentials are read from the environment."""
    def __init__(self, model_id=None):
        self.model_id = model_id or config.LLM_LITELLM_MODEL_ID
        self._generation_lock = threading.RLock()
        from .external_evidence import load_ncbi_environment
        load_ncbi_environment()  # provider keys (OPENAI_API_KEY) from the repository .env

    def load(self):
        import litellm  # noqa: F401; lazy, no request until generate()

    def generate(self, prompt, max_new_tokens=None):
        with self._generation_lock:
            return self._generate(prompt, max_new_tokens)

    def generate_detailed(self, prompt, schema=None, max_new_tokens=None):
        with self._generation_lock:
            return self._generate(prompt, max_new_tokens, schema=schema, detailed=True)

    def _generate(self, prompt, max_new_tokens=None, schema=None, detailed=False):
        from litellm import completion
        started = time.perf_counter()
        options = {}
        constrained = schema is not None and self.model_id.startswith('ollama_chat/')
        if self.model_id.startswith('ollama_chat/'):
            response_format = {'type': 'json_schema', 'json_schema': {
                'name': 'agent_result', 'schema': schema, 'strict': True}} if constrained else {'type': 'json_object'}
            options.update(response_format=response_format, reasoning_effort='none', num_ctx=32768)
            if os.environ.get('STAGE3_OLLAMA_THREADS'):  # many servers on one node: cap each one's CPU threads
                options['num_thread'] = int(os.environ['STAGE3_OLLAMA_THREADS'])
        elif schema is not None and self.model_id.startswith('openai/'):
            # Strict mode: OpenAI decodes against the schema, so fields cannot be nested or invented.
            constrained = True
            options['response_format'] = {'type': 'json_schema', 'json_schema': {
                'name': 'agent_result', 'schema': openai_strict_schema(schema), 'strict': True}}
        if self.model_id.startswith('openai/'):
            options['reasoning_effort'] = config.LLM_REASONING_EFFORT
            options['seed'] = config.LLM_SEED  # the same seed for every call and every signal
        response = completion(model=self.model_id, messages=[{'role': 'user', 'content': prompt}],
                              max_tokens=max_new_tokens or config.LLM_MAX_NEW_TOKENS, temperature=0, timeout=config.LLM_TIMEOUT_SECONDS,
                              num_retries=0, drop_params=True, **options)  # drop_params: e.g. temperature on reasoning models
        content = response.choices[0].message.content
        if not isinstance(content, str):
            raise RuntimeError('Model returned no text content')
        usage = getattr(response, 'usage', None)
        details = getattr(usage, 'completion_tokens_details', None)
        result = {'text': content, 'reasoning_effort': options.get('reasoning_effort'), 'seed': options.get('seed'),
                  'temperature': 0, 'system_fingerprint': getattr(response, 'system_fingerprint', None),
                  'reasoning_tokens': getattr(details, 'reasoning_tokens', None), 'prompt_tokens': getattr(usage, 'prompt_tokens', None),
                  'completion_tokens': getattr(usage, 'completion_tokens', None),
                  'finish_reason': getattr(response.choices[0], 'finish_reason', None),
                  'elapsed_seconds': time.perf_counter() - started,
                  'structured_output_mode': 'json_schema' if constrained else (options['response_format']['type'] if 'response_format' in options else 'prompt_only'),
                  'schema_constrained': constrained}
        return result if detailed else content


def create_clients(model=None, role_models=None):
    from .agent import ROLES
    overrides = role_models or {}
    if any(role not in ROLES for role in overrides):
        raise ValueError('Unknown agent role in model routing')
    default_model = model or config.LLM_LITELLM_MODEL_ID
    shared = {}
    clients = {}
    for role in ROLES:
        model_id = overrides.get(role, default_model)
        if model_id not in shared:
            shared[model_id] = LiteLLMClient(model_id)
        clients[role] = shared[model_id]
    return clients
