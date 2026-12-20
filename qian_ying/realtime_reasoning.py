"""Persistent GPT-Realtime-2.1 target-reasoning client for the robot controller."""
from __future__ import annotations

import atexit
import base64
import getpass
import hashlib
import json
import math
import os
import re
import threading
import time
from typing import Any

import numpy as np

from acoustic_robotics.astra import AstraAPIError, AstraClient

REALTIME_MODEL = 'gpt-realtime-2.1'


def validate_arguments(value: Any, schema: dict) -> None:
    """Validate the JSON-schema subset used by robot action and target proposals."""
    if 'anyOf' in schema or 'oneOf' in schema:
        key = 'anyOf' if 'anyOf' in schema else 'oneOf'
        matches = 0
        for option in schema[key]:
            try:
                validate_arguments(value, option)
            except ValueError:
                continue
            matches += 1
        if not matches or (key == 'oneOf' and matches != 1):
            raise ValueError('Argument does not match a permitted schema branch')
    expected = schema.get('type')
    type_checks = {
        'null': lambda x: x is None,
        'boolean': lambda x: isinstance(x, bool),
        'object': lambda x: isinstance(x, dict),
        'array': lambda x: isinstance(x, list),
        'string': lambda x: isinstance(x, str),
        'integer': lambda x: type(x) in (int, float) and math.isfinite(x) and x % 1 == 0,
        'number': lambda x: type(x) in (int, float) and math.isfinite(x),
    }
    types = [expected] if isinstance(expected, str) else expected
    if types and not any(kind in type_checks and type_checks[kind](value) for kind in types):
        raise ValueError('Argument has an invalid type')
    if 'enum' in schema and value not in schema['enum']:
        raise ValueError('Argument is outside its permitted values')
    if 'const' in schema and value != schema['const']:
        raise ValueError('Argument differs from its required value')
    if isinstance(value, dict):
        properties = schema.get('properties', {})
        if set(schema.get('required', [])) - value.keys():
            raise ValueError('A required argument is missing')
        if schema.get('additionalProperties') is False and value.keys() - properties.keys():
            raise ValueError('Unexpected argument fields')
        for key, item in value.items():
            if key in properties:
                validate_arguments(item, properties[key])
    elif isinstance(value, list):
        if len(value) < schema.get('minItems', 0) or len(value) > schema.get('maxItems', math.inf):
            raise ValueError('Argument array length outside bounds')
        if 'items' in schema:
            for item in value:
                validate_arguments(item, schema['items'])
    elif type(value) in (int, float):
        if value < schema.get('minimum', -math.inf) or value > schema.get('maximum', math.inf):
            raise ValueError('Numeric argument outside bounds')
    elif isinstance(value, str):
        if len(value) < schema.get('minLength', 0) or len(value) > schema.get('maxLength', math.inf):
            raise ValueError('String argument length outside bounds')


def audio_content(part: dict) -> dict:
    pcm = base64.b64decode(part['audio_url'].split(',', 1)[1], validate=True)
    sample_rate = int(part['format']['sample_rate'])
    if sample_rate <= 0 or len(pcm) % 2:
        raise ValueError('Invalid PCM audio input')
    samples = np.frombuffer(pcm, dtype='<i2')
    if sample_rate == 48000:
        samples = samples[:len(samples) // 2 * 2].astype(np.int32).reshape(-1, 2).mean(axis=1)
        pcm = samples.astype('<i2').tobytes()
    elif sample_rate != 24000 and len(samples):
        target = np.arange(round(len(samples) * 24000 / sample_rate)) * sample_rate / 24000
        pcm = np.interp(target, np.arange(len(samples)), samples).astype('<i2').tobytes()
    return {'type': 'input_audio', 'audio': base64.b64encode(pcm).decode('ascii')}


class RealtimeTargetClient(AstraClient):
    """One persistent socket; isolated observations and validated function proposals."""
    model = REALTIME_MODEL

    def __init__(self, api_key: str, *, timeout: float = 20):
        super().__init__(api_key, timeout=timeout)
        self._socket = None
        self._lock = threading.Lock()
        atexit.register(self.close)

    def close(self):
        if self._socket is not None:
            socket, self._socket = self._socket, None
            socket.close()

    def _event(self, deadline):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Realtime target deadline exceeded")
        event = json.loads(self._socket.recv(timeout=remaining))
        if event.get('type') == 'error':
            error = event.get('error') or {}
            code = error.get('code') or error.get('type') or 'unknown_error'
            param = error.get('param') or ''
            safe = ' '.join(str(x) for x in (code, param) if re.fullmatch(r'[a-zA-Z0-9_.\[\]-]{1,120}', str(x)))
            raise AstraAPIError(f'Realtime API rejected the event ({safe or "invalid request"})')
        return event

    def _connect(self):
        if self._socket is not None:
            return
        from websockets.sync.client import connect
        identifier = os.environ.get('OPENAI_SAFETY_IDENTIFIER') or hashlib.sha256(
            ('hebbian-robot:' + getpass.getuser()).encode('utf-8')
        ).hexdigest()
        self._socket = connect(f'wss://api.openai.com/v1/realtime?model={self.model}',
            additional_headers={'Authorization': f'Bearer {self._api_key}',
                                'OpenAI-Safety-Identifier': identifier},
            open_timeout=self.timeout, close_timeout=2, max_size=4*1024*1024)
        deadline = time.monotonic() + self.timeout
        while self._event(deadline).get('type') != 'session.created':
            pass
        self._socket.send(json.dumps({'type': 'session.update', 'session': {
            'type': 'realtime', 'output_modalities': ['text'], 'reasoning': {'effort': 'low'},
            'audio': {'input': {'format': {'type': 'audio/pcm', 'rate': 24000},
                                'turn_detection': None, 'noise_reduction': None}},
        }}))
        while self._event(deadline).get('type') != 'session.updated':
            pass

    def verify_model(self):
        with self._lock:
            self._connect()
        return self.model

    def respond_json(self, payload: dict):
        format_spec = payload['text']['format']
        schema, name = format_spec['schema'], format_spec['name']
        items = []
        for message in payload['input']:
            content = []
            for part in message['content']:
                if part['type'] == 'input_audio':
                    content.append(audio_content(part))
                elif part['type'] in ('input_text', 'input_image'):
                    content.append(part)
                else:
                    raise ValueError(f'Unsupported Realtime input type {part["type"]}')
            items.append({'type': 'message', 'role': message['role'], 'content': content})
        instructions = (payload.get('instructions', '') + '\nReturn exactly one proposal via the provided function. '
                        'The local controller validates its arguments and decides whether to execute.')
        response = {'conversation': 'none', 'input': items, 'instructions': instructions,
            'output_modalities': ['text'], 'reasoning': {'effort': 'low'},
            'tools': [{'type': 'function', 'name': name, 'description': 'Return the requested robot target proposal.',
                       'parameters': schema}], 'tool_choice': {'type': 'function', 'name': name},
            'max_output_tokens': payload.get('max_output_tokens', 400)}
        with self._lock:
            try:
                self._connect()
                self._socket.send(json.dumps({'type': 'response.create', 'response': response}))
                deadline = time.monotonic() + self.timeout
                while True:
                    event = self._event(deadline)
                    if event.get('type') == 'response.done':
                        result = event['response']
                        break
                calls = [item for item in result.get('output', []) if item.get('type') == 'function_call']
                if result.get('status') != 'completed' or len(calls) != 1 or calls[0].get('name') != name:
                    raise AstraAPIError('Realtime returned no complete target proposal')
                value = json.loads(calls[0]['arguments'])
                validate_arguments(value, schema)
                return value
            except (OSError, TimeoutError, ValueError, KeyError, RuntimeError) as error:
                self.close()
                if isinstance(error, AstraAPIError):
                    raise
                raise AstraAPIError(f'Realtime reasoning failed: {type(error).__name__}') from None
