"""Outcome-free exact-length capacity prompts; tokenizer-only and offline.

No weights, model endpoints, task data, credentials or execution environments
are needed. Cached tokenizer bytes must match the authenticated service health.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re

from .common import digest

MODEL = "Qwen/Qwen3.8-27B"
REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
CONTEXT_LIMIT = 262144
CAPACITY_TARGETS = (32768, 65536, 131072, 258048, 262143)
CAPACITY_TOOLS = []
_TEMPLATE_KWARGS = {"enable_thinking": False, "preserve_thinking": True}
_SYSTEM = "Synthetic context-capacity measurement. Reply with a neutral acknowledgement."
_SEEDS = (" x", " capacity", " neutral", " synthetic", " item", " tree", " record", " z", " a", "0", " b")
# Provenance: committed tests/fixtures/qwen3_8_27b/source.json records the
# immutable HF source URL/revision and these metadata-file hashes. Its adjacent
# tokenizer_config.json/chat_template.jinja bytes are checked by offline tests.
# These fixtures do not claim tokenizer.json or model weights are cached.
_CONFIG_SHA256 = "207c03c41a06a9c3b0cc527d8a56115159c1eac6b59a4ffae85b646e773d074e"
_TEMPLATE_SHA256 = "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375"


def _health(info):
    if not isinstance(info, dict):
        raise ValueError("Authenticated tokenizer health must be an object")
    expected = {"model": MODEL, "model_revision": REVISION, "resolved_model_revision": REVISION,
                "tokenizer": MODEL, "tokenizer_revision": REVISION, "resolved_tokenizer_revision": REVISION,
                "context_limit": CONTEXT_LIMIT, "tool_parser_family": "qwen3_5_xml"}
    if any(info.get(key) != value for key, value in expected.items()) or type(info.get("context_limit")) is not int:
        raise ValueError("Capacity prompts require the fixed Qwen3.8 model/tokenizer revision and262144-token service")
    kwargs = info.get("chat_template_kwargs")
    if (kwargs != _TEMPLATE_KWARGS or not isinstance(kwargs, dict)
            or any(type(value) is not bool for value in kwargs.values())):
        raise ValueError("Capacity template requires enable_thinking=false,preserve_thinking=true exactly")
    for key in ("tokenizer_sha256", "chat_template_sha256"):
        if not isinstance(info.get(key), str) or not re.fullmatch(r"[0-9a-f]{64}", info[key]):
            raise ValueError(f"Authenticated health requires {key}")
    return info


def _tools(tools):
    selected = CAPACITY_TOOLS if tools is None else tools
    if not isinstance(selected, list) or selected:
        raise ValueError("Synthetic capacity requests must use tools=[]")
    return []


def _tokenizer_identity(tokenizer, info):
    _health(info)
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        raise ValueError("Capacity validation requires the service's exact fast tokenizer backend")
    observed = hashlib.sha256(backend.to_str().encode()).hexdigest()
    if observed != info["tokenizer_sha256"]:
        local = {name: importlib.metadata.version(name) for name in ("transformers", "tokenizers")}
        raise ValueError(f"Tokenizer backend hash differs from authenticated health; localsoftware={local}, "
                         f"servicesoftware={info.get('software_versions')}. Use matching tokenizer software; identity is not relaxed.")
    template = tokenizer.get_chat_template(tools=[])
    if not isinstance(template, str) or hashlib.sha256(template.encode()).hexdigest() != info["chat_template_sha256"]:
        raise ValueError("Chat-template hash differs from authenticated service health")


def _cached_file(repo_id, filename, *, cache_dir):
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(repo_id, filename, revision=REVISION, local_files_only=True, cache_dir=cache_dir))
    snapshot = path.parent
    repository = snapshot.parent.parent
    if (path.name != filename or snapshot.name != REVISION or snapshot.parent.name != "snapshots"
            or repository.name != "models--" + MODEL.replace("/", "--") or not path.is_file()
            or not path.resolve().is_relative_to(repository.resolve())):
        raise ValueError(f"Cannot prove the cached immutable tokenizer snapshot for {filename}")
    return path


def load_capacity_tokenizer(info, *, cache_dir=None):
    """Load only already-cached pinned tokenizer files, never model weights.

    A local cache miss is an error; neither Hub metadata nor files are fetched.
    """
    _health(info)
    if info["chat_template_sha256"] != _TEMPLATE_SHA256:
        raise ValueError("Authenticated health differs from the frozen pinned Qwen chat template")
    paths = {name: _cached_file(MODEL, name, cache_dir=cache_dir)
             for name in ("tokenizer_config.json", "chat_template.jinja", "tokenizer.json")}
    if len({path.parent for path in paths.values()}) != 1:
        raise ValueError("Tokenizer files do not share one immutable cached snapshot")
    for name, expected in (("tokenizer_config.json", _CONFIG_SHA256), ("chat_template.jinja", _TEMPLATE_SHA256)):
        if hashlib.sha256(paths[name].read_bytes()).hexdigest() != expected:
            raise ValueError(f"Pinned cached tokenizer metadata changed: {name}")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True,
                                              trust_remote_code=False, cache_dir=cache_dir)
    resolved = tokenizer.init_kwargs.get("_commit_hash")
    if resolved is not None and resolved != REVISION:
        raise ValueError("Loaded tokenizer resolved to a different immutable revision")
    tokenizer.init_kwargs["_commit_hash"] = REVISION
    _tokenizer_identity(tokenizer, info)
    return tokenizer


def _messages(content):
    return [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": content}]


def _validate_messages(messages):
    if (not isinstance(messages, list) or len(messages) != 2
            or any(not isinstance(message, dict) or set(message) != {"role", "content"} for message in messages)
            or [message["role"] for message in messages] != ["system", "user"]
            or messages[0]["content"] != _SYSTEM or not isinstance(messages[1]["content"], str)):
        raise ValueError("Capacity messages must contain only the fixed synthetic system message and one text user message")


def render_capacity_ids(tokenizer, info, messages, *, tools=None):
    """Use exactly the inference service's prepare() template arguments."""
    _tokenizer_identity(tokenizer, info)
    _validate_messages(messages)
    ids = tokenizer.apply_chat_template(deepcopy(messages), tools=_tools(tools), tokenize=True,
                                        add_generation_prompt=True, return_dict=False, **deepcopy(info["chat_template_kwargs"]))
    if not isinstance(ids, list) or not ids or any(type(token) is not int or token < 0 for token in ids):
        raise ValueError("Chat template did not produce exact integer token IDs")
    return ids


def _encode(tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not isinstance(ids, list) or any(type(token) is not int or token < 0 for token in ids):
        raise ValueError("Tokenizer encode must produce integer token IDs")
    return ids


def _decode(tokenizer, ids):
    text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if not isinstance(text, str):
        raise ValueError("Tokenizer decode must produce exact text")
    return text


def _stable_units(tokenizer, info, tools):
    seen = set(getattr(tokenizer, "all_special_ids", []))
    count = 0
    for seed in _SEEDS:
        for token in _encode(tokenizer, seed):
            if token in seen:
                continue
            seen.add(token)
            text = _decode(tokenizer, [token])
            if not text or not text.isascii() or not any(character.isalnum() for character in text):
                continue
            lengths = []
            for repetitions in (8, 9, 32, 33):
                ids = [token] * repetitions
                decoded = _decode(tokenizer, ids)
                if _encode(tokenizer, decoded) != ids:
                    break
                lengths.append(len(render_capacity_ids(tokenizer, info, _messages(decoded), tools=tools)))
            if len(lengths) == 4 and [value - n for value, n in zip(lengths, (8, 9, 32, 33))].count(lengths[0] - 8) == 4:
                yield token, lengths[0] - 8
                count += 1
                if count >= 8:
                    return


def build_capacity_messages(tokenizer, info, target, *, tools=None):
    """Construct a precise rendered length in O(target) work per bounded trial.

    Small probes discover a decoded single-token filler stable under repeated
    BPE encoding and chat boundaries. Whole-length roundtrips and final template
    IDs are checked; no word-count approximation or growing one-token loop is used.
    """
    _tokenizer_identity(tokenizer, info)
    tools = _tools(tools)
    if type(target) is not int or not 1 <= target < CONTEXT_LIMIT:
        raise ValueError("Target must be a positive integer leaving room for max_tokens=1")
    for token, overhead in _stable_units(tokenizer, info, tools):
        repetitions = target - overhead
        for _ in range(3):
            if repetitions < 8:
                break
            filler_ids = [token] * repetitions
            content = _decode(tokenizer, filler_ids)
            if _encode(tokenizer, content) != filler_ids:
                break
            messages = _messages(content)
            rendered = render_capacity_ids(tokenizer, info, messages, tools=tools)
            difference = target - len(rendered)
            if difference == 0:
                text = tokenizer.apply_chat_template(deepcopy(messages), tools=[], tokenize=False,
                                                     add_generation_prompt=True, return_dict=False, **deepcopy(info["chat_template_kwargs"]))
                if _encode(tokenizer, text) != rendered:
                    raise ValueError("Rendered template text does not roundtrip to its exact token IDs")
                return messages
            repetitions += difference
    raise ValueError("Cannot construct an exactly sized decoded stable filler for this verified tokenizer/template")


def rendered_capacity_identity(tokenizer, info, messages, *, tools=None):
    ids = render_capacity_ids(tokenizer, info, messages, tools=tools)
    return {"prompt_tokens": len(ids), "prompt_token_ids": ids, "prompt_token_ids_sha256": digest(ids),
            "messages_sha256": digest(messages), "content_sha256": hashlib.sha256(messages[1]["content"].encode()).hexdigest(),
            "tools_sha256": digest([]), "tokenizer_sha256": info["tokenizer_sha256"],
            "chat_template_sha256": info["chat_template_sha256"], "chat_template_kwargs": deepcopy(info["chat_template_kwargs"]),
            "add_generation_prompt": True, "max_tokens": 1}
