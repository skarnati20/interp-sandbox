"""Incremental Qwen/Hermes parsing without exposing tool markup as speech."""
from __future__ import annotations

import json
import math
import re
import uuid


class HermesParser:
    """Emit native deltas; retain malformed calls for upstream protocol grading."""

    MARKERS = ("<tool_call", "</tool_call>", "<think>", "</think>")

    def __init__(self, *, reasoning_open: bool = False, allow_parallel: bool = True):
        self.buffer = ""
        self.mode = "reasoning_content" if reasoning_open else "content"
        self.message = {"role": "assistant", "content": None}
        self.errors = []
        self.allow_parallel = allow_parallel
        self.tool_opening = False
        self.tool_scan = 0
        self.tool_quoted = self.tool_escaped = False

    def _text(self, text):
        if not text:
            return []
        self.message[self.mode] = (self.message.get(self.mode) or "") + text
        return [{self.mode: text}]

    def _call(self, raw, invalid_reason=None):
        name = "__invalid_tool_call__"
        if not self.allow_parallel and self.message.get("tool_calls"):
            invalid_reason = "parallel_tool_calls=False forbids a second tool call"
        try:
            if invalid_reason:
                raise ValueError(invalid_reason)
            name, arguments = self._decode_call(raw)
        except (ValueError, KeyError, TypeError) as error:
            name = self._recover_name(raw)
            # JSON decoding must fail in the official endpoint, yielding its
            # native ModelProtocolError instead of a provider retry or speech.
            arguments = "INVALID_TOOL_CALL: " + raw
            self.errors.append(str(error))
        calls = self.message.setdefault("tool_calls", [])
        index = len(calls)
        call = {"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                "function": {"name": name, "arguments": arguments}}
        calls.append(call)
        deltas = [{"tool_calls": [{"index": index, "id": call["id"], "type": "function",
                                    "function": {"name": name, "arguments": ""}}]}]
        for offset in range(0, len(arguments), 256):
            deltas.append({"tool_calls": [{"index": index, "function": {"arguments": arguments[offset:offset + 256]}}]})
        return deltas

    def _recover_name(self, raw):
        match = re.search(r'"name"\s*:\s*"([^"\\]+)"', raw)
        return match.group(1) if match else "__invalid_tool_call__"

    def _decode_call(self, raw):
        value = json.loads(raw)
        if not isinstance(value, dict) or not isinstance(value.get("name"), str) or not value["name"]:
            raise ValueError("Tool call needs a nonempty name")
        args = value["arguments"]
        if isinstance(args, str):
            if not isinstance(json.loads(args), dict):
                raise ValueError("Tool arguments must be an object")
            arguments = args
        elif isinstance(args, dict):
            arguments = json.dumps(args, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        else:
            raise ValueError("Tool arguments must be an object")
        return value["name"], arguments

    def _tool_end(self):
        marker = "</tool_call>"
        while self.tool_scan < len(self.buffer):
            character = self.buffer[self.tool_scan]
            if self.tool_quoted:
                if self.tool_escaped:
                    self.tool_escaped = False
                elif character == "\\":
                    self.tool_escaped = True
                elif character == '"':
                    self.tool_quoted = False
            elif character == '"':
                self.tool_quoted = True
            elif character == "<":
                if self.buffer.startswith(marker, self.tool_scan):
                    return self.tool_scan
                if marker.startswith(self.buffer[self.tool_scan:]):
                    return -1  # Keep a partial delimiter for the next fragment.
            self.tool_scan += 1
        return -1

    def feed(self, text: str, *, final: bool = False) -> list[dict]:
        self.buffer += text
        deltas = []
        while self.buffer:
            if self.mode == "tool":
                if self.tool_opening:
                    if self.buffer.startswith(">"):
                        self.buffer = self.buffer[1:]
                    else:
                        self.buffer = "INVALID_OPEN_TAG: " + self.buffer
                    self.tool_opening = False
                end = self._tool_end()
                if end < 0:
                    if final:
                        deltas.extend(self._call(self.buffer, "Unclosed <tool_call>"))
                        self.buffer = ""
                        self.mode = "content"
                    break
                deltas.extend(self._call(self.buffer[:end]))
                self.buffer = self.buffer[end + len("</tool_call>"):]
                self.mode = "content"
                continue
            allowed_markers = ("</think>",) if self.mode == "reasoning_content" else self.MARKERS
            markers = [(self.buffer.find(marker), marker) for marker in allowed_markers if marker in self.buffer]
            if markers:
                offset, marker = min(markers)
                deltas.extend(self._text(self.buffer[:offset]))
                self.buffer = self.buffer[offset + len(marker):]
                if marker == "</tool_call>":
                    deltas.extend(self._call(marker, "Unexpected tool-call closing tag"))
                    continue
                self.mode = {"<tool_call": "tool", "<think>": "reasoning_content", "</think>": "content"}[marker]
                self.tool_opening = marker == "<tool_call"
                if self.tool_opening:
                    self.tool_scan = 0
                    self.tool_quoted = self.tool_escaped = False
                continue
            if final:
                # A truncated opening tag is a malformed call, never speech.
                partial = re.search(r"<tool[^>]*$", self.buffer) if self.mode == "content" else None
                if partial:
                    deltas.extend(self._text(self.buffer[:partial.start()]))
                    deltas.extend(self._call(self.buffer[partial.start():], "Truncated tool-call tag"))
                else:
                    deltas.extend(self._text(self.buffer))
                self.buffer = ""
            else:
                keep = max((length for marker in allowed_markers for length in range(1, len(marker))
                            if self.buffer.endswith(marker[:length])), default=0)
                safe = len(self.buffer) - keep
                deltas.extend(self._text(self.buffer[:safe]))
                self.buffer = self.buffer[safe:]
            break
        if final and self.mode == "tool" and not self.buffer:
            deltas.extend(self._call("", "Unclosed <tool_call>"))
            self.mode = "content"
        return deltas


class Qwen35XMLParser(HermesParser):
    """Qwen3.5-family function/parameter wire format, using native tool schemas.

    This format is XML-like, not entity-escaped XML: the official template emits
    string values verbatim and JSON-encodes non-string values. Never unescape or
    strip string contents beyond the template's one framing newline.
    """

    def __init__(self, *, tools=None, **kwargs):
        super().__init__(**kwargs)
        self.schemas = {tool["function"]["name"]: tool["function"].get("parameters", {})
                        for tool in (tools or []) if isinstance(tool.get("function"), dict) and "name" in tool["function"]}
        self.in_parameter = False

    def _recover_name(self, raw):
        match = re.search(r"<function=([A-Za-z_][A-Za-z0-9_.-]*)>", raw)
        return match.group(1) if match else "__invalid_tool_call__"

    def _tool_end(self):
        if self.tool_scan == 0:
            self.in_parameter = False
        while self.tool_scan < len(self.buffer):
            markers = ("</parameter>",) if self.in_parameter else ("<parameter=", "</tool_call>")
            found = [(self.buffer.find(marker, self.tool_scan), marker) for marker in markers
                     if self.buffer.find(marker, self.tool_scan) >= 0]
            if not found:
                keep = max((length for marker in markers for length in range(1, len(marker))
                            if self.buffer.endswith(marker[:length])), default=0)
                self.tool_scan = len(self.buffer) - keep
                return -1
            offset, marker = min(found)
            if marker == "</tool_call>":
                return offset
            if marker == "<parameter=":
                end = self.buffer.find(">", offset)
                if end < 0:
                    self.tool_scan = offset
                    return -1
                self.in_parameter = True
                self.tool_scan = end + 1
            else:
                self.in_parameter = False
                self.tool_scan = offset + len(marker)
        return -1

    @staticmethod
    def _framing(text):
        if text.startswith("\r\n"):
            text = text[2:]
        elif text.startswith("\n"):
            text = text[1:]
        if text.endswith("\r\n"):
            text = text[:-2]
        elif text.endswith("\n"):
            text = text[:-1]
        return text

    def _value(self, text, schema, root):
        if isinstance(schema.get("$ref"), str) and schema["$ref"].startswith("#/"):
            target = root
            for key in schema["$ref"][2:].split("/"):
                target = target[key.replace("~1", "/").replace("~0", "~")]
            schema = target
        types = schema.get("type")
        types = {types} if isinstance(types, str) else set(types or [])
        for option in schema.get("anyOf", []) + schema.get("oneOf", []):
            if isinstance(option, dict) and isinstance(option.get("type"), str):
                types.add(option["type"])
        if "null" in types and text.strip() == "null":
            return None
        if "string" in types:
            return text
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            if not types:
                return text
            raise ValueError("Non-string XML tool parameter must contain JSON")
        if not types:
            return value
        valid = (("integer" in types and type(value) is int)
                 or ("number" in types and (type(value) is int or type(value) is float and math.isfinite(value)))
                 or ("boolean" in types and type(value) is bool)
                 or ("array" in types and isinstance(value, list))
                 or ("object" in types and isinstance(value, dict))
                 or ("null" in types and value is None))
        if not valid:
            raise ValueError("XML tool parameter does not match its declared JSON type")
        return value

    def _decode_call(self, raw):
        function = re.fullmatch(r"\s*<function=([A-Za-z_][A-Za-z0-9_.-]*)>(.*?)</function>\s*", raw, re.DOTALL)
        if not function:
            raise ValueError("Expected a complete Qwen function block")
        name, body = function.groups()
        schema = self.schemas.get(name, {})
        properties = schema.get("properties", {})
        arguments, position = {}, 0
        while position < len(body):
            if not body[position:].strip():
                break
            parameter = re.match(r"\s*<parameter=([A-Za-z_][A-Za-z0-9_.-]*)>", body[position:])
            if not parameter:
                raise ValueError("Expected a complete Qwen parameter block")
            key = parameter.group(1)
            if key in arguments:
                raise ValueError("Duplicate Qwen tool parameter")
            start = position + parameter.end()
            end = body.find("</parameter>", start)
            if end < 0:
                raise ValueError("Unclosed Qwen parameter block")
            text = self._framing(body[start:end])
            arguments[key] = self._value(text, properties.get(key, {}), schema)
            position = end + len("</parameter>")
        return name, json.dumps(arguments, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
