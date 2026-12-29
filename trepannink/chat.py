"""Inkling 2 chat wire format for the release tokenizer.

Framing happens in token space. Literal marker spellings in text are data.
Function choice is prompted, not enforced by constrained generation.
"""
import json
from copy import deepcopy
from decimal import Decimal
from uuid import uuid4

STOP_IDS = (200006, 199999)
_USER, _MODEL, _SYSTEM, _TOOL = range(200000, 200004)
_IMAGE, IMAGE_TOKEN = 200005, 200054
_TEXT, _THINK, _END, _ERROR, _XML, _CALL = 200004, 200008, 200010, 200022, 200024, 200049
_ROLES = {"user": _USER, "assistant": _MODEL, "system": _SYSTEM,
          "developer": _SYSTEM, "tool": _TOOL}
_EFFORT = {"none": 0, "minimal": .1, "low": .2, "medium": .7,
           "high": .9, "xhigh": .99, "max": .99}


def _effort(value):
    if value is None:
        value = .9
    if isinstance(value, str):
        value = float(_EFFORT.get(value.strip(), value))
    if type(value) not in (int, float) or not 0 <= value <= .99:
        raise ValueError("reasoning_effort must be between 0 and 0.99")
    hundredths = round(round(value * 1000) / 1000 * 100)
    return f"Thinking effort level: {hundredths / 100:g}"


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _wire_json(value, *, schema=False):
    """Schemas sort recursively. Invocation order is fixed by the caller."""
    if isinstance(value, dict):
        keys = sorted(value) if schema else value
        return "{" + ",".join(
            _json(k) + ":" + _wire_json(value[k], schema=schema) for k in keys
        ) + "}"
    if isinstance(value, list):
        return "[" + ",".join(_wire_json(v, schema=schema) for v in value) + "]"
    if type(value) is int and not -(2**63) <= value < 2**64:
        try:
            value = float(value)
        except OverflowError as exc:
            raise ValueError("number out of range") from exc
    raw = _json(value)
    if isinstance(value, float) and "e" in raw:
        base, power = raw.split("e")
        if int(power) == -5:
            return format(Decimal(raw), "f")
        return base + "e" + format(int(power), "+d" if schema else "d")
    return raw


def _object(value):
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def _array(value):
    if not isinstance(value, list):
        raise ValueError("expected a JSON array")
    return value


def _string(value):
    if not isinstance(value, str):
        raise ValueError("expected a string")
    return value


def _function(item):
    if _object(item).get("type", "function") != "function":
        raise ValueError("only function tools are supported")
    fn = _object(item.get("function", item))
    if not _string(fn.get("name")).strip():
        raise ValueError("empty function name")
    return fn


def _declaration(tools, choice, parallel):
    if not isinstance(parallel, bool):
        raise ValueError("parallel_tool_calls must be boolean")
    if choice == "none":
        return [], ""
    name = None
    if isinstance(choice, dict):
        name = _function(choice)["name"]
    elif choice not in (None, "auto", "required"):
        raise ValueError("unsupported tool_choice")
    specs = []
    for tool in _array([] if tools is None else tools):
        fn = _function(tool)
        if name is None or name == fn["name"]:
            params = fn.get("parameters")
            specs.append(dict(name=fn["name"], type="function",
                              description=_string(fn.get("description") or ""),
                              parameters={} if params is None else _object(params)))
    if (name or choice == "required") and not specs:
        raise ValueError("tool_choice requires a matching function")
    instruction = ""
    if name:
        once = "" if parallel else " exactly once"
        instruction = f"Call the function named {json.dumps(name)}{once} in your next response."
    elif choice == "required":
        count = "at least one" if parallel else "exactly one"
        instruction = f"Call {count} of the provided functions in your next response."
    elif specs and not parallel:
        instruction = "If you call a function, call at most one function in your next response."
    return specs, instruction


def _parts(content):
    if content is None:
        return
    if isinstance(content, str):
        yield _TEXT, content
        return
    for part in _array(content):
        if isinstance(part, str):
            yield _TEXT, part
            continue
        kind = _object(part).get("type")
        if kind in (None, "text", "input_text", "tool_error"):
            yield _ERROR if kind == "tool_error" else _TEXT, part.get("text", "")
        elif kind == "thinking":
            yield _THINK, part.get("thinking", "")
        elif kind in ("image_url", "input_image", "image"):
            yield _IMAGE, None
        else:
            raise ValueError("unsupported chat content type")


def encode_chat(tokenizer, messages, tools=None, reasoning_effort=None,
                tool_choice=None, parallel_tool_calls=True, *, image_counts=()) -> list[int]:
    """Return prompt IDs with closed history and no assistant prefill."""
    if not _array(messages):
        raise ValueError("messages cannot be empty")
    prompt = []
    counts = iter(image_counts)

    def append_text(text):
        nonlocal tokenizer
        if "<|" in _string(text) and not tokenizer.encode_special_tokens:
            # Avoid changing a shared tokenizer when a caller uses its defaults.
            tokenizer = deepcopy(tokenizer)
            tokenizer.encode_special_tokens = True
        prompt.extend(tokenizer.encode(text, add_special_tokens=False).ids)

    def block(role, marker, text, author=None):
        prompt.append(role)
        if author:
            append_text(author)
        prompt.append(marker)
        if marker == _IMAGE:
            count = next(counts, None)
            if role not in (_USER, _TOOL) or type(count) is not int or count <= 0:
                raise ValueError("expected a prepared image in a user or tool message")
            prompt.extend([IMAGE_TOKEN] * count)
        else:
            append_text(text)
        prompt.append(_END)

    specs, instruction = _declaration(tools, tool_choice, parallel_tool_calls)
    if specs:
        block(_SYSTEM, _XML, _wire_json(specs, schema=True), "tool_declare")
    effort = _effort(reasoning_effort)
    names = {}
    for i, message in enumerate(messages):
        role_name = _object(message).get("role")
        role = _ROLES.get(_string(role_name))
        if role is None:
            raise ValueError("unsupported role")
        content = message.get("content")
        if i == 0 and instruction:
            if role != _SYSTEM:
                effort += "\n\n" + instruction
            elif not content:
                content = instruction
            elif isinstance(content, str):
                content += "\n\n" + instruction
            else:
                content = [*_array(content), instruction]
        if effort and role != _SYSTEM:
            block(_SYSTEM, _TEXT, effort)
            effort = None

        start = len(prompt)
        author = None
        calls = []
        if role == _TOOL:
            author = message.get("name") or names.get(str(message.get("tool_call_id")))
        if role == _MODEL:
            thinking = message.get("reasoning")
            if thinking is None:
                thinking = message.get("reasoning_content")
            if thinking is not None and _string(thinking):
                block(role, _THINK, thinking)
            if message.get("tool_calls") is not None:
                calls = _array(message["tool_calls"])
            if content == "" and (thinking or calls):
                content = None
        for kind, text in _parts(content):
            block(role, kind, text, author)
        for call in calls:
            fn = _function(call)
            name = fn["name"]
            if call.get("id"):
                names[str(call["id"])] = name
            args = fn.get("arguments", {})
            if args is None or (isinstance(args, str) and not args.strip()):
                args = {}
            elif isinstance(args, str):
                args = json.loads(args)
            ordered = dict(sorted(_object(args).items()))
            block(role, _CALL, _wire_json(dict(name=name, args=ordered)), name)
        if len(prompt) == start:
            raise ValueError("message has no content")
        if role == _MODEL:
            prompt.append(STOP_IDS[0])
    if effort:
        block(_SYSTEM, _TEXT, effort)
    if any(True for _ in counts):
        raise ValueError("unused image counts")
    return prompt


class ChatDecoder:
    """One response. Feed generated IDs, finish once, then read message().

    A tool payload must be valid in full. Invalid or partial JSON is never
    converted into a function call. No functions are executed here.
    """

    def __init__(self, tokenizer, allow_tools=True, *, tool_names=None, parallel=True):
        self.tokenizer = tokenizer
        self.allow_tools = allow_tools
        self.tool_names = tool_names
        self.parallel = parallel
        self.kind = None
        self.pending = []
        self.author = ""
        self.payload = []
        self.text = []
        self.reasoning = []
        self.calls = []
        self.done = False

    @property
    def has_tool_calls(self):
        return bool(self.calls)

    def _flush(self, final):
        if not self.pending:
            return []
        piece = self.tokenizer.decode(self.pending, skip_special_tokens=False)
        # Byte-level BPE may end halfway through a UTF-8 code point.
        if not final and piece.endswith("\ufffd"):
            return []
        self.pending.clear()
        if self.kind == _MODEL:
            self.author += piece
        elif self.kind == _CALL:
            self.payload.append(piece)
        elif self.kind == _THINK:
            self.reasoning.append(piece)
            return [{"reasoning_content": piece}]
        elif self.kind == _TEXT:
            self.text.append(piece)
            return [{"content": piece}]
        return []

    def _call(self):
        try:
            data = _object(json.loads("".join(self.payload)))
            name = _string(data.get("name", self.author))
            if (not name.strip() or (self.author and name != self.author)
                    or (self.tool_names is not None and name not in self.tool_names)
                    or (self.calls and not self.parallel)):
                return []
            args = _json(_object(data.get("args")))
            (name + args).encode("utf-8")
        except (ValueError, RecursionError):
            return []
        call = dict(id="call_" + uuid4().hex, type="function",
                    function=dict(name=name, arguments=args))
        self.calls.append(call)
        return [{"tool_calls": [dict(index=len(self.calls) - 1, **call)]}]

    def feed(self, token_id: int) -> list[dict]:
        if self.done:
            return []
        if token_id in STOP_IDS:
            return self.finish(stopped=True)
        if token_id < 199998:
            self.pending.append(token_id)
            return self._flush(False)

        out = self._flush(True)
        if self.kind == _CALL and token_id == _END and self.allow_tools:
            out.extend(self._call())
        if self.kind != _MODEL or token_id != _CALL:
            self.author = ""
        self.payload.clear()
        self.kind = token_id
        return out

    def finish(self, *, stopped=False) -> list[dict]:
        if self.done:
            return []
        self.done = True
        out = self._flush(True)
        # A length cutoff can land on syntactically valid JSON before the
        # model has closed its call. Only explicit termination commits it.
        if stopped and self.kind == _CALL and self.allow_tools:
            out.extend(self._call())
        return out

    def message(self) -> dict:
        result = dict(role="assistant", content="".join(self.text) or None)
        if self.reasoning:
            result["reasoning_content"] = "".join(self.reasoning)
        if self.calls:
            result["tool_calls"] = self.calls
        return result
