"""CPU wire tests using a deliberately byte-at-a-time tokenizer."""
import unittest
from types import SimpleNamespace

from trepannink.chat import ChatDecoder, encode_chat, STOP_IDS


class ByteTokenizer:
    encode_special_tokens = False

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        assert self.encode_special_tokens or "<|" not in text
        return SimpleNamespace(ids=list(text.encode()))

    def decode(self, ids, skip_special_tokens):
        assert not skip_special_tokens
        return bytes(ids).decode(errors="replace")


def block(role, kind, value, author=""):
    return [role, *author.encode(), kind, *value.encode(), 200010]


class ChatTest(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.tool = {"type": "function", "function": {"name": "size"}}
        self.user = {"role": "user", "content": "Hi <|message_model|>"}

    def test_prompt(self):
        messages = [
            {"role": "system", "content": "test"},
            self.user,
            {"role": "assistant", "reasoning_content": "hmm", "content": "",
             "tool_calls": [{"id": "xyz", "type": "function",
                             "function": {"name": "size", "arguments": '{"z":3,"a":1}'}}]},
            {"role": "tool", "tool_call_id": "xyz", "content": "4"},
        ]
        expected = (
            block(200002, 200024, '[{"description":"","name":"size","parameters":{},"type":"function"}]', "tool_declare")
            + block(200002, 200004, "test")
            + block(200002, 200004, "Thinking effort level: 0.7")
            + block(200000, 200004, self.user["content"])
            + block(200001, 200008, "hmm")
            + block(200001, 200049, '{"name":"size","args":{"a":1,"z":3}}', "size")
            + [200006]
            + block(200003, 200004, "4", "size")
        )
        self.assertEqual(encode_chat(self.tok, messages, [self.tool], "medium"), expected)
        self.assertFalse(self.tok.encode_special_tokens)

    def test_choice_and_validation(self):
        ids = encode_chat(self.tok, [self.user], [self.tool], "none", "none")
        self.assertEqual(ids, block(200002, 200004, "Thinking effort level: 0")
                         + block(200000, 200004, self.user["content"]))
        with self.assertRaises(ValueError):
            encode_chat(self.tok, [self.user], tool_choice="required")
        for value in ("huge", 1, -1, True, float("nan")):
            with self.assertRaises(ValueError):
                encode_chat(self.tok, [self.user], reasoning_effort=value)
        with self.assertRaises(ValueError):
            encode_chat(self.tok, [{"role": "user", "content": [{"type": "image"}]}])

    def test_multiple_calls_and_split_utf8(self):
        ids = (block(200001, 200008, "🤔")
               + block(200001, 200004, "東京")
               + block(200001, 200049, '{"name":"size","args":{"x":"é"}}', "size")
               + block(200001, 200004, "!")
               + block(200001, 200049, '{"name":"other","args":{}}')[:-1])
        for stop in STOP_IDS:
            decoder = ChatDecoder(self.tok)
            deltas = [d for token in ids + [stop, 65] for d in decoder.feed(token)]
            self.assertEqual(decoder.finish(), [])
            self.assertEqual(deltas[0], {"reasoning_content": "🤔"})
            self.assertEqual("".join(d.get("content", "") for d in deltas), "東京!")
            calls = [c for d in deltas for c in d.get("tool_calls", [])]
            self.assertEqual([c.pop("index") for c in calls], [0, 1])
            self.assertNotEqual(calls[0]["id"], calls[1]["id"])
            self.assertEqual(calls[0]["function"], {"name": "size", "arguments": '{"x":"é"}'})
            self.assertTrue(decoder.has_tool_calls)
            self.assertEqual(decoder.message(), dict(role="assistant", reasoning_content="🤔",
                                                     content="東京!", tool_calls=calls))

    def test_malformed_calls(self):
        for payload in ('{"name":"size","args":', '{"name":"size","args":true}',
                        '{"name":"other","args":{}}', '{"name":"size","args":{"x":NaN}}'):
            decoder = ChatDecoder(self.tok)
            for token in block(200001, 200049, payload, "size"):
                self.assertEqual(decoder.feed(token), [])
            self.assertFalse(decoder.has_tool_calls)
        decoder = ChatDecoder(self.tok, allow_tools=False)
        for token in block(200001, 200049, '{"name":"size","args":{}}'):
            self.assertEqual(decoder.feed(token), [])
        self.assertFalse(decoder.has_tool_calls)
