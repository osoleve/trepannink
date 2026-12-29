"""Fixed synthetic sequences for release validation and matched continuations."""
from pathlib import Path

from trepannink.chat import encode_chat
from bench.precision import FORCED


def cases(root):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(Path(root) / "tokenizer.json"))
    tok.encode_special_tokens = True

    def ids(text):
        return tok.encode(text, add_special_tokens=False).ids

    tools = [{"type": "function", "function": {
        "name": "lookup_color", "description": "Look up an item's color.",
        "parameters": {"type": "object", "properties": {"item": {"type": "string"}},
                       "required": ["item"]}}}]
    question = [{"role": "user", "content": "Use lookup_color for the cube. What color is it?"}]
    base = encode_chat(tok, question, tools=tools, reasoning_effort="none")
    # The response is prefilled through the opening message marker. No name,
    # arguments or result have been generated yet. The tool is never executed.
    thought = ids('I need to use lookup_color with the item "cube" to answer this question.')
    prompt = base + [200001, 200008] + thought + [200010, 200001]
    call = ids("lookup_color") + [200049] + ids('{"name":"lookup_color","args":{"item":"cube"}}')
    return {"anchor": (list(FORCED), []),
            "prose": (ids("Rain fell through a hole in the roof. The bucket underneath was full of stars."), []),
            "count": (ids("1, 2, 3, 4, 5,"), ids("".join(f" {i}," for i in range(6, 22)))),
            "lookup": (prompt, call + [200010, 200006])}
