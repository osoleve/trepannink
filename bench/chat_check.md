# Synthetic chat acceptance screen

Python 3.11+, standard library only. From the repository root:

```sh
python -B -m unittest bench.test_chat_check
```

Tests replace the HTTP transport; they need no server. To opt in separately,
set `PORT` and `MODEL` for an **isolated test server with tool execution off**:

```sh
python -B bench/chat_check.py --port "$PORT" --model "$MODEL"
```

Direct HTTP to 127.0.0.1 only. No proxy, redirect following, keys, external
inputs or function execution. Each response is capped at 1 MiB with a 60 s
socket timeout (not a total deadline). The server may log requests. The client
prints only status, stage and fixed diagnostics, never generated text.

One model-list GET and five synthetic chat POSTs exercise this profile:

- Exact listed model, unique completion IDs, one assistant choice at index
  zero and positive token counts with consistent totals. IDs use 1–256 ASCII
  letters, digits or `_.:/-`.
- Plain answer, then a one-token length probe. A length finish must consume
  the requested budget. A natural stop at one token cannot prove truncation.
- UTF-8 data-only SSE with optional comments, assistant role first, stable ID,
  one finish, then one empty-choice usage chunk and terminal `[DONE]`.
- Automatic selection of a fake color lookup. Every call must have a distinct
  ID and JSON string arguments matching exactly the one allowed object.
  Duplicate keys and nonfinite numbers fail. A separate scripted conversation
  supplies a matching assistant call and tool result even if auto chose text.
  No server output is ever sent back.

Exit **0** means all probes demonstrated the requested behavior. **1** means
transport failure or profile violation. **2** with `inconclusive` means a valid
response did not exercise the target (no automatic call, natural short stop,
reasoning without visible text or exhausted answer budget). A later failure
wins. Argument parsing errors also exit 2 with usage on stderr.

This checks buffered wire structure, not delivery latency, cancellation,
streamed tool calls, semantic use of the result, exact token accounting,
model fidelity, vision, context length, performance or deployment readiness.
It is a narrow acceptance profile, not a general API validator.
