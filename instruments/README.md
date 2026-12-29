# Trepannink instrument room

Double-click any HTML file in a browser with JavaScript enabled. Each instrument works offline with its own example, keyboard controls and numerical inspector. Use the arrow keys for a single step and Space for playback. Choose a local recording to replace the example.

| Instrument | Question | Recording |
| --- | --- | --- |
| [01 · Differential Organ](organ.html) | Can the same choices conceal different internal states? | Greedy comparison HTML or its JSON payload |
| [02 · Switching Exchange](exchange.html) | Which experts did the router select at each layer visit? | One or two routing JSONL files |
| [03 · Probability Press](press.html) | How far behind the leader was the selected candidate? | Decision JSONL, including a growing local file |

Keep captures private. Token IDs can reveal text, and prefix digests can link histories. The instruments read local files in memory and have no network dependencies. Request selectors use order of appearance. The viewers do not audit the source recordings.

## 01 · Differential Organ

Start at decision four of the [published synthetic fork](../bench/native-results.md). Both runs choose the same eight tokens. Adding one to each coordinate after pass two changes the third pass through the final decision. The opening **area** shows endpoint RMS difference on a single scale across all passes and decisions. Hatching means no capture. The published excerpt supplies winning gaps only on decision four.

**Open comparison** accepts a [comparison report](../bench/compare.md) or the JSON object embedded in it, up to 16 MiB and 10,000 decisions. HTML is read as text. The comparison includes the first different choice and stops there, since later inputs would differ. D jumps to the first internal change, T to a choice split, and 1–3 isolate a pass. Press R twice to mark an export range.

**Perform** plays from the beginning. Escape returns to inspection. **Export** offers an SVG still, a ZIP of 1920 × 1080 PNGs with a JSON cue sheet, the cue sheet alone, and silent WebM where supported. Each PNG represents one decision. Holds are editorial. WebM follows the browser clock, so use the PNGs and cue sheet for repeatable timing. Exports omit token identifiers and raw logits. Even redacted measurements may be sensitive.

## 02 · Switching Exchange

The opening patchboard uses synthetic data. Choose **Open A** to load [routing diagnostics](../bench/routes.py), then **Compare B** for a second capture. Choose an input position. Drag the rotary switch or step through 48 visits, numbered 0–47. S jumps to the next visit with a different selected set. **Stop at switch** pauses playback there.

Each line contains a decimal string request, an integer position and 48 visits. Each visit supplies eight unique expert numbers from 0 through 127, eight corresponding weights and the corrected score gap between ranks eight and nine. Each bank connects its eight outputs in recorded order. A double ring marks a shared expert. Arrows pointing left and right identify selections unique to A and B. Inspect the table for exact weights, including changes when the selected sets agree.

The viewer matches common positions and excludes conflicts when both prefix digests are available. Without both digests it labels the comparison as positional only. Check input histories and model compatibility independently. Expert numbers are local to a layer. A changed selection alone cannot explain its cause. Each file may contain up to 5,000 position records or 64 MiB.

## 03 · Probability Press

The press opens on a synthetic sequence. **Open JSONL** replays [observation frames](../bench/observe.md). The server's `--observe` option writes the additional fields `top5_offsets`, `sampled` and `retained`. Older summaries provide only the leader and second-place offsets. The other slugs stay hidden when absent.

The paper strip prints the selected **rank**, including choices below the top five. The five type faces show softcapped logits relative to the highest score. Copper marks the actual choice when visible. The travel scale expands to the largest observed deficit for the selected request. Full softmax uses unit temperature over the whole vocabulary. This can differ from the probability used for sampling.

**Follow file** reads completed newline-terminated records from an append-only file in browsers with local file access. Scrub to pause automatic advance. **Latest** resumes it. Use **Stop following** to detach. Other browsers can reload a snapshot. Only one request is displayed at a time. Limits are 64 MiB, 50,000 frames and 1,000 requests per file.
