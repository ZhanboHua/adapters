# ERQA

## Overview

This adapter converts all 400 questions in [ERQA](https://github.com/embodiedreasoning/ERQA) to independent Linux tasks for Harbor. It preserves all 630 image occurrences. The dataset ID proposed for publication is `google-deepmind/erqa`. Use local paths until publication.

## What is ERQA?

Google DeepMind's Embodied Reasoning QA benchmark tests visual understanding of physical scenes and actions. Each question has four options. The released data contains 287 single-image and 113 multi-image questions. A question can contain up to 16 images. See [Gemini Robotics, Section 2.1](https://storage.googleapis.com/deepmind-media/gemini-robotics/gemini_robotics_report.pdf#page=4).

## Adapter Features

The generator verifies the [source revision](https://github.com/embodiedreasoning/ERQA/tree/5bba488252c5b345a43335bfb9239b6bf12bd91c), TFRecord SHA-256 and record CRC32Cs. A task keeps its zero-based record number in every split. The adapter decodes the original images with TensorFlow and serializes them as PNG with Pillow, following the [reference OpenAI path](https://github.com/embodiedreasoning/ERQA/blob/5bba488252c5b345a43335bfb9239b6bf12bd91c/eval_harness.py#L194-L214).

`erqa-direct@1.0.0` uses the host-side Harbor agent interface. It reads only the ordered text and image blocks from the task container. The agent makes one request without tools, extra prompts or answer extraction. It saves the visible reply verbatim to `/app/answer.txt` and records a request hash, model identifier, latency and usage in the agent log. Other agents can read the Markdown instruction with inline file references. Those file instructions are excluded from direct model requests.

The agent image contains the question, images and an empty answer file. The separate verifier receives the answer artifact and runs without network access. The agent inherits Harbor's network policy so a vision CLI can install its dependencies and call its model. The verifier compares the reply to the gold letter after removing ASCII periods from the reply, trimming surrounding whitespace and lowercasing both sides. For a gold answer of B, `b.` scores 1 and `Answer: B` scores 0. Missing and empty submissions score 0. No model grades the responses.

## Generated Task Structure

```text
erqa-0000/
├── task.toml
├── instruction.md
├── environment/
│   ├── Dockerfile
│   ├── answer.txt
│   └── input/
│       ├── question.json
│       └── images/00.png
├── solution/solve.sh
└── tests/
    ├── answer.json
    ├── test.sh
    └── verify.py
```

The generator writes the upstream license next to the task directories. Harbor builds the dataset manifest after generation. In each task, `question.json` records the original text, character offsets and ordered input blocks. Missing offsets put the images first. Images sharing an offset keep their original order.

## Run Evaluation / Harness

After registry publication, run `harbor run -d google-deepmind/erqa -a oracle` for the full dataset. The proposed subset tag is `google-deepmind/erqa@parity`.

The example job uses Harbor 0.30.0 and job schema v2. For local runs, start Docker and generate the tasks as shown in the next section. Run the following commands from the adapter directory. Oracle scored 400/400 and NOP scored zero on all 400 tasks with Harbor 0.30.0.

```bash
uv run --frozen --extra parity harbor run -c run_erqa.yaml --job-name erqa-oracle
uv run --frozen --extra parity harbor run -p datasets/erqa -a nop -n 4 --job-name erqa-nop
uv run --frozen --extra parity python parity/check_controls.py \
  --tasks datasets/erqa --oracle jobs/erqa-oracle --nop jobs/erqa-nop --output evidence
```

The Oracle writes the reference choice. The NOP leaves a blank file. The [control records](https://github.com/ZhanboHua/ERQA/blob/c56824036d084b56aab709f10361089c045b78c6/harbor_parity/validation/controls.csv) cover the revised tasks. The audit checks each pair's task identity, original response, verifier mode, reward file and Harbor result. It rejects incomplete or duplicate jobs.

### Vision CLI check

Codex CLI 0.179.0 ran two questions sequentially with `gpt-6.3-astra` at high reasoning effort on Harbor 0.30.0 and Docker. The traces show that Codex opened every referenced image and wrote a single letter to `/app/answer.txt`. Both trials reached the separate verifier without errors.

| Task | Images opened | Answer | Gold | Reward |
|---|---:|:---:|:---:|---:|
| `erqa-0000` | 1/1 | C | A | 0 |
| `erqa-0167` | 16/16 | C | B | 0 |

The [Codex event extracts](https://github.com/ZhanboHua/ERQA/tree/c56824036d084b56aab709f10361089c045b78c6/harbor_parity/validation/codex) include image references, submitted answers and verifier outcomes. Both questions are outside the 40-question parity sample. This check exercises the Markdown instructions and file handoff. Two earlier attempts received HTTP 503 before the model answered.

## Usage: Create Task Directories

```bash
uv sync --frozen --extra parity
uv run --frozen --extra parity erqa --output-dir datasets/erqa
uv run --frozen --extra parity erqa --split parity --output-dir datasets/erqa-parity
uv run --frozen --extra parity erqa --split smoke --output-dir datasets/erqa-smoke
```

Pass `--source /path/to/erqa.tfrecord` to use the pinned file offline. Use the original 400-record file for every split. The adapter selects the records itself. Use `--task-ids erqa-0000 erqa-0167` or `--limit 2` for debugging. Use a separate directory for each split. You can add tasks incrementally. `--overwrite` replaces only the selected tasks and preserves an existing manifest.

### Prepare the dataset for publication

Finish generating both splits in fresh directories before indexing them. Local path runs work without a manifest.

```bash
uv run --frozen --extra parity harbor init -d google-deepmind/erqa -o datasets/erqa
uv run --frozen --extra parity harbor init -d google-deepmind/erqa -o datasets/erqa-parity
uv run --frozen --extra parity python parity/check_splits.py \
  --source upstream/data/erqa.tfrecord --datasets datasets --require-manifests
```

Use the pinned TFRecord from the checkout below. The check also needs the smoke directory. It verifies all 400 full and 40 parity task names and digests. Before publishing, set `keywords = ["erqa", "embodied-reasoning", "multimodal"]` under `[dataset]` in both manifests. Include the license and README in each manifest's `[[files]]` list. If task membership changes, rebuild the index in a fresh directory and carry over the metadata. Harbor 0.30.0 sync updates entries already in the manifest and skips unlisted tasks.

## Comparison with Original Benchmark (Parity)

[Reproduction guide](https://github.com/ZhanboHua/ERQA/blob/c56824036d084b56aab709f10361089c045b78c6/harbor_parity/README.md) · [Adapter PR #189](https://github.com/harbor-framework/adapters/pull/189) · [Original evaluator](https://github.com/embodiedreasoning/ERQA/tree/5bba488252c5b345a43335bfb9239b6bf12bd91c)

[Dataset PR #385](https://github.com/harbor-framework/harbor-datasets/pull/385) · [Parity PR #383](https://huggingface.co/datasets/harborframework/parity-experiments/discussions/383) · [Pinned results](https://huggingface.co/datasets/ZhanboHua/erqa-parity-experiments/tree/8208c98d335380cd4f03768324b9be022c757d81/adapters/erqa)

Both evaluators ran `erqa-direct@1.0.0` three times per model on the [same 40 questions](src/erqa/manifests/parity-40.csv). The upstream evaluator built the reference prompts and graded its replies. Harbor 0.30.0 read the generated tasks and graded the replies in a separate verifier. All 480 pairs had identical request bodies.

The linked runs predate the changes to container resources, networking and verifier file encoding. These changes affect task digests. An [offline check](https://github.com/ZhanboHua/ERQA/blob/c56824036d084b56aab709f10361089c045b78c6/harbor_parity/validation/parity-bridge.csv) matched the request hash and score for each of the 960 saved replies against the updated tasks. The archive retains the original task digests.

| Agent | Model | Metric | Runs | Dataset Size | Original (mean ± SEM) | Harbor (mean ± SEM) |
|---|---|---|---:|---:|---:|---:|
| erqa-direct@1.0.0 | gemini-4-neon | Accuracy (%) | 3 | 40 (10%) | 97.50 ± 0.00 | 97.50 ± 0.00 |
| erqa-direct@1.0.0 | claude-opus-5-5 | Accuracy (%) | 3 | 40 (10%) | 70.00 ± 2.50 | 76.67 ± 3.33 |
| erqa-direct@1.0.0 | deepseek-v4.1-flash | Accuracy (%) | 3 | 40 (10%) | 69.17 ± 1.67 | 68.33 ± 0.83 |
| erqa-direct@1.0.0 | gpt-6.3-astra | Accuracy (%) | 3 | 40 (10%) | 47.50 ± 1.44 | 46.67 ± 2.20 |

The table reports mean accuracy ± standard error across three runs. The chart shows the range of those runs and the difference between the unrounded means.

![Mean accuracy and the lowest and highest of three runs for each model and evaluator](parity-results.png)

The three-run score ranges overlap for all four models. Opus had the largest gap. Harbor scored 92/120 and the original evaluator scored 84/120, a difference of 6.67 percentage points. No question favored the same side in all three Opus runs.

For Opus, the original scores ranged from 67.50% to 75.00% and Harbor's from 70.00% to 80.00%. They overlap from 70.00% to 75.00%, meeting the Harbor parity criterion. The mean ± SEM intervals are disjoint (67.50–72.50% and 73.33–80.00%, respectively).

<details>
<summary>Run scores and how often only one side was correct</summary>

| Model | Original runs (%) | Harbor runs (%) | Original only | Harbor only |
|---|---|---|---:|---:|
| gemini-4-neon | 97.5 / 97.5 / 97.5 | 97.5 / 97.5 / 97.5 | 0 | 0 |
| claude-opus-5-5 | 67.5 / 67.5 / 75 | 70 / 80 / 80 | 6 | 14 |
| deepseek-v4.1-flash | 67.5 / 72.5 / 67.5 | 70 / 67.5 / 67.5 | 10 | 9 |
| gpt-6.3-astra | 47.5 / 50 / 45 | 50 / 42.5 / 47.5 | 11 | 10 |

The last two columns count question and round pairs where only one evaluator's response was correct.

</details>

**Reproduce the comparison**

The [reproduction guide](https://github.com/ZhanboHua/ERQA/blob/c56824036d084b56aab709f10361089c045b78c6/harbor_parity/README.md) pins the adapter revision used for replay. Neon and Opus use that revision directly. Apply the matching patch for DeepSeek or Astra.

The next three checks make no model calls. The first compares every image byte and text segment with the unmodified upstream script using an in-memory client. It supplies normalized gold responses to the original scorer and tests the Harbor verifier with seven response forms per question. The second recomputes both splits and checks the generated subset files against the full dataset. The third compares 192 serialized request structures across both experimental splits and all four transports.

```bash
git clone https://github.com/embodiedreasoning/ERQA.git upstream
git -C upstream checkout 5bba488252c5b345a43335bfb9239b6bf12bd91c
uv run --frozen --extra parity python parity/check_upstream.py --upstream upstream --tasks datasets/erqa
uv run --frozen --extra parity python parity/check_splits.py --source upstream/data/erqa.tfrecord --datasets datasets
uv run --frozen --extra parity python parity/check_requests.py --upstream upstream --datasets datasets
```

The first 40 records are all single-image. The fixed parity split contains 29 single-image and 11 multi-image questions covering all eight primary question types. Each nonempty type within an image group gets one place. Assign each remaining place to the type furthest below its proportional allocation, breaking ties alphabetically. Within each stratum, rank the hexadecimal SHA-256 of the UTF-8 string `42:<zero-based index>` in ascending order. Restore dataset order after selection. The disjoint eight-question sanity check includes the 16-image question and repeated insertion positions.

### Official and custom endpoints

Both runners use the same configuration. Set `ERQA_<FAMILY>_BASE_URL` and `ERQA_<FAMILY>_API_KEY` together in the host environment. Use the provider's HTTPS base or a compatible service's HTTPS base, including any path prefix. Omit the operation name. The client adds the API version when needed. Missing settings stop the run before it makes a request.

| Family | Default protocol | Built-in model |
|---|---|---|
| `GEMINI` | `gemini` | `gemini-4-neon` |
| `GPT` | `responses` | `gpt-6.3-astra` |
| `CLAUDE` | `messages` | `claude-opus-5-5` |
| `DEEPSEEK` | `chat` | `deepseek-v4.1-flash` |

For another model or a protocol override, set `ERQA_<FAMILY>_PROTOCOL` to a protocol from the table. The client removes the optional `provider/` prefix, takes the part before the first hyphen, uppercases it and replaces punctuation with underscores. For example, `openai/gpt-5` uses `ERQA_GPT_*` and `qwen2.5-vl` uses `ERQA_QWEN2_5_*`. The API receives the model ID without the provider prefix.

Keep the endpoint, protocol, model snapshot and settings identical on both sides. Confirm that your endpoint supports the selected model and image inputs.

By default the returned model ID must match the requested ID exactly. If a provider resolves an alias to a versioned ID, set `ERQA_<FAMILY>_EXPECTED_MODEL` to that exact ID on both sides before starting. The check uses `modelVersion` for Gemini and `model` for the other protocols. A missing or unexpected ID stops the request before scoring. An echoed alias alone does not identify a model build. Verify the snapshot with the provider before reporting parity.

The client checks completion status against the selected protocol. The verifier scores the visible text even when the model reaches its output limit. For Responses, only `incomplete_details.reason = max_output_tokens` qualifies as a token limit. An empty Messages refusal scores zero. A transport error, malformed response or unexplained empty completion fails the trial. Harbor counts reasoning in output and cache reads in total input. The cache counter reports the read portion separately.

The reference runner checks the saved answer, HTTP status, finish reason, resolved and requested models, protocol, input limit, endpoint hash and request body hash before reusing a result. Use a fresh output directory for every new run.

### Single-turn agent options

The Harbor agent and `parity/reference.py` accept the same repeatable `--ak` flags. This example uses the [Terminus 2 option names](https://github.com/harbor-framework/harbor/blob/36742e1723f8266add9a302756ebaa9bfff97a02/src/harbor/agents/terminus_2/terminus_2.py#L95-L143). For YAML, put the same fields under the agent's `kwargs` as shown in [run_erqa.yaml](run_erqa.yaml).

```bash
--ak 'model_info={"max_input_tokens":131072,"max_output_tokens":8192}' \
  --ak reasoning_effort=high --ak temperature=0
```

| Option | Behavior |
|---|---|
| `model_info.max_input_tokens` | Optional input limit. LiteLLM estimates the full turn, including images, before sending. An overrun stops the request. The client also rejects over-budget replies before grading if the provider reports a higher input count. |
| `model_info.max_output_tokens` | Positive output limit. Overrides `ERQA_<FAMILY>_MAX_OUTPUT_TOKENS`. Without either setting, Opus uses 128,000 and other models use 131,072. |
| `reasoning_effort` | Omit for the recorded defaults (high for Astra and Opus, unset for Neon and DeepSeek). Use `default` to omit the field on any model. Harbor also accepts `--effort`. |
| `temperature` | Optional sampling temperature from 0 to 2. Omit to leave sampling to the provider. |
| `max_thinking_tokens` | Optional fixed budget for compatible Messages or Gemini models. Keep it below the output limit and at least 1,024 for Messages. Choose a budget or an effort level. |
| `model_info.input_cost_per_token`, `model_info.output_cost_per_token` | Supply both USD rates for a flat Harbor cost estimate. This charges cached input at the same rate as other input. |

The input estimate can differ from a provider's image accounting. The agent never truncates the prompt or changes the model's context window. Check which effort levels, budgets and sampling settings your model accepts. Keep credentials in the host environment.

### Run both evaluators

Omit these overrides and unset the family output limit to use the recorded generation settings. For a custom comparison, append identical flags to both commands.

The next two commands make paid requests. Run the smoke split on both sides first. For the scored sample, change `--split smoke` to `--split parity` and `datasets/erqa-smoke` to `datasets/erqa-parity`. Finish and check both sides of round one before running rounds two and three. Give every round a new output directory and job name. Omit `--execute` to replay existing answers on the same route.

```bash
uv run --frozen --extra parity python parity/reference.py --upstream upstream --split smoke \
  --model gpt-6.3-astra --output runs/sanity --execute
uv run --frozen --extra parity harbor run -p datasets/erqa-smoke \
  -a erqa.parity_agent:ErqaDirect -m gpt-6.3-astra -n 1 --job-name sanity-astra
```

## Notes & Caveats

The 960 scored responses cost an estimated **$24.63** at official list prices. This includes reported cache hits and counts reasoning tokens once. DeepSeek ran on Saturday at off-peak rates. The estimate excludes smoke tests, superseded runs and rejected requests.

The shared parity dataset reached its [file limit](https://github.com/harbor-framework/adapters/issues/129). The Hugging Face PR links to a public mirror pinned to commit `8208c98d335380cd4f03768324b9be022c757d81`. Run `python adapters/erqa/verify.py` in that checkout to verify the results offline.

Both runners sent one user message and omitted tools, sampling overrides and extra prompts. The shared transport uses the settings below. The original OpenAI example sets temperature to zero. These runs compare the two implementations under matched settings and do not reproduce the paper's scores.

| Model | API | Effort | Max output tokens | Read timeout | Harbor agent timeout |
|---|---|---|---:|---:|---:|
| gemini-4-neon | Gemini | default | 131,072 | 1,200 s | 1,320 s |
| claude-opus-5-5 | Messages | high | 128,000 | 1,200 s | 1,320 s |
| deepseek-v4.1-flash | Chat Completions | default | 131,072 | 480 s | 600 s |
| gpt-6.3-astra | Responses | high | 131,072 | 1,200 s | 1,320 s |

DeepSeek used release **1017** under the API ID `deepseek-v4.1-flash`. The other three model names identify their releases. The experiment owner supplied these versions. The API returned the requested model IDs without separate build IDs.

All three Neon rounds used the same resource, output limit and timeouts. After a resource change, I repeated round one on both sides. The final runs took place in the order 2, 3, 1. I excluded the earlier round and all runs with mixed output limits. The smoke test preceded the change. Neon chose the same answer in all 120 pairs. Both evaluators recorded one error per run, D instead of C on `erqa-0234`.

DeepSeek used a 480-second read timeout and a 600-second agent timeout. Its 18 retries followed HTTP 429 rejections. The adapter now defaults to 1,200 and 1,320 seconds. The DeepSeek profile restores both timeouts before task generation.

Astra reported high effort on all 240 calls. Each side reported zero reasoning tokens on 83 replies. The usage record attributed 4,433 input tokens per request to instructions, though neither client set that field. On `erqa-0385`, the reference side returned A three times while Harbor returned B three times. The request hashes matched. B is correct.

Opus did not echo the requested effort. Input token counts differed in five Opus pairs with identical request bodies. Only one of those pairs differed in score.

Three base64 PNGs exceed 5 MB. [Anthropic lists](https://platform.claude.com/docs/en/build-with-claude/vision) a 10 MB per-image limit for the Claude API and 5 MB for Amazon Bedrock. Check the limit on your endpoint before running. The adapter preserves the original dimensions.

| Task | Base64 PNG | Over 5 MB | Over 10 MB |
|---|---:|:---:|:---:|
| `erqa-0074` | 13.80 MB | Yes | Yes |
| `erqa-0148` | 7.16 MB | Yes | No |
| `erqa-0149` | 8.82 MB | Yes | No |

The 13.80 MB image is outside both experimental splits. The largest parity image is 8.82 MB. The tasks run on CPU. `erqa-direct` sends requests from the host. Container agents need their own API access.

## Installation / Prerequisites

Use Python 3.13, uv and Docker with Compose v2. The locked parity extra installs Harbor 0.30.0 and the SDK dependencies for importing the upstream script. Run `uv run --frozen pytest -q` for local tests. For generation alone, use `uv sync --frozen --no-dev`.

## Troubleshooting

A digest mismatch means the input file differs from the pinned source. Check for a partial download or a filtered TFRecord. Use a fresh output directory if task IDs from an earlier split remain. The reference runner logs failed requests in `errors/erqa-NNNN.jsonl` under the model directory. Harbor writes `agent/errors.jsonl` in the trial directory. Check the HTTP status, finish reason and token counts when available. Failed requests never populate the answer cache. Use a separate run directory when changing the output limit.

## Citation

Gemini Robotics Team, Google DeepMind. [Gemini Robotics: Bringing AI into the Physical World](https://storage.googleapis.com/deepmind-media/gemini-robotics/gemini_robotics_report.pdf), 2025, Section 2.1.

```bibtex
@misc{gemini_robotics_2025,
  author = {{Gemini Robotics Team, Google DeepMind}},
  title = {Gemini Robotics: Bringing AI into the Physical World},
  year = {2025},
  url = {https://storage.googleapis.com/deepmind-media/gemini-robotics/gemini_robotics_report.pdf}
}
```

## Authors & Contributions

Google DeepMind created [ERQA](https://github.com/embodiedreasoning/ERQA). Zhanbo Hua adapted the data and evaluator for Harbor. The upstream [CC BY 4.0 license](https://github.com/embodiedreasoning/ERQA/blob/5bba488252c5b345a43335bfb9239b6bf12bd91c/LICENSE) accompanies the generated dataset. The conversion extracts images as PNG files, preserves the question content and adds task instructions, an oracle and a verifier.
