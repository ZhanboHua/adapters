# ERQA

## Overview

This adapter converts all 400 questions in [ERQA](https://github.com/embodiedreasoning/ERQA) to independent Linux tasks for Harbor. It preserves all 630 image occurrences. The dataset ID proposed for publication is `google-deepmind/erqa`. Use local paths until publication.

## What is ERQA?

Google DeepMind's Embodied Reasoning QA benchmark tests visual understanding of physical scenes and actions. Each question has four options. The released data contains 287 single-image and 113 multi-image questions. A question can contain up to 16 images. See [Gemini Robotics, Section 2.1](https://storage.googleapis.com/deepmind-media/gemini-robotics/gemini_robotics_report.pdf#page=4).

## Adapter Features

The generator verifies the [source revision](https://github.com/embodiedreasoning/ERQA/tree/5bba488252c5b345a43335bfb9239b6bf12bd91c), TFRecord SHA-256 and record CRC32Cs. A task keeps its zero-based record number in every split. The adapter decodes the original images with TensorFlow and serializes them as PNG with Pillow, following the [reference OpenAI path](https://github.com/embodiedreasoning/ERQA/blob/5bba488252c5b345a43335bfb9239b6bf12bd91c/eval_harness.py#L194-L214).

`erqa-direct@1.0.0` uses the host-side Harbor agent interface. It reads only the ordered text and image blocks from the task container. The agent makes one request without tools, extra prompts or answer extraction. It saves the visible reply verbatim to `/app/answer.txt` and records a request hash, model identifier, latency and usage in the agent log. Other agents can read the Markdown instruction with inline file references. Those file instructions are excluded from direct model requests.

The agent image contains the question, images and an empty answer file. The separate verifier receives the answer artifact. It compares the reply to the gold letter after removing ASCII periods from the reply, trimming surrounding whitespace and lowercasing both sides. For a gold answer of B, `b.` scores 1 and `Answer: B` scores 0. Missing and empty submissions score 0. No model grades the responses.

## Generated Task Structure

```text
erqa-0000/
├── task.toml
├── instruction.md
├── environment/
│   ├── Dockerfile
│   ├── docker-compose.yaml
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

The root contains `dataset.toml` and the upstream license. In each task, `question.json` records the original text, character offsets and ordered input blocks. Missing offsets put the images first. Images sharing an offset keep their original order.

## Run Evaluation / Harness

Run all commands from the adapter package directory. Generate the tasks first. Docker must be running.

```bash
uv run --frozen --extra parity harbor run -c run_erqa.yaml --job-name erqa-oracle
uv run --frozen --extra parity harbor run -p datasets/erqa -a nop -n 4 --job-name erqa-nop
uv run --frozen --extra parity python parity/check_controls.py \
  --tasks datasets/erqa --oracle jobs/erqa-oracle --nop jobs/erqa-nop --output evidence
```

The Oracle writes the reference choice. The NOP leaves a blank file. The audit checks each pair's task identity, original response, verifier mode, reward file and Harbor result. It rejects incomplete or duplicate jobs.

## Usage: Create Task Directories

```bash
uv sync --frozen --extra parity
uv run --frozen --extra parity erqa --output-dir datasets/erqa
uv run --frozen --extra parity erqa --split parity --output-dir datasets/erqa-parity
uv run --frozen --extra parity erqa --split smoke --output-dir datasets/erqa-smoke
```

Pass `--source /path/to/erqa.tfrecord` to use the pinned file offline. Use the original 400-record file for every split. The adapter selects the records itself. Use `--task-ids erqa-0000 erqa-0167` or `--limit 2` for debugging. Use separate output directories for different splits. `--overwrite` replaces selected generated tasks.

## Comparison with Original Benchmark (Parity)

The following checks make no model calls. The first compares every image byte and text segment with the unmodified upstream script using an in-memory client. It supplies normalized gold responses to the original scorer and tests the Harbor verifier with seven response forms per question. The second recomputes both splits and checks the generated subset files against the full dataset. The third compares 192 serialized request structures across both experimental splits and all four transports.

```bash
git clone https://github.com/embodiedreasoning/ERQA.git upstream
git -C upstream checkout 5bba488252c5b345a43335bfb9239b6bf12bd91c
uv run --frozen --extra parity python parity/check_upstream.py --upstream upstream --tasks datasets/erqa
uv run --frozen --extra parity python parity/check_splits.py --source upstream/data/erqa.tfrecord --datasets datasets
uv run --frozen --extra parity python parity/check_requests.py --upstream upstream --datasets datasets
```

The first 40 records are all single-image. The fixed parity split contains 29 single-image and 11 multi-image questions covering all eight primary question types. Each nonempty type within an image group gets one place. Assign each remaining place to the type furthest below its proportional allocation, breaking ties alphabetically. Within each stratum, rank the hexadecimal SHA-256 of the UTF-8 string `42:<zero-based index>` in ascending order. Restore dataset order after selection. The disjoint eight-question sanity check includes the 16-image question and repeated insertion positions.

No live benchmark scores are available yet. The proposed protocol uses the same 40 records for three runs per side per model. Check both sides on the eight sanity tasks, then run each side once before scaling to three paired runs. Report accuracy as mean ± sample SEM and check overlap of the two ranges of raw run scores. Inspect one-sided disagreements by task. Keep provider errors and incomplete trials separate from scored failures.

| Agent | Model | Metric | Runs | Dataset Size | Original (mean ± SEM) | Harbor (mean ± SEM) |
|-------|-------|--------|------|--------------|-----------------------|---------------------|
| erqa-direct@1.0.0 | gemini-4-neon | Accuracy | 0 | 40 (10%) | Pending | Pending |
| erqa-direct@1.0.0 | gpt-6.3-astra | Accuracy | 0 | 40 (10%) | Pending | Pending |
| erqa-direct@1.0.0 | claude-fable-5-2 | Accuracy | 0 | 40 (10%) | Pending | Pending |
| erqa-direct@1.0.0 | deepseek-v4.1-flash | Accuracy | 0 | 40 (10%) | Pending | Pending |

For an approved live run, set `ERQA_<FAMILY>_BASE_URL` and `ERQA_<FAMILY>_API_KEY` in the host environment. Families are `GEMINI`, `GPT`, `CLAUDE` and `DEEPSEEK`. The respective default protocols are `gemini`, `responses`, `messages` and `chat`. A gateway can override the protocol via `ERQA_<FAMILY>_PROTOCOL`. Use the same endpoint, protocol, model snapshot and settings on both sides.

By default the returned model ID must match the requested ID exactly. If a provider resolves an alias to a versioned ID, set `ERQA_<FAMILY>_EXPECTED_MODEL` to that exact ID on both sides before starting. The check uses `modelVersion` for Gemini and `model` for the other protocols. A missing or unexpected ID stops the request before scoring. A gateway that echoes an alias cannot establish which snapshot served it. Verify the snapshot with the provider before reporting parity.

The reference runner checks the resolved model, requested model, protocol, endpoint hash and request body hash before reusing a saved answer. Use a fresh output directory if any setting changes or older records lack these fields.

The next two commands incur API charges. They show a single paired smoke run for one model. The upstream runner selects intact TFRecord frames, intercepts the official client's prepared messages and passes those through the same transport as the Harbor agent. The official script scores the responses. For scored trials, use `--split parity` and `datasets/erqa-parity`, with distinct output directories and job names per repeat. Reusing an upstream directory replays its existing responses. Run without `--execute` for offline replay with the same configured route.

```bash
uv run --frozen --extra parity python parity/reference.py --upstream upstream --split smoke \
  --model gpt-6.3-astra --output runs/sanity --execute
uv run --frozen --extra parity harbor run -p datasets/erqa-smoke \
  -a erqa.parity_agent:ErqaDirect -m gpt-6.3-astra -n 1 --job-name sanity-astra
```

## Notes & Caveats

The adapter uses one visible answer and no additional reasoning prompt. The shared transport supports four provider protocols and uses an 8,192-token output ceiling on both sides to accommodate reasoning models. It omits sampling overrides. This differs from the historical OpenAI example in the upstream script. Compare matched runs on the selected inputs, not the paper's historical scores.

Record 74 has a 13.80 MB base64 PNG, above the 10 MB Claude API per-image limit. It remains in the full dataset and is outside both experimental splits. The largest image in the parity subset is 8.82 MB. Check gateway-specific limits before a full model run. The tasks require no GPU or container network access. Model requests originate on the host.

## Installation / Prerequisites

Use Python 3.13, uv and Docker with Compose v2. The locked parity extra installs Harbor 0.30.0 and the SDK dependencies for importing the upstream script. Run `uv run --frozen --extra parity pytest -q` for local tests. The generator alone works with `uv sync --frozen`.

## Troubleshooting

A digest mismatch means the input file differs from the pinned source. Check for a partial download or a filtered TFRecord. Use a fresh output directory if task IDs from an earlier split remain. For API errors, inspect the resolved model ID, route permissions and request size before retrying missing records.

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
