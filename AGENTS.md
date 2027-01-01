# Guide for coding agents (and people in a hurry)

## What this repository is

FlashVSR v1.1, a one-step streaming video upscaler, ported to TTNN for one Tenstorrent Blackhole chip. The code under
`models/experimental/flashvsr/` is laid out to be copied into a built tt-metal tree. `README.md` has the measured
speed and accuracy; `results/` has the raw numbers.

## First command

```bash
pip install pytest && python -m pytest tests -q
```

Expected: every test passes in a few seconds, on any machine, with no Tenstorrent hardware. These tests prove that
every file parses, every link in the docs resolves, the README timings equal `results/` and no machine-specific path slipped in. They do **not**
prove the code is right on a chip. Run `tests` exactly as written: a bare `pytest` also collects files that need a
chip.

## What needs what

| What | Needs | Notes |
|---|---|---|
| `tests/` | CPU only | Safe to run any time |
| `models/experimental/flashvsr/demo/demo.py` | One Blackhole chip, a built tt-metal tree, the official FlashVSR code and its weights (about 6.4 GB) | Upscales a video |
| `models/experimental/flashvsr/tests/test_flashvsr.py` | The same | Compares each part on the chip with the official code |

The weights and the official code are not in this repository. Downloading them is the user's call: ask first.

## Rules

- Copy the model folder into the tt-metal tree as the README shows; do not edit files inside tt-metal.
- Run one chip job at a time. A second process that opens the same chip fails or hangs.
- Do not reset or flash a card unasked. If a run hangs, stop the process and report it.
- Tested on tt-metal commit `88318876`. On another commit, run the chip test first.
- The transformer's accuracy depends on how many blocks its sparse mask keeps. The README states both cases and the
  size each was measured at; keep them when quoting. It was not measured at 1280x768.
- No script in this repository writes the files in `results/`. Do not describe them as reproducible from the demo.

## Changing things

- The chip code cannot be tested without a chip. If you change it, rerun `models/experimental/flashvsr/tests/test_flashvsr.py` on a chip before quoting any number.
- Numbers in the README are measurements. Do not edit one without a new measurement, and say what it was measured on.
- Keep machine-specific paths, host names and addresses out of every file; `tests/test_repo.py` checks for them.
- Never commit model weights or run outputs.
- Formatting: black, line length 120.
