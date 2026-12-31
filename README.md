# tt-flashvsr

[![checks](https://github.com/samspineai/tt-flashvsr/actions/workflows/ci.yml/badge.svg)](https://github.com/samspineai/tt-flashvsr/actions/workflows/ci.yml)

[FlashVSR](https://github.com/OpenImagingLab/FlashVSR) v1.1, a one-step streaming video upscaler, running entirely on
**one Tenstorrent Blackhole chip** with TTNN. All three networks are on the chip: the input projector, the 30-block
streaming transformer and the small decoder.

![Plain resize (left) against the chip's output (right), a crop of one frame](media/compare_crop.png)

Left: the 640x384 input resized to 1280x768. Right: FlashVSR's output from the chip. Clips:
[side by side](media/side_by_side_640x384_to_1280x768.mp4), [upscaled](media/upscaled_1280x768.mp4),
[plain resize](media/plain_resize_1280x768.mp4). The input clip was generated on the same box with
[tt-h3-quietbox](https://github.com/samspineai/tt-h3-quietbox).

## Numbers (one chip of a p300c in a QuietBox 2, 640x384 -> 1280x768)

| Part, per 8 frames after warm-up | Chip | Host CPU (official code, fp32) |
|---|---|---|
| Projector | 0.26 s | 3.2 s |
| Transformer | 2.25 s | not measured at this size |
| Decoder | 1.22 s | about 16 s |
| Total | 3.7 s (2.1 frames per second) | |

- Not real time: a 24 fps clip takes about 11 times its own length. The first two steps also build programs (about 60 s).
- Against the official code on the same inputs: projector PCC 1.0, decoder 49 dB PSNR, transformer output PCC
  0.9999+ when the sparse mask keeps nearly every block (99%), and 0.9994 in the test, where it keeps only 25 to 33%.
- Raw timings are in [results/](results/).

## How it maps onto the chip

FlashVSR's attention is block sparse: tokens are grouped in windows of 2x8x8 = 128, and per head a window may only
attend to the windows a small score map selects. `ttnn.transformer.scaled_dot_product_attention` works in chunks and
takes an `attn_mask_block_map` that skips masked chunks. Keeping the tokens in window order makes one window exactly
one chunk, so the model's own mask goes straight into the op and the masked work is never done. More detail is in
[models/experimental/flashvsr/README.md](models/experimental/flashvsr/README.md).

## Run

The code is laid out as a tt-metal experimental model. Copy it into a built tt-metal tree (tested on commit
`88318876`, 2026-12-18):

```bash
cp -r models/experimental/flashvsr $TT_METAL_HOME/models/experimental/
git clone https://github.com/OpenImagingLab/FlashVSR && git -C FlashVSR checkout 0d403ee
export FLASHVSR_REF=$PWD/FlashVSR
export FLASHVSR_PROMPT=$FLASHVSR_REF/examples/WanVSR/prompt_tensor/posi_prompt.pth
cd $TT_METAL_HOME
python models/experimental/flashvsr/demo/demo.py --video in.mp4 --out out.mp4 --scale 2
pytest models/experimental/flashvsr/tests/test_flashvsr.py   # chip against the official code, part by part
```

Weights (about 6.4 GB) download from [JunhaoZhuang/FlashVSR-v1.1](https://huggingface.co/JunhaoZhuang/FlashVSR-v1.1).

## Limits

- One chip, batch 1, no tracing. Three of the box's four chips are idle.
- Tested at 640x384 and 1280x768 output with 2x scale only.
- The demo's color fix is the simple mean and spread match, not the official default.
- Improvements are welcome: more chips, shorter warm-up, 4x scale.

## Credits and license

FlashVSR is by Zhuang et al. ([paper](https://arxiv.org/abs/2510.12747), Apache-2.0); this repository holds no weights
and fetches the official code separately. This port is Apache-2.0. Not affiliated with Tenstorrent.

## Checks without hardware

```bash
pip install pytest && python -m pytest tests -q
```

Every test should pass in a few seconds. They cover file syntax, links and stray machine paths, not behavior on a
chip. [AGENTS.md](AGENTS.md) is a short guide for coding agents: what to run first and what needs hardware.
