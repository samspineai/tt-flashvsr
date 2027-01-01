# tt-flashvsr

[![checks](https://github.com/samspineai/tt-flashvsr/actions/workflows/ci.yml/badge.svg)](https://github.com/samspineai/tt-flashvsr/actions/workflows/ci.yml)

[FlashVSR](https://github.com/OpenImagingLab/FlashVSR) v1.1, a one-step streaming video upscaler, on
**one Tenstorrent Blackhole chip** with TTNN. The layers of all three networks run on the chip: the input projector,
the 30-block streaming transformer and the small decoder. The choice of which windows may attend to which (a softmax
and top-k over window means) is host work in every block.

![Plain resize (left) against the chip's output (right), a crop of one frame](media/compare_crop.png)

Left: the 640x384 input resized to 1280x768. Right: FlashVSR's output from the chip. Clips:
[side by side](media/side_by_side_640x384_to_1280x768.mp4), [upscaled](media/upscaled_1280x768.mp4),
[plain resize](media/plain_resize_1280x768.mp4). The input clip was generated on the same box with
[tt-h3-quietbox](https://github.com/samspineai/tt-h3-quietbox).

## Numbers (one chip of a p300c in a QuietBox 2, 640x384 -> 1280x768)

| Part, per 8 frames after warm-up, wall time | Chip | Host CPU (official code, fp32) |
|---|---|---|
| Projector | 0.26 s | 3.2 s |
| Transformer | 2.25 s | not measured at this size |
| Decoder | 1.22 s | about 16 s |
| Total | 3.7 s (2.1 frames per second) | |

- Not real time: a 24 fps clip takes about 11 times its own length. The first two steps also build programs and take
  about 46.5 s together.
- The timings are wall time around each part, so they include the host work and the copies to and from the chip. The
  host CPU model and its thread count were not recorded.
- Precision on the chip: the projector and the transformer keep activations in float32 with bfloat16 weights, attention
  inputs are bfloat16, and the decoder is all bfloat16.
- Against the official code on the same inputs: projector PCC 1.0 and decoder 49 dB PSNR, at both sizes in results/.
- Transformer output PCC was measured at the smaller sizes only: 0.9999 at 320x192 -> 640x384, where the sparse mask
  keeps nearly every block (99%), and above 0.999 in the test, which runs at 640x384 output with a mask set to remove
  blocks (the test requires that it keeps under 90%; the exact share was not recorded). At 1280x768 the mask keeps
  about 50% of the blocks (66% in the first step), and transformer accuracy was not measured at that size.
- The transformer reference is the official code with its CUDA-only block-sparse attention replaced by a masked
  attention that computes the same thing (`models/experimental/flashvsr/reference/loader.py`).
- Raw numbers are in [results/](results/). The script that wrote those files is not in this repository; the demo
  prints per-step timings only.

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
