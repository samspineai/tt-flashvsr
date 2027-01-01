# FlashVSR v1.1 video upscaler on Tenstorrent

A TTNN port of [FlashVSR](https://github.com/OpenImagingLab/FlashVSR) v1.1 (tiny pipeline), a one-step streaming
video super-resolution model built on the Wan 2.1 1.3B transformer layout. The layers of all three networks run on one
Blackhole chip; the host work is listed below.

## What is on the chip

| Part | How |
|---|---|
| Low-quality projector (two causal 3D convolutions, 768 -> 2048 -> 3072 channels) | each convolution as nine linears, one per spatial tap, over four frames joined on the channel axis |
| Streaming transformer (30 blocks, 1536 wide) | tokens are kept in window order, so the model's 128-token windows are exactly one attention chunk; its block-sparse mask goes in as `attn_mask_block_map` of `ttnn.transformer.scaled_dot_product_attention` and masked chunks are skipped; keys and values of past windows stay on the chip between steps |
| Tiny conditional decoder (2D convolutions with per-frame memory) | `ttnn.conv2d`, bfloat16, frame by frame |

Precision: the projector and the transformer keep activations in float32 with bfloat16 weights, attention inputs are
bfloat16, and the decoder is all bfloat16.

Host work: reordering tokens into window order, the per-head top-k choice of which windows may attend to which
(a softmax and top-k in every block, from window means read back from the chip), pixel unshuffle of the input frames, and the final color match.
The model always runs at one time step, so all time modulation is folded into constants at load.

## Measured on one Blackhole chip (p300c, QuietBox 2), 640x384 -> 1280x768

| Part, per 8 frames after warm-up, wall time | Chip | Host CPU (official code, fp32) |
|---|---|---|
| Projector | 0.26 s | 3.2 s |
| Transformer (7,680 new tokens) | 2.25 s | not measured at this size |
| Decoder | 1.22 s | about 16 s |
| Total | 3.7 s (2.1 frames per second) | |

The first two steps build programs and take about 46.5 s together. The timings are wall time around each part, so
they include the host work above. The host CPU model and its thread count were not recorded, and the script that
wrote the files in `results/` is not in this repository.

Against the official code on the same inputs: projector PCC 1.0 and decoder 49 dB PSNR at both sizes in `results/`.
Transformer output PCC was measured at the smaller sizes only: 0.9999 at 320x192 -> 640x384, where the sparse mask
keeps nearly every block (99%), and above 0.999 in the test, which runs at 640x384 output with a mask set to remove
blocks (the test requires that it keeps under 90%; the exact share was not recorded). At 1280x768 the mask keeps
about 50% of the blocks (66% in the first step), and transformer accuracy was not measured at that size. At 320x192 -> 640x384 the finished frames
of the whole pipeline are about 50 dB PSNR from the official pipeline's.

## Run

```bash
git clone https://github.com/OpenImagingLab/FlashVSR && git -C FlashVSR checkout 0d403ee
export FLASHVSR_REF=$PWD/FlashVSR
export FLASHVSR_PROMPT=$FLASHVSR_REF/examples/WanVSR/prompt_tensor/posi_prompt.pth
pytest models/experimental/flashvsr/tests/test_flashvsr.py
python models/experimental/flashvsr/demo/demo.py --video in.mp4 --out out.mp4 --scale 2
```

Weights download from Hugging Face (`JunhaoZhuang/FlashVSR-v1.1`, about 6.4 GB used); set `FLASHVSR_CKPT` for a
local copy. The demo only needs the prompt tensor from the official repository; the test also runs the official
code on the host CPU as the reference (`reference/loader.py` swaps its CUDA-only sparse attention for an
equivalent masked attention). Open the device with `l1_small_size=32768` (the decoder's convolutions need it).

## Not done yet

- The demo's color fix is the simple mean and spread match; the official default is the wavelet one
- 4x scale and sizes above 1280x768 are untested; the first step holds a full attention mask on the chip
- Tracing, more than one chip, shorter warm-up
- The full pipeline with the Wan VAE decoder
