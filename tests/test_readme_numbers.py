"""The timings and accuracy figures in the README must equal the ones in results/."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
BIG = json.loads((ROOT / "results" / "one_chip_640x384_to_1280x768.json").read_text())
SMALL = json.loads((ROOT / "results" / "one_chip_320x192_to_640x384_vs_cpu.json").read_text())


def test_steady_step_timings():
    step = BIG["steps"][3]  # a step after warm-up
    for key in ("lq_chip_s", "dit_chip_s", "dec_chip_s"):
        assert f"{step[key]:.2f} s" in README, key
    assert f"{BIG['steady_chip_s_per_8_frames']:.1f} s" in README
    assert f"{int(BIG['steady_chip_fps'] * 10) / 10} frames per second" in README
    assert f"{step['lq_cpu_s'] + 1e-9:.1f} s" in README
    first_two = sum(s[k] for s in BIG["steps"][:2] for k in ("lq_chip_s", "dit_chip_s", "dec_chip_s"))
    assert f"about {first_two:.1f} s together" in README


def test_accuracy_figures():
    assert f"{round(BIG['dec_psnr_chip_vs_cpu_db'])} dB PSNR" in README
    assert all(s["lq_pcc"] >= 0.99999 for s in BIG["steps"])
    assert SMALL["latents_pcc_vs_ref"] >= 0.9999 and "0.9999 at 320x192" in README
    assert "latents_pcc_vs_ref" not in BIG and "not measured at that size" in README
    # the README says the small size keeps nearly every block and the large size far fewer
    assert min(s["mask_keep"] for s in SMALL["steps"]) > 0.98
    assert max(s["mask_keep"] for s in BIG["steps"][1:]) < 0.6
    assert f"about {round(BIG['steps'][3]['mask_keep'] * 100, -1):.0f}% of the blocks" in README
    assert f"{round(BIG['steps'][0]['mask_keep'] * 100)}% in" in README
