"""Run a synthetic round trip and verify the reported scene aggregates."""
import csv
import json
import math
import tempfile
from pathlib import Path
from zipfile import ZipFile, ZIP_LZMA

import numpy as np
from codec import byte_value, pack, rank_scores, unpack


def demo(root):
    rng = np.random.default_rng(42)
    parent = root / "parent.zip"
    dest = root / "T55.zip"
    n = 200
    weights = {
        "fine_parent": rng.integers(0, 20, n, dtype="<u4"),
        "gauss_offset": rng.normal(size=(n, 10, 4)).astype("<f2"),
        "fine_offset": rng.normal(size=(n, 4)).astype("<f2"),
        "fine_spacing": rng.uniform(.1, 2, (n, 1)).astype("<f2"),
        "coarse_feat": rng.normal(size=(20, 16)).astype("<f2"),
        "bias": rng.normal(size=10).astype("<f2"),
    }
    rules = {}
    with ZipFile(parent, "x", ZIP_LZMA) as z:
        for name, a in weights.items():
            rules[name] = byte_value(z, "t/" + name, a)
            rules[name].update(grouped_by_fine_parent=False,
                               model_dtype="<i8" if name == "fine_parent" else "<f4")
        z.writestr("decoder.json", json.dumps(dict(mode="group-fp16", cfg={},
                                                   scale=1, tensors=rules)))
    upper = rng.random(n * 10) * .01
    score = rank_scores(upper, rng.random(upper.size), rng.random(upper.size))
    info = pack("demo", parent, upper, score, dest)
    meta, decoded, mask = unpack(dest)
    assert info["actual_bytes"] == dest.stat().st_size
    assert meta["mode"] == "T55"
    np.testing.assert_array_equal(mask.ravel(), upper >= .0037)
    for name in ("bias", "fine_parent"):
        np.testing.assert_array_equal(weights[name], decoded[name])
    offsets = decoded["gauss_offset"]
    assert not offsets[~mask].any()
    np.testing.assert_allclose(offsets[mask], weights["gauss_offset"][mask], atol=.03)
    for name in ("fine_offset", "coarse_feat", "fine_spacing"):
        np.testing.assert_allclose(weights[name], decoded[name], atol=.03)
    print("Round trip OK. Retained slots:", mask.sum(), "/", mask.size)


def read(name):
    with Path(__file__).with_name(name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def verify():
    rows = read("scenes.csv")
    summary = read("summary.csv")
    assert len(rows) == len({(r["dataset"], r["scene"], r["method"]) for r in rows}) == 48
    assert len(summary) == 12
    for s in summary:
        group = [r for r in rows if r["method"] == s["method"]
                 and s["dataset"] in ("All", r["dataset"])]
        assert len(group) == int(s["scenes"])
        for col in ("frames", "bytes"):
            assert sum(int(r[col]) for r in group) == int(s[col])
        for col in ("psnr", "ssim", "lpips_vgg"):
            mean = sum(float(r[col]) for r in group) / len(group)
            assert math.isclose(mean, float(s[col]), abs_tol=1e-9)
    print("Verified 48 scene records and 12 summaries.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        demo(Path(tmp))
    verify()
