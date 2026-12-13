# HSA-4DGR | T55

A CPU reference codec for compressing anchor-based dynamic Gaussian scenes, developed on top of [SAGA](https://github.com/ge1gao/SAGA-NeurIPS26).

**Initial release** | [Codec](codec.py) | [Scene results](scenes.csv) | [Ablations](Controls_summary.csv) | [Temporal evaluation](Temporal_summary.csv)

T55 reduces the grouped FP16 archive by **50.26%** at a mean PSNR cost of **0.0142 dB** across 16 scenes. Against SAGA-L, T55 gains **0.597 dB** but uses **2.66&times;** the bytes. These are measured operating points, not a matched-rate comparison.

## Quick start

Use Python 3.10+ with LZMA support. The demo runs on CPU without checkpoints or downloads beyond NumPy.

```bash
python -m pip install -r requirements.txt
python demo.py
python rebuild.py
```

The demo encodes synthetic tensors, checks the restored Gaussian mask and offsets, and verifies all 12 summaries from 48 scene records. The table builder writes seven LaTeX tables and a self-contained document. Optionally run `pdflatex standalone.tex` with booktabs, graphicx and xcolor installed.

## Method

1. **Temporal opacity pruning (TOSP).** Discard slots whose supplied opacity upper bound is below 0.0037. A two-bit map distinguishes discarded slots from three precision tiers. Apply the decoded mask during rendering.
2. **Occlusion-aware hierarchical offset quantization (OAHO).** Blend the rank of observed post-occlusion alpha mass (85%) with a proxy rank (15%). Split retained slots at the 36th and 66th percentiles. Allocate 8/9/10 spatial bits and 9/10/11 temporal bits respectively. Group fine anchors by parent, quantize in blocks, store offset exceptions and compress bit planes with LZMA.

## Packet interface

```bash
python codec.py encode example parent.zip profile.npz T55.zip
python codec.py decode T55.zip decoded.npz
```

Use new output paths. Inputs must be trusted. See [demo.py](demo.py) for the parent archive schema. The parent is a grouped FP16 packet with decoder.json and byte planes under t/. A raw upstream checkpoint requires conversion. The profile NPZ contains one finite **upper** and **score** per Gaussian slot in original anchor-major order, plus **parent_sha256** as a scalar hex string. Use `rank_scores(upper, proxy, value)` for precomputed proxy and observed alpha mass arrays. Decoding restores native order and returns named arrays, a Boolean **retained** mask and JSON **metadata**.

This release covers packet coding and analysis. It excludes the training pipeline, checkpoint conversion, renderer-side profile capture, datasets and pretrained weights. The CSV files allow numerical verification of the tables. Reproducing scene renders from scratch requires additional integration with the [upstream training and rendering code](https://github.com/ge1gao/SAGA-NeurIPS26).

## Results

| Method | PSNR &uarr; | SSIM &uarr; | LPIPS-VGG &darr; | Total MB &darr; |
|:--|--:|--:|--:|--:|
| SAGA-L | 29.5077 | 0.90831 | 0.25895 | 52.924 |
| Grouped FP16 | 30.1187 | 0.91943 | 0.22564 | 282.627 |
| T55 | 30.1045 | 0.91910 | 0.22600 | 140.589 |

| T55 dataset | Scenes | Frames | PSNR &uarr; | SSIM &uarr; | LPIPS-VGG &darr; | MB &darr; |
|:--|--:|--:|--:|--:|--:|--:|
| DyNeRF | 6 | 1800 | 32.6522 | 0.94642 | 0.19775 | 54.573 |
| GI | 5 | 1350 | 26.0633 | 0.87452 | 0.34512 | 40.629 |
| Technicolor | 5 | 1291 | 31.0884 | 0.93088 | 0.14077 | 45.386 |

Each scene has equal weight. Packet sizes sum actual file bytes (1 MB = 1,000,000 bytes). Each method covers 4,441 frames. The GI SAGA-L Horse result includes the completed 300-frame recovery run. See [summary.csv](summary.csv) and [bitstream.csv](bitstream.csv) for full precision and component accounting.

## Acknowledgements

Please credit the [SAGA authors](https://github.com/ge1gao/SAGA-NeurIPS26) when using their representation. This independent release contains no upstream training code or dataset assets. See [LICENSE](LICENSE) for the code in this repository.
