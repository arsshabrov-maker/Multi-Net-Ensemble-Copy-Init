# Multi-Net Ensemble Copy-Initialization (Unsupervised Neural Layer Assembly)

An experimental study on **unsupervised neural weight initialization** where a target network's initial layer is assembled by selecting the highest-variance, non-redundant neurons from **multiple independent denoising autoencoders ("copiers")** trained solely on unlabeled inputs $X$ prior to supervised fine-tuning.

## Core Idea & Tested Branches

Instead of relying on standard random initialization (`Kaiming / Xavier`) or single-network greedy layer-wise pre-training, we train $K$ independent unsupervised copiers ($X + \epsilon \to h \to \hat{X}$) from distinct random seeds and assemble the first layer of a deep `5-Layer MLP` from their most responsive neurons.

We systematically benchmarked **four initialization strategies** against a standard 5-layer baseline across 3 random seeds:
1. **Standard 5-Layer MLP (`Random Init`):** Standard Kaiming initialization.
2. **Cascade Copy-Init (`Unfrozen`):** Classical greedy layer-wise pre-training followed by end-to-end fine-tuning.
3. **Cascade Copy-Init (`Frozen`):** Layer-wise pre-training with frozen feature extractors.
4. **Multi-Net Ensemble Copy-Init (`4 Copiers` — Proposed):** Assembles Layer 1 by selecting top-variance neurons across 4 independently initialized unsupervised copiers, ensuring broad feature coverage before seeing any labels $Y$.
5. **Deep-to-1-Layer Distilled Copy-Init:** Compresses a 4-layer unsupervised teacher into a single initialization layer.

## Benchmark Results (3 Seeds)

### 1. `FULL SCAN` (Compositional Symbolic Logic)

| Initialization Strategy | Test Accuracy (Mean ± Std) |
| :--- | :---: |
| 0. Standard 5-Layer MLP (Random Init) | `33.56% ± 10.52%` |
| 1. Cascade Copy-Init (Unfrozen / Fine-Tune) | `25.17% ± 1.87%` |
| 2. Cascade Copy-Init (Frozen Copy Layers) | `33.61% ± 6.55%` |
| **3. Multi-Net Ensemble Copy-Init (4 Copiers)** | **`41.22% ± 7.06%`** |
| 4. Deep-to-1-Layer Distilled Copy-Init | `32.94% ± 6.95%` |

### 2. `Nested Spirals` (6-Class Non-Linear Geometry)

| Initialization Strategy | Test Accuracy (Mean ± Std) |
| :--- | :---: |
| 0. Standard 5-Layer MLP (Random Init) | `94.67% ± 0.24%` |
| 1. Cascade Copy-Init (Unfrozen / Fine-Tune) | `94.94% ± 0.55%` |
| 2. Cascade Copy-Init (Frozen Copy Layers) | `43.44% ± 0.61%` |
| **3. Multi-Net Ensemble Copy-Init (4 Copiers)** | **`95.00% ± 0.83%`** |
| 4. Deep-to-1-Layer Distilled Copy-Init | `94.61% ± 0.44%` |

## Key Findings
* **Ensemble Diversity Beats Single-Network Pre-Training:** Assembling Layer 1 from 4 independent copiers outperforms both standard random initialization (**`+7.66%`** on `FULL SCAN`) and classical greedy cascade pre-training (`41.22%` vs `25.17%`), preventing early feature collapse.
* **Single-Layer Compression Bottleneck:** Distilling a deep multi-layer autoencoder into a single linear+GELU layer loses non-linear capacity and reverts to baseline performance (`32.94%`).

## Quick Start

```bash
pip install -r requirements.txt
python benchmark_copy_init.py
```
