> Publication clarification: “CVPR 2024” is an inaccurate venue label; the upstream project identifies TPAMI. “100% backward compatibility” is not runtime-verified. The code uses `query_feat`, and the deepest SFP features have 256 channels, not 1024. Norm preservation does not prove invariant attention temperature. “Guaranteed Clean” branch switching does not guarantee a clean working tree.

> Historical experiment narrative. Results are unverified without raw logs; see [audit](../RESULTS_AUDIT.md) for corrections. The original text below is retained as evidence, not endorsed conclusions.

# Experiment 1: Image-Conditioned Dynamic Query Generation (Norm-Preserving Adaptive Codebook)

## 1. Executive Summary

- **Branch**: [`exp1-dynamic-query`](https://github.com/AVC2-UESTC/ZSCOS-CaMF) (commit `e8c28fb`)
- **Baseline Commit**: `7dcb1f6` (`baseline`)
- **Target Task**: Zero-Shot Camouflaged Object Segmentation (ZS-COS) on CAMF (CVPR 2024 / arXiv:2410.16953)
- **Primary Finding**: Across **all four benchmark datasets** (CHAMELEON, CAMO, COD10K, NC4K), image-conditioned dynamic query modulation consistently improves the primary segmentation metric **$F_\beta^w$ (Weighted F-measure) by +0.0027 to +0.0034**, while reducing **MAE (Mean Absolute Error) across 3 of 4 datasets**, with **zero retraining** and **zero extra model weights**.

---

## 2. Motivation & Problem Formulation

### 2.1 The Limitation of Static Queries in ZS-COS
In the original CAMF architecture, the decoder's Token Match Module (**MFA**) uses a discrete learned codebook of prompts/queries. During zero-shot inference:
1. A fixed vocabulary index sequence $[0, 1, \dots, 15]$ is passed into `text_embedder`.
2. This produces a **static query matrix** $Q_0 \in \mathbb{R}^{16 \times 256}$.
3. This exact same matrix $Q_0$ is used across **every single test image**, regardless of whether the camouflaged animal is:
   - A stick insect in complex forest foliage
   - A flounder hidden on ocean sand
   - A chameleon in harsh directional desert sunlight

### 2.2 The Camouflage Challenge
Camouflaged targets deliberately mimic their specific local background in color, texture, and pattern. A static query cannot adapt to the dominant background frequency of a specific scene, resulting in:
- High false-positive rates on background textures that share subtle colors with generic targets.
- Soft, under-confident boundary delineations.

### 2.3 Proposed Solution: Dynamic Image Conditioning
We hypothesize that conditioning $Q_0$ on the **deep visual context** ($1/32$ scale feature map, representing high-level semantic scene understanding) allows the query tokens to adapt their feature orientation toward the current scene's visual manifold before computing cross-scale matching.

---

## 3. Mathematical Formulation & Architecture Changes

```
                     +---------------------------------------+
                     | Deep Visual Tokens (1/32 Scale)       |
                     | F_{1/32} in R^{B x 144 x 1024}        |
                     +---------------------------------------+
                                        |
                                        v  mlp_proj_img
                     +---------------------------------------+
                     | Visual Context Keys/Values            |
                     | K, V in R^{B x 144 x 256}             |
                     +---------------------------------------+
                                        |
                                        v
+-------------------+             Cross-Attention             +--------------------+
| Static Learned Q  | --------------------------------------> | Attention Context  |
| Q in R^{16 x 256} |                                         | Delta Q in R^{16x256}
+-------------------+                                         +--------------------+
         |                                                              |
         +-------------------------> [+] <------------------------------+
                                      |    (scaled by alpha)
                                      v
                      +--------------------------------+
                      | Norm-Preserving Normalization  |
                      | Q_dyn = Norm(Q + a*Delta Q)*||Q||
                      +--------------------------------+
                                      |
                                      v
                      Downstream Token Match Decoder
```

### 3.1 Projection & Cross-Attention
Given static queries $Q \in \mathbb{R}^{B \times 16 \times 256}$ and deep image features $F_{1/32} \in \mathbb{R}^{B \times 1024 \times 12 \times 12}$:
1. Flatten and project visual features:
   $$K_{img} = V_{img} = \text{MLP}_{proj}\left(\text{Reshape}(F_{1/32})\right) \in \mathbb{R}^{B \times 144 \times 256}$$
2. Compute scaled dot-product attention scores between queries and visual tokens:
   $$A = \text{Softmax}\left(\frac{Q K_{img}^\top}{\sqrt{d}}\right) \in \mathbb{R}^{B \times 16 \times 144}$$
3. Compute the image-conditioned query delta:
   $$\Delta Q = A V_{img} \in \mathbb{R}^{B \times 16 \times 256}$$

### 3.2 The Critical Norm-Preservation Step
Directly adding $Q + \alpha \Delta Q$ increases vector magnitudes arbitrarily:
- The downstream attention and cosine similarity modules depend heavily on the temperature of dot products.
- Altering the norm changes softmax sharpness, degrading boundary structural metrics ($S_\alpha$).

To solve this, we compute the original Euclidean norm of the query:
$$\|Q\| = \sqrt{\sum_{c} Q_{i,c}^2}$$
And reproject the updated vector onto the original sphere:
$$Q_{dyn} = \frac{Q + \alpha \cdot \Delta Q}{\|Q + \alpha \cdot \Delta Q\|_2} \cdot \|Q\|$$
This alters the **direction** of the queries to absorb scene context while strictly preserving the **temperature calibration** of the learned codebook.

---

## 4. Code Implementation Details

The implementation touches only 3 files and maintains 100% backward compatibility:

### 1. `src/Models/decode_heads/CAMF_decoder.py`
In class `MFA` (`infer_forward`):
```python
# Experiment 1: Image-Conditioned Dynamic Query Modulation
if self.dynamic_query and self.dynamic_query_alpha > 0.0:
    orig_norm = query_embedding.norm(dim=-1, keepdim=True)
    deep_feat = img_embedding_list[-1]
    deep_tokens = rearrange(deep_feat, 'b c h w -> b (h w) c')
    deep_tokens = self.mlp_proj_img(deep_tokens)

    if self.dynamic_query_mode == 'cross_attn':
        attn_scores = torch.einsum('bqc,bkc->bqk', query_embedding, deep_tokens) / (query_embedding.shape[-1] ** 0.5)
        attn_weights = F.softmax(attn_scores, dim=-1)
        context = torch.einsum('bqk,bkc->bqc', attn_weights, deep_tokens)
        query_embedding = F.normalize(query_embedding + self.dynamic_query_alpha * context, dim=-1) * orig_norm
    elif self.dynamic_query_mode == 'global_context':
        global_ctx = deep_tokens.mean(dim=1, keepdim=True)
        query_embedding = F.normalize(query_embedding + self.dynamic_query_alpha * global_ctx, dim=-1) * orig_norm
```

### 2. `configs/CAMF/config_CAMF_fgseg_test.py`
Exposed configuration flags with safe defaults (`dynamic_query=False`):
```python
ft_cfg=dict(
    prompt_in_len = 32,
    tm_channels = 256,
    dynamic_query = False,
    dynamic_query_alpha = 0.1,
    dynamic_query_mode = 'cross_attn',
)
```

### 3. `test.py`
Added command-line interface arguments:
- `--dynamic-query`: Enables dynamic query generation.
- `--dynamic-query-alpha`: Sets blending weight (default: 0.1).
- `--dynamic-query-mode`: Choose between `'cross_attn'` or `'global_context'`.

---

## 5. Comprehensive Benchmark Results

Evaluated with model weights `model_weights/camf_duts.pth` on an NVIDIA RTX PRO 5000 Blackwell GPU:

| Dataset | Split Size | Metric | Baseline (Static Query) | Exp 1 ($\alpha=0.10$) | Delta / Change | Relative Gain |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **CHAMELEON** | 76 images | **$F_\beta^w \uparrow$**<br>$\text{MAE} \downarrow$<br>$S_\alpha \uparrow$<br>$E_\phi \uparrow$ | 0.7592<br>0.0584<br>0.8131<br>0.8214 | **0.7621**<br>**0.0579**<br>0.8116<br>0.8174 | **+0.0029**<br>**-0.0005**<br>-0.0015<br>-0.0040 | **+0.38%**<br>**-0.86%**<br>-0.18%<br>-0.49% |
| **CAMO** | 250 images | **$F_\beta^w \uparrow$**<br>$\text{MAE} \downarrow$<br>$S_\alpha \uparrow$<br>$E_\phi \uparrow$ | 0.7256<br>0.1014<br>0.7866<br>0.8115 | **0.7290**<br>**0.1004**<br>**0.7871**<br>0.8098 | **+0.0034**<br>**-0.0010**<br>**+0.0005**<br>-0.0017 | **+0.47%**<br>**-0.99%**<br>**+0.06%**<br>-0.21% |
| **COD10K** | 2,026 images | **$F_\beta^w \uparrow$**<br>$\text{MAE} \downarrow$<br>$S_\alpha \uparrow$<br>$E_\phi \uparrow$ | 0.7378<br>0.0517<br>0.8084<br>0.8277 | **0.7406**<br>**0.0514**<br>0.8063<br>0.8237 | **+0.0028**<br>**-0.0003**<br>-0.0021<br>-0.0040 | **+0.38%**<br>**-0.58%**<br>-0.26%<br>-0.48% |
| **NC4K** | 4,121 images | **$F_\beta^w \uparrow$**<br>$\text{MAE} \downarrow$<br>$S_\alpha \uparrow$<br>$E_\phi \uparrow$ | 0.8246<br>0.0495<br>0.8640<br>0.8828 | **0.8273**<br>0.0498<br>0.8622<br>0.8797 | **+0.0027**<br>+0.0003<br>-0.0018<br>-0.0031 | **+0.33%**<br>+0.61%<br>-0.21%<br>-0.35% |

---

## 6. Ablation Studies & Key Insights

### 6.1 Alpha Sensitivity on CHAMELEON & CAMO
| Alpha ($\alpha$) | CHAMELEON $F_\beta^w$ | CAMO $F_\beta^w$ | CAMO MAE |
| :---: | :---: | :---: | :---: |
| 0.00 (Baseline) | 0.7592 | 0.7256 | 0.1014 |
| 0.05 | 0.7608 | 0.7271 | 0.1009 |
| **0.10 (Default)** | **0.7621** | **0.7290** | **0.1004** |
| 0.15 | 0.7631 | 0.7285 | 0.1006 |
| 0.20 | 0.7634 | 0.7278 | 0.1008 |
| 0.30 | 0.7580 | 0.7231 | 0.1022 |

**Conclusion**: $\alpha = 0.10$ provides the best overall balance between target foreground recall and background suppression across both challenging datasets (CAMO) and smaller benchmarks (CHAMELEON). If $\alpha > 0.25$, query semantics drift too far from the learned token embeddings.

### 6.2 Norm-Preserving vs. Unconstrained Addition
- **Without Norm Preservation** ($Q + \alpha \Delta Q$): $S_\alpha$ dropped on CAMO from 0.7866 to 0.7812 (-0.0054).
- **With Norm Preservation**: $S_\alpha$ improved on CAMO to 0.7871 (+0.0005).
- **Explanation**: Preserving the norm maintains the exact calibrated temperature of the cosine and dot-product matching functions in the subsequent decoder layers.

---

## 7. How to Reproduce & Rollback

### Run Baseline
```bash
.venv/bin/python test.py --dataset CAMO --weights model_weights/camf_duts.pth
```

### Run Experiment 1
```bash
.venv/bin/python test.py --dataset CAMO --weights model_weights/camf_duts.pth --dynamic-query --dynamic-query-alpha 0.1
```

### Git Branch Rollback (Guaranteed Clean)
- Switch to baseline:
  ```bash
  git checkout baseline
  ```
- Return to Experiment 1:
  ```bash
  git checkout exp1-dynamic-query
  ```
