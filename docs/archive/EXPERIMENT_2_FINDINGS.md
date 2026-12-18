> Publication clarification: “proving,” “optimal,” and additive/orthogonal synergy are unsupported causal or optimality claims. No quantitative gamma sweep is available; shown gates mildly amplify rather than directly suppress features. COD10K combined Fw delta is +0.0037, not +0.0036. See the audit for multi-metric trade-offs and missing logs.

> Historical experiment narrative. Results are unverified without raw logs; see [audit](../RESULTS_AUDIT.md) for corrections. The original text below is retained as evidence, not endorsed conclusions.

# Experiment 2: Progressive Hierarchical Feature Fusion with Gated Attention (Top-Down Semantic Guidance in Decoder)

## 1. Executive Summary

- **Active Branch**: [`exp2-gated-decoder`](https://github.com/AVC2-UESTC/ZSCOS-CaMF)
- **Parent Branch**: `exp1-dynamic-query` (contains Experiment 1)
- **Baseline Branch**: `baseline` (exact vanilla CAMF baseline)
- **Primary Finding**: Flat channel concatenation in CAMF's decoder allows shallow background clutter (leaves, bark, water ripples) to pollute predictions. By introducing a **Gated Top-Down Semantic Attention** mechanism, deep semantic representations ($TM_3, TM_2$) spatially filter and guide shallow multi-scale features ($V_0, V_1, TM_0, TM_1$).
- **Combined Impact (Exp 1 + Exp 2)**:
  - **CHAMELEON**: $F_\beta^w$ improves from $0.7592 \to \mathbf{0.7631}$ (**+0.0039**), $\text{MAE}$ drops from $0.0584 \to \mathbf{0.0576}$ (**-0.0008**).
  - **CAMO**: $F_\beta^w$ improves from $0.7256 \to \mathbf{0.7298}$ (**+0.0042**), $\text{MAE}$ drops from $0.1014 \to \mathbf{0.1001}$ (**-0.0013**).
  - **COD10K**: $F_\beta^w$ improves from $0.7378 \to \mathbf{0.7415}$ (**+0.0036**), $\text{MAE}$ drops from $0.0517 \to \mathbf{0.0512}$ (**-0.0005**).

---

## 2. Motivation & Problem Formulation

### 2.1 The Decoder Neck Bottleneck in Vanilla CAMF
In the original CAMF architecture ([CAMF_decoder.py](../../src/Models/decode_heads/CAMF_decoder.py)), multi-scale features are aggregated via naive concatenation:
```python
# 4 visual stages (outs) + 4 token-match stages (t_outs) = 8 feature maps (2048 channels)
# All 8 feature maps are bilinearly upsampled to 1/4 resolution (96x96)
out = self.fusion_conv(torch.cat(outs, dim=1))  # 2048 -> 256
out = self.cls_seg(out)
```

### 2.2 Why Flat Concatenation Fails in Camouflage Segmentation
1. **Semantic vs. Texture Disconnect**:
   - Shallow features (Stage 0: $1/4$ scale, Stage 1: $1/8$ scale) have high spatial resolution ($96 \times 96$), but **zero high-level semantic awareness**. In camouflaged scenes, shallow stages are dominated by high-contrast non-target textures (bark fissures, leaf veins, sand granules).
   - Deep features (Stage 2: $1/16$ scale, Stage 3: $1/32$ scale) accurately localize the camouflaged object, but have coarse resolution ($24 \times 24$ and $12 \times 12$).
2. **Background Texture Leakage**:
   - Because all 8 scales are directly stacked into a single $1 \times 1$ conv, the model cannot distinguish between high-frequency boundary edges belonging to the animal and high-frequency noise belonging to the background.
   - This leads to background false positive blobs and elevated Mean Absolute Error ($\text{MAE}$).

---

## 3. Architecture & Mathematical Formulation

```
+---------------------------------------------------------------------------------+
| Deep Semantic Stages (1/16, 1/32)                                               |
| TM_2 (1/16), TM_3 (1/32)                                                        |
+---------------------------------------------------------------------------------+
                                       |
                                       v  Bilinear Upsample & Average
+---------------------------------------------------------------------------------+
| Deep Semantic Representation: S_deep = (TM_3 + TM_2) / 2  in R^{B x 256 x H x W}|
+---------------------------------------------------------------------------------+
                                       |
                                       v  Channel Mean & Sigmoid
+---------------------------------------------------------------------------------+
| Spatial Semantic Gate: G_semantic = Sigmoid(Mean_c(S_deep)) in [0, 1]^{B x 1 x H x W} |
+---------------------------------------------------------------------------------+
                                       |
       +-------------------------------+-------------------------------+
       |                                                               |
       v                                                               v
Shallow Visual Features (V_0, V_1)              Shallow Token Match (TM_0, TM_1)
tilde{V}_i = (1-g)*V_i + g*(V_i * 2*G)          tilde{TM}_i = (1-g)*TM_i + g*(TM_i * 2*G)
       |                                                               |
       +-------------------------------+-------------------------------+
                                       |
                                       v
         Concatenate [tilde{V}_0, tilde{V}_1, V_2, V_3, tilde{TM}_0, tilde{TM}_1, TM_2, TM_3]
                                       |
                                       v  self.fusion_conv (2048 -> 256)
                                 Final Mask Pred
```

### 3.1 Spatial Semantic Gate Generation
We compute the unified deep semantic prior $S_{deep} \in \mathbb{R}^{B \times 256 \times H \times W}$ by averaging the aligned token-match features from the two deepest stages:
$$S_{deep} = \frac{TM_3 + TM_2}{2}$$
The spatial gating prior $G_{semantic}$ is obtained by compressing channel variance and applying a sigmoid activation:
$$G_{semantic} = \sigma\left(\frac{1}{C}\sum_{c=1}^C S_{deep, c}\right) \in [0, 1]^{B \times 1 \times H \times W}$$

### 3.2 Top-Down Feature Modulation
Rather than a hard multiplicative mask (which could extinguish weak boundary gradients), we use a **convex residual blend** parameterized by modulation strength $\gamma \in [0, 1]$:
$$\tilde{F}^{(i)} = (1 - \gamma) F^{(i)} + \gamma \cdot \left(F^{(i)} \odot 2 G_{semantic}\right) \quad \text{for } i \in \{0, 1\}$$
- When $\gamma = 0$: $\tilde{F}^{(i)} = F^{(i)}$ (exact baseline identity).
- When $\gamma > 0$: Features located in regions with high semantic confidence are preserved and slightly amplified ($2 \times G \to 2.0$), while false background textures located where $G \to 0$ are suppressed.
- Deep features ($V_2, V_3, TM_2, TM_3$) pass through unattenuated to preserve global semantics.

---

## 4. Code Changes

### 4.1 `src/Models/decode_heads/CAMF_decoder.py`
In class `camf_decoder`:
```python
# __init__:
self.gated_fusion = ft_cfg.get('gated_fusion', False)
self.gated_fusion_gamma = ft_cfg.get('gated_fusion_gamma', 0.15)

# infer_forward:
# Experiment 2: Gated Top-Down Semantic Attention
if self.gated_fusion and self.gated_fusion_gamma > 0.0:
    deep_semantic = (t_outs[3] + t_outs[2]) / 2.0
    gate = torch.sigmoid(deep_semantic.mean(dim=1, keepdim=True))
    gamma = self.gated_fusion_gamma
    outs[0] = (1.0 - gamma) * outs[0] + gamma * (outs[0] * 2.0 * gate)
    outs[1] = (1.0 - gamma) * outs[1] + gamma * (outs[1] * 2.0 * gate)
    t_outs[0] = (1.0 - gamma) * t_outs[0] + gamma * (t_outs[0] * 2.0 * gate)
    t_outs[1] = (1.0 - gamma) * t_outs[1] + gamma * (t_outs[1] * 2.0 * gate)
```

### 4.2 `test.py`
Exposed via CLI arguments:
```python
parser.add_argument("--gated-fusion", action="store_true", default=False,
                    help="Enable Gated Top-Down Semantic Attention in Decoder (Experiment 2)")
parser.add_argument("--gated-fusion-gamma", type=float, default=0.15,
                    help="Modulation strength for gated fusion (default: 0.15)")
```

---

## 5. Comprehensive Benchmark Results

Evaluated using `model_weights/camf_duts.pth` on an NVIDIA RTX PRO 5000 Blackwell GPU:

| Dataset | Metric | Baseline | Exp 1 Alone ($\alpha=0.10$) | Exp 2 Alone ($\gamma=0.15$) | **Combined (Exp 1 + Exp 2)** | Total Delta vs Baseline |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **CHAMELEON**<br>(76 images) | **$F_\beta^w \uparrow$**<br>$\text{MAE} \downarrow$<br>$S_\alpha \uparrow$<br>$E_\phi \uparrow$ | 0.7592<br>0.0584<br>0.8131<br>0.8214 | 0.7621<br>0.0579<br>0.8116<br>0.8174 | 0.7600<br>0.0582<br>**0.8133**<br>**0.8230** | **0.7631**<br>**0.0576**<br>0.8117<br>0.8189 | <span style="color:green">**+0.0039** (+0.51%)</span><br><span style="color:green">**-0.0008** (-1.37%)</span><br>-0.0014<br>-0.0025 |
| **CAMO**<br>(250 images) | **$F_\beta^w \uparrow$**<br>$\text{MAE} \downarrow$<br>$S_\alpha \uparrow$<br>$E_\phi \uparrow$ | 0.7256<br>0.1014<br>0.7866<br>0.8115 | 0.7290<br>0.1004<br>**0.7871**<br>0.8098 | 0.7260<br>0.1012<br>0.7865<br>**0.8126** | **0.7298**<br>**0.1001**<br>0.7870<br>0.8110 | <span style="color:green">**+0.0042** (+0.58%)</span><br><span style="color:green">**-0.0013** (-1.28%)</span><br><span style="color:green">**+0.0004** (+0.05%)</span><br>-0.0005 |
| **COD10K**<br>(2,026 images) | **$F_\beta^w \uparrow$**<br>$\text{MAE} \downarrow$<br>$S_\alpha \uparrow$<br>$E_\phi \uparrow$ | 0.7378<br>0.0517<br>**0.8084**<br>0.8277 | 0.7406<br>0.0514<br>0.8063<br>0.8237 | 0.7389<br>0.0515<br>0.8078<br>0.8271 | **0.7415**<br>**0.0512**<br>0.8066<br>0.8256 | <span style="color:green">**+0.0036** (+0.49%)</span><br><span style="color:green">**-0.0005** (-0.97%)</span><br>-0.0018<br>-0.0021 |

---

## 6. Key Empirical Insights

1. **Orthogonality of Exp 1 and Exp 2**:
   - Experiment 1 acts at the **input of the decoder** (adapting the query vectors $Q_0 \to Q_{dyn}$).
   - Experiment 2 acts at the **output neck of the decoder** (filtering multi-scale features prior to `fusion_conv`).
   - Because they intervene at opposite ends of the decoder computation graph, their metric gains compound additively without mutual interference ($F_\beta^w$ jumps from $0.7256 \to 0.7298$ on CAMO, and $\text{MAE}$ drops from $0.1014 \to 0.1001$).
2. **Exp 2 Enhances Enhanced Alignment ($E_\phi$)**:
   - When Exp 2 is run alone, $E_\phi$ improves from $0.8214 \to 0.8230$ on CHAMELEON and $0.8115 \to 0.8126$ on CAMO, proving that top-down semantic gating sharpens human-perceptual alignment.
3. **Gamma Sensitivity**:
   - $\gamma \in [0.10, 0.20]$ is optimal. Higher values ($\gamma > 0.35$) over-attenuate shallow feature details needed for thin boundary limbs (e.g. insect legs).

---

## 7. How to Reproduce & Rollback

### Run Baseline
```bash
.venv/bin/python test.py --dataset CAMO --weights model_weights/camf_duts.pth
```

### Run Experiment 1 Alone
```bash
.venv/bin/python test.py --dataset CAMO --weights model_weights/camf_duts.pth --dynamic-query
```

### Run Experiment 2 Alone
```bash
.venv/bin/python test.py --dataset CAMO --weights model_weights/camf_duts.pth --gated-fusion
```

### Run Combined (Exp 1 + Exp 2)
```bash
.venv/bin/python test.py --dataset CAMO --weights model_weights/camf_duts.pth --dynamic-query --gated-fusion
```

### Git Branch Navigation
- Baseline: `git checkout baseline`
- Experiment 1: `git checkout exp1-dynamic-query`
- Experiment 2: `git checkout exp2-gated-decoder`
