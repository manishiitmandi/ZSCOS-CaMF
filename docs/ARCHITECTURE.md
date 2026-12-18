# Architecture and implementation

The original CAMF uses an EVA02-L backbone, parallel FFN adapters, a Simple Feature Pyramid (SFP), MFA and learned query embeddings distilled with offline language guidance. The fork's contributions below reuse its learned weights.

```mermaid
flowchart LR
    I[Image] --> E[Original EVA02 + adapters]
    E --> P[Original SFP: four 256-channel scales]
    Q[Original query_feat: 32 x 256] --> M[Original token mixer: 16 x 256]
    P --> D[Optional dynamic query conditioning]
    M --> D
    D --> A[Original multi-scale token matching]
    P --> A
    A --> G[Optional top-down shallow-feature gating]
    P --> G
    G --> F[Original concatenation + fusion + mask head]
```

## Dynamic query generation

![Report Figure 3](figures/dynamic-query.png)

Report Figure 3, PDF page 9. In `MFA.infer_forward`, queries come from `query_feat.weight` and the shared mixer, not a fixed vocabulary-index sequence through `text_embedder` as the early experiment note claimed. At 384-pixel input, the deepest SFP feature is B x 256 x 12 x 12; 1024 is the backbone width before SFP.

For projected deep tokens K = V, context = softmax(Q K^T / sqrt(d)) V. The update is `normalize(Q + alpha * context) * norm(Q)`, with alpha=0.1. Existing `mlp_proj_img` weights are reused. `global_context` replaces attention with mean-pooled tokens. No benchmark for that mode is available.

Per-token L2 norm is preserved up to floating-point precision and the epsilon/zero-vector behavior of `F.normalize`. This does not guarantee unchanged downstream temperature: `_cal_fg_align` performs row-wise min-max normalization, thresholding and softmax, and directional changes alter similarities. The report's exact-temperature explanation is a hypothesis, not a proven invariant.

## Top-down gated fusion

![Report Figure 5](figures/gated-fusion.png)

Report Figure 5, PDF page 12. In `camf_decoder.infer_forward`, projected visual and token-matched features are first aligned to 96 x 96. The spatial gate is `sigmoid(mean_channels((TM2 + TM3) / 2))`. Shallow V0, V1, TM0 and TM1 become `F * (1 - gamma + 2 * gamma * gate)`, with gamma=0.15. Deep stages and the existing fusion head remain intact. No new parameters or checkpoint keys are introduced.

![Report Figure 6](figures/semantic-gate.png)

[Open full-resolution gate visualization](figures/semantic-gate.png).

Report Figure 6, PDF page 13. Displayed gates are min-max contrast-stretched, not raw probabilities. The reported raw range near 0.773-0.776 implies a final multiplier near 1.082-1.083 at gamma=0.15: these shown features are amplified throughout, with weak spatial differences. Absolute suppression occurs only where gate < 0.5. Improved masks alone do not prove the proposed background-suppression mechanism or causal independence of the two modules.

The two insertion points are distinct, but their effects interact through token matching. “Orthogonal” and “additive” in archived prose should not be read as established statistical properties. The baseline alignment function also has no denominator epsilon for constant similarity rows; this inherited numerical edge case is unchanged.
