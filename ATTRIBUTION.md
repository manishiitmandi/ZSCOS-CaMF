# Attribution and license status

This repository is Manish Kumar's research reproduction and inference experimentation portfolio, forked from [AVC2-UESTC/ZSCOS-CaMF](https://github.com/AVC2-UESTC/ZSCOS-CaMF).

**Original CAMF paper and architecture:** Cheng Lei, Jie Fan, Xinran Li, Tianzhu Xiang, Ao Li, Ce Zhu, and Le Zhang, *Towards Real Zero-Shot Camouflaged Object Segmentation without Camouflaged Annotations*, arXiv:2410.16953. The MIM/EVA02 encoder, parallel FFN adapters, multi-scale alignment, semantic distillation, learned codebook, original decoder and released checkpoints belong to the original work, not to this portfolio author.

**Independent work described in the MTP report:** Manish Kumar, IIT Mandi, supervised by Dr. Indu Joshi: baseline reproduction, image-conditioned dynamic queries with L2 norm preservation, top-down gated decoder fusion, and structured benchmark/ablation analysis. Historical results are subject to the evidence audit.

Original acknowledgements: MMCV, timm, EVA02, MAM (unify-parameter-efficient-tuning), and EVP (Explicit Visual Prompt). Existing source notices are retained. See the preserved [original README](docs/archive/UPSTREAM_README.md) for links and original citation. Only its two repository-relative links were updated for its archive location; the original text is retained in Git history.

No repository-level LICENSE or COPYING file was found in any available branch or reachable file history. This preparation does not invent a license or relicense upstream code, checkpoints, datasets, report figures, or dependencies. Their respective terms and notices continue to apply; repository-wide redistribution permission is not established by this portfolio. Obtain authoritative upstream license information before assigning any new repository-wide license.

```bibtex
@article{lei2024towards,
  title={Towards Real Zero-Shot Camouflaged Object Segmentation without Camouflaged Annotations},
  author={Lei, Cheng and Fan, Jie and Li, Xinran and Xiang, Tianzhu and Li, Ao and Zhu, Ce and Zhang, Le},
  journal={arXiv preprint arXiv:2410.16953},
  year={2024}
}
```

Upstream check (2026-12-18): the [current upstream master page](https://github.com/AVC2-UESTC/ZSCOS-CaMF) lists no LICENSE/COPYING file or license notice. Direct license API/file requests were inaccessible through the browsing tool, so they do not establish a definitive absence of licensing elsewhere. Together with the local-history inspection, this leaves repository-wide licensing unresolved. No new license is assigned. Upstream's speed and state-of-the-art statements in the archived README describe the original authors' work, not measurements of this fork.
