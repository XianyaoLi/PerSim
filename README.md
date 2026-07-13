# PerSim — When to Personalize Household Object Search

[![arXiv](https://img.shields.io/badge/arXiv-2607.00022-b31b1b.svg)](https://arxiv.org/abs/2607.00022)

Code and data for **"When to Personalize Household Object Search: A Rigidity-Gated Hybrid Policy"**
(Xianyao Li, Yuhai Wang, Hu Xiao, Kaleb Smith, Gilbert Yang Ye, Eric Jing Du), **accepted to IROS 2026**.

Household robots that search for everyday objects (phone, keys, mug, ...) usually rely on population-level spatial priors. But some objects are placed idiosyncratically: their locations depend on *who lives there*. PerSim asks not *whether* personalization helps, but **when**: each object gets a placement-rigidity score, and a rigidity-gated hybrid policy decides per object whether to trust the population prior or a personality-conditioned prior.

## Repository structure

| Module | Contents |
|---|---|
| [`data_generation/`](data_generation/) | LLM pipeline for generating personality-conditioned object-movement trajectories in simulated homes (works with any OpenAI-compatible endpoint) |
| [`simulator/`](simulator/) | OmniGibson scene export and in-scene object placement (as-is, pinned to OmniGibson 3.7.0-alpha / Isaac Sim 4.5.0) |
| [`evaluation/`](evaluation/) | Human-validation data + analysis, the rigidity-gated search evaluation, and the paper's trait-prior checkpoints — reproduces the paper's p<10⁻⁶, χ²=8.02, and ESC results cell-for-cell |

## Released assets

- **Paper**: [arXiv:2607.00022](https://arxiv.org/abs/2607.00022)
- **Synthetic dataset** (personas, layouts, trajectories): [xianyao/persim-synthetic-data](https://huggingface.co/datasets/xianyao/persim-synthetic-data) (16 personas × 5 scenes × 14 days, 27,976 movement actions)
- **SFT dataset** (near-raw human-calibrated anchors + conversion example): [xianyao/persim-sft](https://huggingface.co/datasets/xianyao/persim-sft)
- **Fine-tuned open generator**: [xianyao/persim-gemma-12b](https://huggingface.co/xianyao/persim-gemma-12b) (Gemma 4 12B IT fine-tuned on the SFT dataset, Apache 2.0)
- **Video**: [PerSim demo (YouTube)](https://youtu.be/-pKl6RIHL-8) — object-search demo in a simulated home digital twin
- **Survey instrument** (live): [persim-amt-survey](https://xianyaoli.github.io/persim-amt-survey/) — the exact two-round instrument used in the N=200 study (BFI-10 + placement anchors; dual-layer validation); submissions are disabled

## Citation

The paper is accepted to IROS 2026; until the proceedings version is published, please cite the arXiv preprint:

```bibtex
@article{li2026personalize,
  title   = {When to Personalize Household Object Search: A Rigidity-Gated Hybrid Policy},
  author  = {Li, Xianyao and Wang, Yuhai and Xiao, Hu and Smith, Kaleb and Ye, Gilbert Yang and Du, Eric Jing},
  journal = {arXiv preprint arXiv:2607.00022},
  year    = {2026}
}
```

## License

Released under the [MIT License](LICENSE).

## Contact

For questions, please contact Xianyao Li (xianyao.li@ufl.edu) or open an issue.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/logo_light.png">
    <img src="assets/logo_light.png" alt="PerSim logo" width="220">
  </picture>
</p>
