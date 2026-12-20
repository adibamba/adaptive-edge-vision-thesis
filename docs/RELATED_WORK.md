# Related work and the novelty claim

Checked on 20 December 2026 (web search of arXiv, conference pages and publishers). The search found no published work that
**measures the energy of predictive-coding (PC) learning on an edge device** or **uses a model's free energy to choose between
local learning and cloud learning**. Each neighbouring line of work covers one part of the thesis, as the table shows. The
claim is therefore narrowed to the combination, and it remains a "to our knowledge" statement for the supervisor to confirm.

| Line of work | Representative papers | What they do | What they leave open for this thesis |
|---|---|---|---|
| PC as a learning rule | Whittington & Bogacz 2017; [Millidge et al. 2020/2022](https://arxiv.org/abs/2006.04182); [Pinchetti et al., ICLR 2025 (PCX)](https://arxiv.org/abs/2407.01163); [Goemaere et al. 2025 (ePC)](https://arxiv.org/abs/2505.20137) | PC approximates backprop gradients with local rules; PCX benchmarks accuracy and run time on GPUs; ePC speeds up PC on digital hardware | Accuracy and wall-clock time on GPUs; no joules per update on an edge CPU, no comparison with sending the update to a cloud |
| PC in hardware | [Oh 2025/2026 (RTL)](https://arxiv.org/abs/2603.18066); [Hagiwara et al. 2024](https://www.jstage.jst.go.jp/article/nolta/15/1/15_107/_article); analog PC (2026) | Map PC equations to digital or neuromorphic circuits | Circuits, not a measured comparison against BP on a deployed device |
| On-device training energy | [Cai et al. 2021](https://air.tsinghua.edu.cn/__local/8/E1/4B/B67CAA1E1AEB07DDADC3F3B7CFA_F9258FBA_94955.pdf); [POET (Patil et al. 2022)](https://arxiv.org/abs/2207.07697); [on-device training survey](https://arxiv.org/abs/2212.00824); [PowerTrain 2024](https://arxiv.org/abs/2407.13944); [Tu et al., SEC 2023](https://arxiv.org/abs/2310.18329) | Measure or model energy of BP training (and inference) on phones, Raspberry Pi, Jetson | Backpropagation only; no PC, no cloud alternative for the update |
| Cloud-assisted adaptation of edge video models | [AMS (Khani et al., ICCV 2021)](https://arxiv.org/abs/2006.06628); [Shoggoth 2023](https://arxiv.org/abs/2306.15333); [Ekya (NSDI 2022)](https://www.usenix.org/conference/nsdi22/presentation/bhardwaj); [RECL (NSDI 2023)](https://www.usenix.org/conference/nsdi23/presentation/khani) | A server retrains a small edge model under data drift and streams weights back, or an edge server schedules retraining | Optimise accuracy, bandwidth or GPU share; the edge device does not learn itself, and device energy of local vs remote learning is not measured |
| Offloading inference | [Hierarchical inference (2024)](https://arxiv.org/abs/2407.11061); [DeepBrain (2020)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7570899/); TinyML cloud offload (Modran) | Energy and latency of running inference locally vs remotely | Inference, not learning |
| Adapting without labels / detecting shift | [Tent (Wang et al., ICLR 2021)](https://arxiv.org/abs/2006.10726); [energy-based OOD detection (Liu et al., NeurIPS 2020)](https://arxiv.org/abs/2010.03759) | Adapt at test time by entropy minimisation; detect unusual inputs with an energy (free-energy) score of the logits | Decide *whether* the input is unusual, not *which learning rule* to use; no energy budget |

## What the thesis adds

1. **A measured joule comparison of PC, on-device BP and cloud BP updates** on one edge device (Raspberry Pi 5, USB power
   meter), with the same network and data: 3.6 mJ, 1.07 mJ and 129–136 mJ per 8-photo step.
2. **A break-even cost ratio ρ\*** (one transmitted byte vs one multiply-accumulate) that says when local PC is cheaper than
   cloud BP, and the measured position of the device on it (ρ ≈ 56–59 against ρ\* ≈ 16).
3. **An evaluation of a label-free switching controller** against blind switchers that use the cloud equally often
   (RQ3), and of which label-free signals can trigger it (RQ1).

## What the thesis must not claim

- That PC is cheaper than BP in general: on the Pi, on-device BP is 3.4× cheaper than PC for the same update.
- That PC energy has never been discussed: PC's efficiency is a common motivation, and hardware papers argue it. The gap is a
  *measured* comparison on an edge device, including the cloud alternative.
- Novelty of cloud-assisted edge adaptation itself: AMS, Shoggoth, Ekya and RECL already do it for accuracy and bandwidth.
