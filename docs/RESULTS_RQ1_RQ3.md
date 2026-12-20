# RQ1 (trigger), RQ3 (controller vs blind switcher) and the multi-seed check

Run on 20 December 2026. The damaged person-task features were rebuilt from COCO val2017 with YOLOv8n
(`scripts/extract_val2017_damaged.py`); the clean features match the committed ones to 2.4×10⁻⁶. Energy uses the Raspberry
Pi 5 measurements (section 8 of [ENERGY_MODEL.md](ENERGY_MODEL.md)): 20.86 nJ per multiply-accumulate (MAC), and a cloud byte
costs the camera 59 MACs (Wi-Fi).

## RQ1: a label-free signal that detects scene damage

**Answer: yes, but not the free energy of a per-photo model.** A window test on the *mean* YOLOv8n feature of the last five
steps (40 photos) separates damaged from clean scenes with AUROC 0.999 (severity 3) and 1.000 (severity 5), and 0.953 over
all severities including the mild level 1. That meets the 0.90 target. It costs 256 additions per photo and one 256×256
quadratic form per step. Inside the closed loop it flags damaged steps with AUROC 0.9998 and sends 98 of the 100 damaged
steps to the cloud.

| Signal (label-free) | Extra MACs per photo | AUROC, 1 photo, sev. 5 | AUROC, 8 photos, sev. 5 | AUROC, 40 photos, sev. 3 / 5 |
|---|---|---|---|---|
| PC free energy (generative layer, used so far) | 163,840 | 0.62 | 0.62 | 0.40 / 0.60 |
| Mahalanobis distance per photo | 65,792 | 0.62 | 0.62 | 0.42 / 0.61 |
| Energy score of the head (Liu et al. 2020) | 0 | 0.57 | 0.65 | 0.56 / 0.61 |
| **Mean-shift test of the window (Gaussian free energy of the mean feature)** | **256** | 0.62 | **0.95** | **0.999 / 1.000** |

Why the per-photo signals fail: darkness and fog make photos *more* typical for YOLO (their features move toward the average),
so "how unusual is this photo" scores fall below the clean ones (AUROC under 0.5, figure). The mean-shift test measures *where*
the features moved, in any direction. It is the free energy (negative log-likelihood) of the window's mean under a Gaussian
model of clean features, so the thesis can keep a free-energy formulation, but at the level of the window, not the photo.

Code: [`scripts/trigger_signals_person.py`](../scripts/trigger_signals_person.py) · results: `logs/trigger_signals/`

![AUROC per damage and signal](figures/rq1_trigger_signals.png)

## RQ3: does the controller beat a blind switcher that uses the cloud equally often?

**Answer: yes when PC is clearly less accurate than BP (MNIST, short relaxation); no measurable difference when PC is as
accurate as BP (person task).** The blind baseline is a periodic switcher (cloud BP for the first d·20 of every 20 steps) swept
over duty cycles d = 0.1 … 0.8, plus always-PC (d = 0) and always-BP (d = 1).

### MNIST (PC 4–6 points behind BP; 3 seeds; trigger uses revealed labels)

| Relaxation steps | Controller: cloud share, acc. during drift, energy | Periodic switcher at the same cloud share | Periodic switcher at the same energy | Always-BP |
|---|---|---|---|---|
| T = 2 | 46 %, **0.642**, 91.0 J | 0.615 (**+2.7 points** for the controller, all 3 seeds) | 0.596 (+4.6 points) | 0.645, 97.9 J |
| T = 5 | 45 %, **0.643**, 92.4 J | 0.626 (+1.7 points, all 3 seeds) | 0.612 (+3.1 points) | 0.645, 97.9 J |

The controller lies above the switcher's whole energy-accuracy curve. It reaches always-BP accuracy within 0.2–0.3 points for 6–7 %
less energy, and a periodic switcher needs 80 % cloud steps, and more energy than always-BP, to come close (0.636–0.639). The
switcher pays for every switch with a weight upload and download, which is why its energy is not monotone in the duty cycle.

![MNIST: controller vs periodic switcher](figures/rq3_mnist.png)

### Person task (PC within 0.6 points of BP; 5 seeds × 8 damage scenarios = 40 runs)

| Setting | Strategy | Cloud share | Acc. during damage | Edge energy | Minus periodic at same share (± s.e.) |
|---|---|---|---|---|---|
| T = 5 | always-PC | 0 % | 0.804 | 1.43 J | |
| | always-BP | 100 % | 0.810 | 4.02 J | |
| | **controller, mean-shift trigger (label-free)** | 44 % | 0.810 | 3.04 J | +0.16 ± 0.15 points |
| | controller, labelled trigger | 24 % | 0.810 | 2.19 J | +0.21 ± 0.19 |
| | oracle (cloud exactly during damage) | 40 % | 0.810 | 2.61 J | +0.12 ± 0.15 |
| T = 20 | always-PC | 0 % | 0.810 | 1.59 J | |
| | controller, mean-shift trigger | 44 % | 0.811 | 3.13 J | −0.11 ± 0.13 |

On this task the whole range between always-PC and always-BP is 0.6 points, so even the oracle cannot beat a blind switcher by a
measurable margin. Always-PC is the cheapest strategy at equal accuracy. The old label-free PC-layer detector adds 6.8 J per stream, more than all the
learning, because it runs a 256×64 relaxation on every photo; the mean-shift trigger costs 0.36 J, about 5 % of that.

Code: [`scripts/periodic_switcher_person.py`](../scripts/periodic_switcher_person.py),
[`experiments/mnist_closed_loop/mnist_closed_loop.py --periodic`](../experiments/mnist_closed_loop/mnist_closed_loop.py),
[`experiments/mnist_closed_loop/rq3_summary.py`](../experiments/mnist_closed_loop/rq3_summary.py)

![Person task, T = 5](figures/rq3_person_T5.png)

## PC vs BP on the person task over 10 seeds

| Learner | Test accuracy, mean ± s.d. (10 seeds) |
|---|---|
| BP | 0.918 ± 0.008 |
| PC | 0.916 ± 0.009 |
| BP − PC (paired) | +0.002 ± 0.012 (paired t-test p = 0.58; Wilcoxon p = 0.56) |

The one-seed result reported before (BP 0.927, PC 0.902) was the seed with the largest gap. Over 10 seeds PC and BP are
indistinguishable. Results: `logs/learning_person_seeds/summary.json`.

## What this means for the thesis

1. **Use a window mean-shift test as the trigger** (RQ1 met). The per-photo free energy stays in the thesis as a negative result.
2. **A controller pays off only where PC is clearly worse than BP** (RQ3 supported on MNIST, not on the person task). Where PC
   matches BP, as for the person head, the energy-optimal policy is simply always-PC.
3. **Limits:** the MNIST trigger uses revealed labels; the person-task damage is synthetic; one device; teacher labels simulated.
