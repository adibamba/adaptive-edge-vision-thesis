# Adaptive Energy-Aware Learning Selection between Predictive Coding and Backpropagation for Edge Vision Surveillance

Master's thesis code and results. The idea: an edge camera adapts a small classifier head **locally with Predictive Coding (PC)**, or sends the update to a **cloud Backpropagation (BP)** service, and a controller chooses between them to save energy at acceptable accuracy.

> **Status (20 December 2026): all experiments done; thesis writing in progress.**
> All accuracy numbers below are measured on held-out data. **Edge energy is now measured on a Raspberry Pi 5** with a USB power meter (20 Dec 2026: 3 Ethernet + 3 Wi-Fi runs, clean power): a PC step, an on-device BP step and a cloud BP step. The internet's and the cloud CPU's energy remain modelled with published values. See [Raspberry Pi measurements](#raspberry-pi-measurements) and [What is not shown yet](#what-is-not-shown-yet).


## Video (5 min)

[![Watch the 5-minute thesis video on YouTube](docs/video_thumbnail.jpg)](https://youtu.be/p5i9g0xHkQ0)

A narrated walk-through: the idea in simple words, what PC and BP are, the Raspberry Pi 5 setup and power meter,
the Azure benchmark, the measured energy per learning step, the answers to the three research questions, and a
1,000-camera city model. Subtitles are burnt in; a separate [subtitle file (.srt)](docs/video/thesis_video_5min.srt)
is included. Click the image to watch it on YouTube (with chapters), or open the [video file in this repo](docs/video/thesis_video_5min.mp4).

---

## Contents
- [Video (5 min)](#video-5-min)
0. [The research: topic, goal, gap, questions, feasibility](#the-research)
1. [Headline results](#headline-results)
2. [System overview](#system-overview)
3. [Results in detail](#results-in-detail)
4. [Whole-system energy](#whole-system-energy-camera--internet--cloud)
5. [What is not shown yet](#what-is-not-shown-yet)
6. [Repository layout](#repository-layout)
7. [How to reproduce](#how-to-reproduce)
8. [Raspberry Pi measurements](#raspberry-pi-measurements)
9. [Earlier prototypes](#earlier-prototypes)
10. [Licences and data](#licences-and-data)

---

## The research

**Research topic.** Adaptive energy-aware learning selection between Predictive Coding (PC) and Backpropagation (BP)
for edge vision surveillance.

**Problem.** A deployed detector loses accuracy when the scene shifts (lighting, weather, blur, occlusion). Updating it
with BP on an edge processor costs energy and heat; streaming frames to the cloud costs bandwidth, radio energy and
time. An edge camera therefore needs a policy for *when* and *how* to adapt.

**Research goal.** Keep an edge camera accurate under changing scenes while spending as little energy as possible, with
a controller that decides at run time between (1) not adapting, (2) learning locally with PC, and (3) asking the cloud
to learn with BP. The thesis does not assume that one learning rule wins; it measures when each one does.

**Research gap.** Published work covers where to run inference (inference offloading), memory-efficient on-device
training, test-time adaptation (e.g. TENT), and the theory linking PC to BP. Little work, as far as we can find,
measures the energy cost of PC versus BP updates on a small edge CPU, or uses a free-energy signal to *choose* the
learning rule. A literature check (20 Dec 2026, [docs/RELATED_WORK.md](docs/RELATED_WORK.md)) found neighbouring work on PC
accuracy, on-device BP training energy and cloud-assisted video adaptation, but none that combines them; the supervisor should
confirm this "to our knowledge" claim.

**Contributions.**
- **C1. A measured energy break-even** between PC and BP updates: ρ\* ≈ 16 against cloud BP in the cost model, and the
  Raspberry Pi 5 measured at ρ ≈ 56–59; on the device itself BP is 3.4× cheaper than PC (1.07 vs 3.6 mJ per step).
- **C2. A trigger assessment:** per-photo free energy does not detect scene damage (AUROC ≈ 0.6), a window mean-shift test
  of the YOLO feature does (AUROC 0.999–1.000 at severities 3 and 5, 0.95 over all severities).
- **C3. A controller and its evaluation:** the hysteresis controller beats a blind periodic switcher by 1.7–2.7 points at the
  same cloud share where PC lags BP (MNIST); where PC matches BP (person task) no policy beats always-PC.

**Research questions, hypotheses and current status.**

| Question | Hypothesis | Status |
|---|---|---|
| RQ1. Is normalized free energy a valid signal of model degradation? | AUROC ≥ 0.90 | **Answered:** per-photo free energy, no (≈ 0.6); window mean-shift test (the Gaussian free energy of the mean feature), **yes: 0.999–1.000** at severity 3–5, 0.95 overall ([details](docs/RESULTS_RQ1_RQ3.md)) |
| RQ2. When is a PC update cheaper than a BP update? | A break-even point exists | **Answered and measured** (Raspberry Pi 5): against cloud BP, PC is cheaper (break-even ρ\* ≈ 16, measured ρ ≈ 56–59; 3.6 mJ vs 129–136 mJ per step on the Pi); against on-device BP, PC is **not** cheaper (3.6 vs 1.07 mJ) |
| RQ3. Does the controller beat a periodic switcher at equal duty cycle? | Hybrid lies above the periodic switcher's energy-vs-accuracy curve | **Answered:** yes on MNIST (+2.7 / +1.7 points at the same cloud share, every seed; above the whole curve); no measurable difference on the person task, where PC matches BP and even the oracle gains < 0.2 points ([details](docs/RESULTS_RQ1_RQ3.md)) |

**Academic feasibility.**

| Dimension | Status | Evidence |
|---|---|---|
| Algorithms and code | Ready | BP verified to ≈ 4×10⁻⁹ (finite differences, PyTorch); PC learns real held-out tasks; cloud BP server; closed-loop experiments |
| Data | Ready | MNIST; COCO val2017 (public), with a damage generator |
| Cloud | Ready | Azure Standard_DS1_v2 (1 vCPU) running the BP service |
| Edge energy measurement | **Done** | Raspberry Pi 5 + FNIRSI FNB58 USB-C power meter, 6 runs (December 2026) |
| Time | Feasible if scope is held | Six-month master's thesis |
| Risk | Managed | Every outcome is a result: if PC is more expensive, the measured break-even is itself the contribution |

**Scope.** *In:* one edge device, one cloud server, frozen YOLOv8n backbone with a small learnable head, simulated scene
changes on COCO. *Out:* training a detector from scratch, custom hardware or chips, multi-camera or drone systems,
security and privacy of offloading, production deployment.

**Main conclusion so far** (details in [docs/ENERGY_MODEL.md](docs/ENERGY_MODEL.md#7-what-this-means)): learn locally
with PC by default; call the cloud only when local accuracy is not enough, preferably in batches. Rule: *choose PC
whenever ρ > ρ\* ≈ 16 and its accuracy is acceptable.* Measured on a Raspberry Pi 5, a local PC step costs 3.6 mJ and a
cloud step 129–136 mJ for the Pi alone (≈ 560 mJ for the whole system as built, 70 mJ in the best case for the cloud).

---

## Headline results

| Question | Result | Evidence |
|---|---|---|
| Is the BP implementation correct? | Yes | Finite-difference check over all 21,504 weights (max error ≈ 4×10⁻⁹) and match with PyTorch autograd |
| Can PC learn a real task? | Yes | Person present/absent on COCO val2017 + YOLOv8n features, 10 seeds: **BP 91.8 ± 0.8 %, PC 91.6 ± 0.9 %** test accuracy (chance 50 %; paired difference not significant, p = 0.58) |
| Does the cloud path behave the same as local? | Yes | Identical learning curves locally and on Azure (max Δ validation loss < 10⁻⁵) |
| Can the cloud sit in the per-frame loop? | **No** | Median round trip 8.9 ms local, **78.6 ms Azure** (78.2 ms from the Raspberry Pi 5); a whole cloud step as built takes 307–319 ms. The frame period at 30 fps is 33 ms |
| Does adapting under damage help? | Yes, a little | Person task: 0.778 → ≈ 0.81 accuracy during damage, no forgetting (retention ≥ 0.997) |
| Is PC as accurate as BP? | Yes, with enough relaxation steps | Person task: difference 0.000 ± 0.002 over 40 runs; MNIST with a short budget: PC 4–6 points behind |
| Does the hybrid controller save energy? | **Only in a narrow regime** | Its cost is a mix of the two fixed learners, so at equal accuracy it cannot beat the cheaper one. It pays off only when PC is clearly less accurate; on MNIST it then beats every blind switcher and always-BP |
| What does a learning step cost on the edge device? | **PC 3.6 mJ, on-device BP 1.07 mJ, cloud BP 129–136 mJ** | **Measured** on a Raspberry Pi 5 with a USB power meter, 8 photos per step, 6 runs agreeing within 6 % ([details](docs/ENERGY_MODEL.md#8-raspberry-pi-5-measurements-20-december-2026)) |
| What does a cloud step cost the whole system? | **≈ 560 mJ as built (70 mJ best case) vs 3.6 mJ for a local PC step** | Camera part measured on the Pi; internet and cloud CPU modelled with published values ([details](docs/ENERGY_MODEL.md)) |
| How does it scale to a whole city? | **Edge stays cheapest for this head** | 1,000 cameras with random damage and one smog episode: ≈ 56 J per camera per day for PC on the cameras (17 J for BP) vs ≈ 1.3 kJ for a rented cloud share and ≥ 7 kJ for own GPU servers. At the measured price per calculation, a shared cloud beats PC on the camera once every layer relaxes and the learned part exceeds ≈ 7,500 weights ([details](docs/ENERGY_MODEL.md#65-a-whole-city-many-slow-edge-devices-vs-one-central-cloud)) |
| What is the computational complexity? | **BP O(W), PC O(T·W) in general; here PC = W + W₂(2T+1)** | Counted with the real update code: at T = 20 a PC update is 21,760 MACs per photo vs 16,640 for the BP backward pass, so on-device BP is cheaper in arithmetic; PC's win is against *cloud* BP ([details](docs/ENERGY_MODEL.md#4b-computational-complexity)) |
| Does sending photos in batches help the cloud? | **Yes, but not enough** | Up to 100× less camera energy than contacting the cloud after every step, but still ≈ 14× local PC, and the improved model arrives seconds to minutes late ([details](docs/ENERGY_MODEL.md#64-frame-by-frame-vs-in-batches)) |
| Is there a reliable label-free trigger? | **Yes, at the window level** | Per-photo free energy fails (dark and fog photos look *more* typical). A mean-shift test of the window's mean YOLO feature reaches AUROC 0.999–1.000 over 40 photos and costs 256 additions per photo ([details](docs/RESULTS_RQ1_RQ3.md#rq1-a-label-free-signal-that-detects-scene-damage)) |
| Does the controller beat a blind switcher? | **Yes, where PC lags BP** | MNIST: +2.7 points over a periodic switcher at the same cloud share, near always-BP accuracy for 6–7 % less energy. Person task: no measurable difference; always-PC is cheapest ([details](docs/RESULTS_RQ1_RQ3.md#rq3-does-the-controller-beat-a-blind-switcher-that-uses-the-cloud-equally-often)) |

**Main conclusion:** the right choice between PC and BP is decided by a **break-even cost ratio** between sending one byte and doing one multiply-accumulate (≈ 13–16 on the person task, ≈ 45–56 on MNIST). Below it, always-BP wins; above it, always-PC wins. A switching controller helps only when PC loses accuracy. **Measured, a Raspberry Pi 5 sits at ρ ≈ 56–59**: above the break-even, so local PC beats cloud BP, but by a factor of about 3.5, far less than published smartphone values (ρ ≈ 1,800–49,000) suggested.

---

## System overview

```
 camera frame ──► YOLOv8n backbone (frozen) ──► 256-d features
                                                   │
                          ┌────────────────────────┴───────────────────────┐
                          ▼                                                ▼
             EDGE: small head 256-64-2                       CLOUD: BP service (FastAPI)
             trained locally with PC                         same head, exact gradients
             (T relaxation steps)                            ~5.3 KB JSON per request
                          ▲                                                ▲
                          └──────── controller (free-energy signal) ───────┘
                                    picks PC or BP per step
```

---

## Results in detail

### 1. PC vs BP on the person task

2,000 balanced COCO val2017 photos (person clearly visible vs. no person), YOLOv8n features, 256-64-2 head, 400 test photos.

| Learner | Test accuracy, seed 0 | Mean ± s.d., 10 seeds |
|---|---|---|
| Majority baseline | 0.500 | 0.500 |
| BP (numpy) | 0.927 | **0.918 ± 0.008** |
| PC (numpy) | 0.902 | **0.916 ± 0.009** |

The mean cosine between the PC update and the true BP gradient was 0.999 during training. Seed 0 had the largest gap; over
10 seeds the paired difference is 0.002 ± 0.012 (p = 0.58), so PC and BP are equally accurate on this task.

![Learning curves of BP and PC on the person task](docs/figures/learning_person.png)

### 2. Cloud BP service: local vs Azure

Same seed, 20 epochs, 24,000 update steps.

| Quantity | Local server | Azure VM |
|---|---|---|
| Best epoch (on validation) | 9 | 9 |
| Validation loss / accuracy at best epoch | 0.0807 / 0.9375 | same |
| Test loss / accuracy at best epoch | 0.0951 / 0.910 | same |
| RTT median (ms) | 8.9 | **78.6** |
| RTT 95th percentile (ms) | 19.1 | 89.3 |
| Server compute per step (ms) | 1.85 | 1.10 |
| Data sent, 24,000 steps | 127 MB | 127 MB |

The machine does not change what is learned, only the delay. The Azure VM is CPU-only. JSON payloads are about five times larger than raw float32; a binary format would cut traffic.

![Local vs Azure comparison](docs/figures/compare_local_vs_azure.png)

*The energy panel in this figure is empty on purpose: no energy was measured.*

### 3. Free-energy damage detector (pilot; superseded by the window test in [docs/RESULTS_RQ1_RQ3.md](docs/RESULTS_RQ1_RQ3.md))

| Signal | AUROC | Comment |
|---|---|---|
| Single-frame free energy | 0.46 | below chance |
| 15-frame window, all 12 conditions | 0.796 | target 0.90 not met |
| 15-frame window, severity ≥ 3 | 0.878 | target 0.90 not met |
| Simple camera statistics | 0.998 | the synthetic damage is easy to detect by other means |

### 4. Closed-loop test on MNIST (feasibility of the formulation)

One shared 784-H-10 network, pretrained with BP, then deployed on a stream with drift episodes. Five strategies: frozen, always-PC, always-BP, hybrid (free-energy trigger), oracle. Energy counted as MACs and transmitted bytes; ρ = cost of one byte relative to one MAC.

Accuracy during drift (mean over seeds), BP steps used by the hybrid (of 800):

| Setting (seeds) | Frozen | PC | BP | Hybrid | Oracle | Hybrid BP steps |
|---|---|---|---|---|---|---|
| T = 20, lr 0.01 (5) — *fixed in advance* | 0.509 | 0.638 | 0.644 | 0.644 | 0.643 | 348 |
| T = 2, lr 0.01 (3) | 0.513 | 0.582 | 0.645 | 0.642 | 0.640 | 367 |
| T = 5, lr 0.01 (3) | 0.513 | 0.604 | 0.645 | 0.643 | 0.642 | 359 |
| T = 20, lr 0.03 (3) | 0.513 | 0.705 | 0.706 | 0.703 | 0.704 | 334 |
| T = 5, lr 0.03 (3) | 0.513 | 0.667 | 0.706 | 0.699 | 0.700 | 344 |

Edge energy for the whole stream, T = 5, lr 0.01 (mJ; e_mac = 1 nJ used only for scale):

| Strategy | ρ = 20 | ρ = 100 | ρ = 300 |
|---|---|---|---|
| Always-PC | 4,148 | 4,148 | 4,148 |
| Always-BP | 2,881 | 6,602 | 15,903 |
| Hybrid | 3,591 | 5,308 | 9,602 |

- With a short inference budget (T = 2 or 5) PC lags BP by 4–6 points; the hybrid recovers BP-level accuracy with about **45 % of the BP steps**.
- The trigger fired within 0–1 steps of each episode onset; the hybrid tracked the oracle.
- Break-even ρ* ≈ 56 (T = 20) and ≈ 45 (T = 2, 5). At ρ = 100 the hybrid uses ≈ 20 % less energy than always-BP at the same accuracy, but more than always-PC.
- This test uses revealed labels (test-then-train), so its trigger is not label-free.

   ![MNIST closed-loop test](docs/figures/cl_mnist.png)

Details and code: [`experiments/mnist_closed_loop/`](experiments/mnist_closed_loop/README.md)

### 5. Closed-loop test on the person task

8 damage scenarios (noise, blur, darkness, fog at two severities), 5 seeds. Accuracy during damage:

| Setting | Frozen | PC | BP | Hybrid (label-free) | Hybrid (labelled) | Oracle |
|---|---|---|---|---|---|---|
| T = 20, lr 0.01 — *fixed in advance* | 0.778 | 0.810 | 0.810 | 0.810 | 0.811 | 0.810 |
| T = 5, lr 0.01 | 0.778 | 0.804 | 0.810 | 0.807 | 0.810 | 0.810 |
| T = 5, lr 0.03 | 0.778 | 0.812 | 0.813 | 0.812 | 0.810 | 0.812 |

- Adapting raises accuracy under damage by ≈ 3 points on average (up to 7 for strong blur); retention on clean photos stays ≥ 0.997.
- PC and BP are indistinguishable (paired difference 0.000 ± 0.002 over 40 runs at T = 20). In one case (blur, severity 5, lr 0.03) PC beat BP, 0.651 vs 0.624.
- Break-even ρ ≈ 13–16. The labelled hybrid is never cheaper than the better fixed learner. The label-free detector itself costs ≈ 399 M MACs (five times always-PC), so that hybrid beats always-BP only above ρ ≈ 140 and never beats always-PC.
- With the detector on one photo per step, it switches to BP at single unusual photos, also outside damage episodes.

![Person-task closed-loop test](docs/figures/cl_person.png)

![Person-task closed loop, one-photo detector](docs/figures/cl_person_det1.png)

### 6. Imperfect labels (cloud teacher)

The tests above reveal the true label after each prediction. Agreed with the supervisor: in the real world the labels
come from a larger teacher model in the cloud. Same closed loop, only the labels change (accuracy during damage,
measured against the true labels, 8 scenarios × 5 seeds):

| Label source | PC | BP |
|---|---|---|
| No learning (frozen) | 0.778 | 0.778 |
| Perfect labels | 0.810 | 0.812 |
| Good teacher (2–10 % wrong) | 0.803 | 0.805 |
| Medium teacher (5–25 % wrong) | 0.784 | 0.787 |
| 20 % wrong labels | 0.773 | 0.777 |
| Labels 200 photos late | 0.803 | 0.805 |
| Only 10 % of photos labelled | 0.788 | 0.786 |
| Own predictions (no teacher) | 0.773 | 0.772 |

- A good teacher keeps almost all of the gain; above ≈ 20 % wrong labels learning is worse than not learning.
- Late or sparse labels cost little; learning from its own predictions does not help.
- PC and BP are affected equally, so the energy comparison is unchanged.

![Imperfect labels](docs/figures/label_noise.png)

Details: [docs/ENERGY_MODEL.md, section 1.2](docs/ENERGY_MODEL.md#12-result-accuracy-lost-with-imperfect-labels), code: [`scripts/label_noise_person.py`](scripts/label_noise_person.py)

---

## Whole-system energy (camera + internet + cloud)

Every formula and symbol, the meaning of ρ* ≈ 16 and ρ = 100, and the full camera + internet + cloud model are in
**[docs/ENERGY_MODEL.md](docs/ENERGY_MODEL.md)**. In short, per learning step of 8 photos (person task, T = 20):

| Connection | camera only (mJ) | whole system (mJ) |
|---|---|---|
| **local PC, any connection (measured, Raspberry Pi 5)** | **3.6** | **3.6** |
| **cloud BP, Ethernet, JSON as built (camera measured)** | **129** | **559** |
| **cloud BP, Wi-Fi, JSON as built (camera measured)** | **136** | **566** |
| cloud BP, Ethernet, binary (best case for the cloud, modelled) | 0 | 70 |
| cloud BP, Wi-Fi bulk rate, binary (published values) | 19 | 89 |
| cloud BP, Wi-Fi small transfers, JSON (published values) | 5,331 | 5,760 |

A cloud step as built takes 307–319 ms, the round trip alone 78 ms: more than two video frames. The internet and
cloud-CPU parts are published estimates; the published smartphone Wi-Fi values overstate the Pi's cost about 40-fold.

![Energy per learning step](docs/figures/energy_per_step.png)

![Where the energy of a cloud step goes](docs/figures/energy_breakdown_bp.png)

---

## What is not shown yet

- **Labels are assumed known.** The closed-loop tests reveal the true label after each prediction (an upper bound). Agreed with the supervisor: real-world labels will come from a **larger teacher model in the cloud**, and the accuracy lost with imperfect labels is measured (section 6 above). The teacher is still **simulated** (random label errors); a real large detector's labels are not tested yet.
- **Edge energy is measured on one device only** (one Raspberry Pi 5, numpy in Python). The energy per byte of a large
  bulk transfer, and the radio's waiting power separately from the HTTP/JSON work, are not measured yet.
- **The label-free trigger is tested on synthetic damage only.** The window mean-shift test works there (AUROC ≥ 0.999 at
  severity 3–5); real degraded video may shift the features differently. The MNIST controller still uses revealed labels.
- **Synthetic damage only.** No real degraded video yet.
- **Cloud CPU and internet energy** are modelled with published values (see [docs/ENERGY_MODEL.md](docs/ENERGY_MODEL.md)), not measured.
- **Some settings were run after seeing the first results.** All are reported, the pre-fixed one is marked.
- RQ3 on the person task cannot separate controllers: PC and BP differ by only 0.6 points there.

---

## Repository layout

```
config/           controller and energy configuration (used by the earlier prototypes; edge values now measured)
server/           cloud BP service (FastAPI) used locally and on Azure
src/learning/     numpy PC and BP learners, gradient checks (pc_vs_bp.py)
scripts/          feature extraction, training, cloud runs, benchmarks, release check
experiments/
  mnist_closed_loop/   MNIST closed-loop feasibility experiment
logs/             result JSON files (figures are copied to docs/figures/)
docs/
  figures/        figures shown in this README
  RASPBERRY_PI.md Pi set-up and the power-measurement procedure as done
  ENERGY_MODEL.md all formulas, symbols and the whole-system energy model
  RESULTS_RQ1_RQ3.md trigger signals (RQ1), controller vs blind switchers (RQ3), 10-seed PC vs BP
  RELATED_WORK.md related work and the novelty claim
```

---

## How to reproduce

Requirements: Python 3.10+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

| Step | Command | Expected |
|---|---|---|
| Gradient checks | `python src/learning/pc_vs_bp.py` | `all checks passed` |
| Person-task learning | `python scripts/learning_person.py` | BP ≈ 0.93, PC ≈ 0.90 test accuracy |
| Cloud service (local) | `uvicorn server.azure_server:app --port 8000` | `/health` returns ok |
| Cloud learning run | `python scripts/run_cloud_learning.py --url http://<SERVER_ADDRESS>:8000` | curves as in section 2 |
| Computational complexity | `python scripts/complexity.py` | exact MAC counts, figure and timing in docs/ENERGY_MODEL.md, section 4b |
| City-scale fleet model | `python scripts/fleet_model.py` | docs/ENERGY_MODEL.md, section 6.5 |
| Frame by frame vs batches | `python scripts/batching_model.py` | table and figure in docs/ENERGY_MODEL.md, section 6.4 |
| Whole-system energy | `python scripts/system_energy_model.py` | tables and figures in docs/ENERGY_MODEL.md |
| Pi energy phases (on the Raspberry Pi, power meter logging) | `python scripts/pi_energy_phases.py --network ethernet --url http://<SERVER_ADDRESS>:8000 --rest 120` | `logs/pi_phases_<host>_<time>.json` |
| Pi energy per step | `python scripts/meter_to_energy.py --meter <meter.csv> --phases <phase logs> --auto-align` | mJ per step per phase, as in docs/ENERGY_MODEL.md, section 8 |
| Redraw closed-loop figures | `python scripts/replot_closed_loop.py` | `docs/figures/cl_person.png`, `cl_mnist.png` |
| MNIST closed loop | `python experiments/mnist_closed_loop/mnist_closed_loop.py --data <MNIST_RAW_FOLDER> --seeds 5` | table in section 4 |
| RQ1 trigger signals | `python scripts/trigger_signals_person.py --windows 1,5,8,40` | AUROC table in docs/RESULTS_RQ1_RQ3.md (needs `logs/val2017_person_damaged.npz`) |
| RQ3, person task | `python scripts/periodic_switcher_person.py --T 5 --out logs/periodic_switcher_T5` | controller vs periodic switcher, docs/RESULTS_RQ1_RQ3.md |
| RQ3, MNIST | `python experiments/mnist_closed_loop/mnist_closed_loop.py --data <MNIST_RAW_FOLDER> --seeds 3 --T 2 --periodic --out results_periodic_T2`, then `rq3_summary.py` | +2.7 points over the periodic switcher |
| PC vs BP, 10 seeds | `python scripts/learning_person.py --seed <0-9> --out logs/learning_person_seeds/seed<k>` | 0.918 vs 0.916 |

Feature extraction from COCO needs `ultralytics` and the COCO val2017 images (not included, see below). The damaged-photo
features (`logs/val2017_person_damaged.npz`, 9.5 MB, not committed) come from `python scripts/extract_val2017_damaged.py
--images <COCO val2017 folder>` (about 20 minutes on a 2-core CPU).
Replace `<SERVER_ADDRESS>` with your own server. No server address is published in this repository.

---

## Raspberry Pi measurements

Done on 20 December 2026 with a Raspberry Pi 5 (active cooler, Raspberry Pi OS Lite 64-bit) and a FNIRSI FNB58 USB-C
power meter. Procedure: [`docs/RASPBERRY_PI.md`](docs/RASPBERRY_PI.md); results and method:
[docs/ENERGY_MODEL.md, section 8](docs/ENERGY_MODEL.md#8-raspberry-pi-5-measurements-20-december-2026).

| Learning step (8 photos, T = 20) | Time per step | Energy above idle (median of 3 runs) |
|---|---|---|
| PC on the Pi | 2.72 ms | 3.65 mJ (Ethernet) · 3.58 mJ (Wi-Fi) |
| BP on the Pi | 0.54 ms | 1.07 mJ · 1.06 mJ |
| BP via Azure (8 JSON requests) | 307 ms · 319 ms | 129 mJ · 136 mJ |

Idle power 3.5–3.7 W; round trip Pi → Azure 78.2 ms; 93.5 Mbit/s up, 42.0 Mbit/s down. The measured values replace the
assumptions in `scripts/system_energy_model.py`, `scripts/batching_model.py` and `scripts/fleet_model.py` (price per
calculation 20.9 nJ instead of 1 nJ). Runs from 19 December are a pilot only (under-voltage from a thin cable).

---

## Earlier prototypes

Two earlier simulations (an MNIST benchmark and a YOLO demonstration) reported savings of 48.5 %, 47.8 % and 33 %. Those figures follow from **assumed** energy constants and scripted values. They are **not results** and are not used in the thesis. The experiments above replace them.

---

## Licences and data

- **Code in this repository:** see `LICENSE`.
- **YOLOv8 (Ultralytics)** is AGPL-3.0. It is used as an installed dependency; no weights are included.
- **COCO** annotations are CC BY 4.0; images keep their original Flickr licences. No COCO images are included; only derived feature files and labels may be.
- **MNIST** data is not included; download it separately.

## Citation

If you use this work, please cite the thesis (details to be added after submission).

*Author: Abdoulie A Jallow, University of L'Aquila (UnivAQ), Master's thesis 2025–2026.*
