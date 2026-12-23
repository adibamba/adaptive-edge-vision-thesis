# Learn on the camera or in the cloud? Energy-aware edge AI on a Raspberry Pi 5

**Master's thesis:** *Adaptive Energy-Aware Learning Selection between Predictive Coding and Backpropagation for Edge Vision Surveillance*, Abdoulie A. Jallow, University of L'Aquila, 2025–2026.

**In 30 seconds:** a surveillance camera loses accuracy when the scene changes (night, fog, blur). It can fix itself by learning on the camera with Predictive Coding (PC), or by sending the update to a cloud service that learns with Backpropagation (BP). I built both paths, a controller that chooses between them, and measured the real energy on a Raspberry Pi 5 with a USB power meter and an Azure VM.

**Result:** a learning step on the camera costs **3.6 mJ**; the same step through the cloud costs the camera **129–136 mJ**, up to **38× more**, at the same accuracy (PC 91.6 % vs BP 91.8 %, 10 seeds, difference not significant). A cloud round trip (78 ms) is also too slow for a 30 fps video loop. Default: learn on the camera, call the cloud only when local accuracy is not enough.

[Watch the 8-minute video](https://youtu.be/xBufMvoy9_U) · [Architecture](#2-architecture) · [Key decisions](docs/DECISIONS.md) · [Results](docs/RESULTS.md) · [Reproduce](#6-how-to-reproduce)

> **Status (20 December 2026): all experiments done; thesis writing in progress.** Edge energy is measured on a Raspberry Pi 5 (3 Ethernet + 3 Wi-Fi runs). Internet and cloud-CPU energy are modelled with published values. See [Limitations](#7-limitations-and-what-is-not-shown-yet).

[![Watch the 8-minute thesis video on YouTube](docs/video_thumbnail.jpg)](https://youtu.be/xBufMvoy9_U)

---

## 1. The problem

Cities and companies run many cameras whose detectors were trained once. When the scene shifts (lighting, weather, blur, occlusion), accuracy drops. There are two ways to adapt, and both cost something:

| Option | Cost |
| --- | --- |
| Learn on the camera with BP | Energy and heat on a small processor |
| Stream data to the cloud and learn there | Bandwidth, radio energy and delay |
| Learn on the camera with PC | Unknown: little published work measures PC's energy on a real edge CPU |

**The question:** when should a camera adapt, and should it learn locally (PC) or ask the cloud (BP), to stay accurate for the least energy?

**Research gap.** Published work covers where to run inference, memory-efficient on-device training, test-time adaptation and the theory linking PC to BP. As far as I can find, little work measures the energy of PC versus BP updates on a small edge CPU, or uses a free-energy signal to choose the learning rule ([related work](docs/RELATED_WORK.md); the "to our knowledge" claim is for the supervisor to confirm).

**Scope.** *In:* one edge device, one cloud server, a frozen YOLOv8n backbone with a small learnable head, simulated scene changes on COCO. *Out:* training a detector from scratch, custom hardware, multi-camera or drone systems, security and privacy of offloading, production deployment.

## 2. Architecture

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

| Component | What it is |
| --- | --- |
| Edge device | Raspberry Pi 5 (active cooler, Raspberry Pi OS Lite 64-bit), FNIRSI FNB58 USB-C power meter |
| Feature extractor | YOLOv8n backbone, frozen, 256-d features |
| Learnable head | 256-64-2 classifier, trained with PC (edge) or BP (cloud), numpy |
| Cloud service | FastAPI BP service on an Azure Standard_DS1_v2 VM (1 vCPU, CPU only) |
| Controller | Hysteresis controller driven by a label-free scene-change signal |
| Data | COCO val2017 person task (2,000 balanced photos) with a damage generator; MNIST |

## 3. Key decisions

Each decision with the alternatives and the reasoning is in **[docs/DECISIONS.md](docs/DECISIONS.md)**. In short:

| Decision | Chosen | Instead of | Why |
| --- | --- | --- | --- |
| What learns | Small head on a frozen YOLOv8n backbone | Retraining the detector | Fits a Raspberry Pi; isolates the learning-rule question |
| Implementation | PC and BP both in numpy, same head | PyTorch for BP only | A fair energy comparison on the same code path; BP checked against finite differences and PyTorch |
| Cloud | FastAPI BP service on a 1-vCPU Azure VM | GPU cloud | A realistic low-cost cloud; identical results locally and on Azure |
| Energy | Measured on the Pi with a USB power meter | Assumed energy constants | Earlier assumption-based "savings" were not trustworthy |
| Trigger | Window mean-shift test of the YOLO feature | Per-photo free energy | Per-photo free energy failed (AUROC ≈ 0.6); the window test reached 0.999–1.000 |
| Labels | Simulated cloud teacher with label errors | Perfect labels only | Agreed with the supervisor; shows how much accuracy imperfect labels cost |
| Integrity | Pre-fixed settings marked; negative results reported | Reporting only the best runs | Honest evaluation |

## 4. Results

| Question | Answer |
| --- | --- |
| Is PC as accurate as BP? | **Yes.** Person task, 10 seeds: BP 91.8 ± 0.8 %, PC 91.6 ± 0.9 % (p = 0.58) |
| Energy per learning step on the Pi (8 photos) | **PC 3.6 mJ, on-device BP 1.07 mJ, cloud BP 129–136 mJ** (measured, 6 runs within 6 %) |
| Whole system, one cloud step | ≈ 560 mJ as built (70 mJ best case) vs 3.6 mJ for local PC |
| Can the cloud sit in the per-frame loop? | **No.** 78 ms round trip; a cloud step as built takes 307–319 ms; a frame at 30 fps is 33 ms |
| RQ1: is free energy a valid degradation signal? | Per photo, no (AUROC ≈ 0.6). Window mean-shift test, **yes: 0.999–1.000** at severities 3–5 |
| RQ2: when is PC cheaper than BP? | Against **cloud** BP, yes (break-even ρ\* ≈ 16, Pi measured at ρ ≈ 56–59). Against **on-device** BP, no (3.6 vs 1.07 mJ) |
| RQ3: does the controller beat a blind switcher? | Yes where PC lags BP (MNIST: +2.7 / +1.7 points at the same cloud share). No difference where PC matches BP (person task) |
| City scale (1,000 cameras) | Learning on the cameras stays cheapest for this head: ≈ 56 J per camera per day vs ≈ 1.3 kJ for a rented cloud share |

![Energy per learning step](docs/figures/energy_per_step.png)

**Contributions.**
- **C1. A measured energy break-even** between PC and BP updates: ρ\* ≈ 16 against cloud BP in the cost model, and the
  Raspberry Pi 5 measured at ρ ≈ 56–59; on the device itself BP is 3.4× cheaper than PC (1.07 vs 3.6 mJ per step).
- **C2. A trigger assessment:** per-photo free energy does not detect scene damage (AUROC ≈ 0.6), a window mean-shift test
  of the YOLO feature does (AUROC 0.999–1.000 at severities 3 and 5, 0.95 over all severities).
- **C3. A controller and its evaluation:** the hysteresis controller beats a blind periodic switcher by 1.7–2.7 points at the
  same cloud share where PC lags BP (MNIST); where PC matches BP (person task) no policy beats always-PC.

Every table and figure in detail: **[docs/RESULTS.md](docs/RESULTS.md)**. Trigger and controller studies: [docs/RESULTS_RQ1_RQ3.md](docs/RESULTS_RQ1_RQ3.md). Formulas and the whole-system energy model: [docs/ENERGY_MODEL.md](docs/ENERGY_MODEL.md).

## 5. What went wrong and what I changed

- **Early "savings" were not real.** Two early prototypes reported 48.5 %, 47.8 % and 33 % energy savings. They came from assumed energy constants and scripted values, so I discarded them and measured the energy on real hardware instead. They are not used in the thesis.
- **The first Pi measurements were unreliable.** The 19 December runs showed under-voltage from a thin cable. I treated those runs as a pilot only and repeated the measurements with clean power on 20 December; only those runs are reported.
- **The obvious trigger failed.** Per-photo free energy did not detect scene damage (dark and fog photos looked *more* typical, AUROC ≈ 0.6). A window-level mean-shift test of the YOLO feature worked (AUROC 0.999–1.000) and costs only 256 additions per photo.
- **The controller only pays off in a narrow regime.** Its cost is a mix of the two learners, so at equal accuracy it cannot beat the cheaper one. I report this as a result rather than hiding it: it helps only when PC is clearly less accurate.
- **JSON is about five times larger than raw float32.** Kept as built for simplicity; a binary format would cut cloud traffic, and the best case for the cloud is modelled separately.

## 6. How to reproduce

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
| Cloud learning run | `python scripts/run_cloud_learning.py --url http://<SERVER_ADDRESS>:8000` | curves as in [docs/RESULTS.md](docs/RESULTS.md#2-cloud-bp-service-local-vs-azure) |
| Computational complexity | `python scripts/complexity.py` | exact MAC counts, figure and timing in docs/ENERGY_MODEL.md, section 4b |
| City-scale fleet model | `python scripts/fleet_model.py` | docs/ENERGY_MODEL.md, section 6.5 |
| Frame by frame vs batches | `python scripts/batching_model.py` | table and figure in docs/ENERGY_MODEL.md, section 6.4 |
| Whole-system energy | `python scripts/system_energy_model.py` | tables and figures in docs/ENERGY_MODEL.md |
| Pi energy phases (on the Raspberry Pi, power meter logging) | `python scripts/pi_energy_phases.py --network ethernet --url http://<SERVER_ADDRESS>:8000 --rest 120` | `logs/pi_phases_<host>_<time>.json` |
| Pi energy per step | `python scripts/meter_to_energy.py --meter <meter.csv> --phases <phase logs> --auto-align` | mJ per step per phase, as in docs/ENERGY_MODEL.md, section 8 |
| Redraw closed-loop figures | `python scripts/replot_closed_loop.py` | `docs/figures/cl_person.png`, `cl_mnist.png` |
| MNIST closed loop | `python experiments/mnist_closed_loop/mnist_closed_loop.py --data <MNIST_RAW_FOLDER> --seeds 5` | table in [docs/RESULTS.md](docs/RESULTS.md#4-closed-loop-test-on-mnist-feasibility-of-the-formulation) |
| RQ1 trigger signals | `python scripts/trigger_signals_person.py --windows 1,5,8,40` | AUROC table in docs/RESULTS_RQ1_RQ3.md (needs `logs/val2017_person_damaged.npz`) |
| RQ3, person task | `python scripts/periodic_switcher_person.py --T 5 --out logs/periodic_switcher_T5` | controller vs periodic switcher, docs/RESULTS_RQ1_RQ3.md |
| RQ3, MNIST | `python experiments/mnist_closed_loop/mnist_closed_loop.py --data <MNIST_RAW_FOLDER> --seeds 3 --T 2 --periodic --out results_periodic_T2`, then `rq3_summary.py` | +2.7 points over the periodic switcher |
| PC vs BP, 10 seeds | `python scripts/learning_person.py --seed <0-9> --out logs/learning_person_seeds/seed<k>` | 0.918 vs 0.916 |

Feature extraction from COCO needs `ultralytics` and the COCO val2017 images (not included, see below). The damaged-photo
features (`logs/val2017_person_damaged.npz`, 9.5 MB, not committed) come from `python scripts/extract_val2017_damaged.py
--images <COCO val2017 folder>` (about 20 minutes on a 2-core CPU).
Replace `<SERVER_ADDRESS>` with your own server. No server address is published in this repository.

## 7. Limitations and what is not shown yet

- **Labels are assumed known.** The closed-loop tests reveal the true label after each prediction (an upper bound). Agreed with the supervisor: real-world labels will come from a **larger teacher model in the cloud**, and the accuracy lost with imperfect labels is measured ([docs/RESULTS.md, section 6](docs/RESULTS.md#6-imperfect-labels-cloud-teacher)). The teacher is still **simulated** (random label errors); a real large detector's labels are not tested yet.
- **Edge energy is measured on one device only** (one Raspberry Pi 5, numpy in Python). The energy per byte of a large
  bulk transfer, and the radio's waiting power separately from the HTTP/JSON work, are not measured yet.
- **The label-free trigger is tested on synthetic damage only.** The window mean-shift test works there (AUROC ≥ 0.999 at
  severity 3–5); real degraded video may shift the features differently. The MNIST controller still uses revealed labels.
- **Synthetic damage only.** No real degraded video yet.
- **Cloud CPU and internet energy** are modelled with published values (see [docs/ENERGY_MODEL.md](docs/ENERGY_MODEL.md)), not measured.
- **Some settings were run after seeing the first results.** All are reported, the pre-fixed one is marked.
- RQ3 on the person task cannot separate controllers: PC and BP differ by only 0.6 points there.

## Research questions and hypotheses

| Question | Hypothesis | Status |
|---|---|---|
| RQ1. Is normalized free energy a valid signal of model degradation? | AUROC ≥ 0.90 | **Answered:** per-photo free energy, no (≈ 0.6); window mean-shift test (the Gaussian free energy of the mean feature), **yes: 0.999–1.000** at severity 3–5, 0.95 overall ([details](docs/RESULTS_RQ1_RQ3.md)) |
| RQ2. When is a PC update cheaper than a BP update? | A break-even point exists | **Answered and measured** (Raspberry Pi 5): against cloud BP, PC is cheaper (break-even ρ\* ≈ 16, measured ρ ≈ 56–59; 3.6 mJ vs 129–136 mJ per step on the Pi); against on-device BP, PC is **not** cheaper (3.6 vs 1.07 mJ) |
| RQ3. Does the controller beat a periodic switcher at equal duty cycle? | Hybrid lies above the periodic switcher's energy-vs-accuracy curve | **Answered:** yes on MNIST (+2.7 / +1.7 points at the same cloud share, every seed; above the whole curve); no measurable difference on the person task, where PC matches BP and even the oracle gains < 0.2 points ([details](docs/RESULTS_RQ1_RQ3.md)) |

## Skills shown

Python · numpy · PyTorch (gradient checks) · YOLOv8 · FastAPI · Microsoft Azure (VM) · Raspberry Pi 5 · power and energy measurement · experiment design and statistics · technical writing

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
  RESULTS.md     all result tables and figures in detail
  DECISIONS.md   key design decisions and trade-offs
  RELATED_WORK.md related work and the novelty claim
```

## Licences and data

- **Code in this repository:** see `LICENSE`.
- **YOLOv8 (Ultralytics)** is AGPL-3.0. It is used as an installed dependency; no weights are included.
- **COCO** annotations are CC BY 4.0; images keep their original Flickr licences. No COCO images are included; only derived feature files and labels may be.
- **MNIST** data is not included; download it separately.

## Citation

If you use this work, please cite the thesis (details to be added after submission).

*Author: Abdoulie A Jallow, University of L'Aquila (UnivAQ), Master's thesis 2025–2026.*
