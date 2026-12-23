# Results in detail

All accuracy numbers are measured on held-out data. Edge energy is measured on a Raspberry Pi 5 with a USB power meter; internet and cloud-CPU energy are modelled with published values. The short version is in the [README](../README.md); formulas and the energy model are in [ENERGY_MODEL.md](ENERGY_MODEL.md).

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
| What does a learning step cost on the edge device? | **PC 3.6 mJ, on-device BP 1.07 mJ, cloud BP 129–136 mJ** | **Measured** on a Raspberry Pi 5 with a USB power meter, 8 photos per step, 6 runs agreeing within 6 % ([details](ENERGY_MODEL.md#8-raspberry-pi-5-measurements-20-december-2026)) |
| What does a cloud step cost the whole system? | **≈ 560 mJ as built (70 mJ best case) vs 3.6 mJ for a local PC step** | Camera part measured on the Pi; internet and cloud CPU modelled with published values ([details](ENERGY_MODEL.md)) |
| How does it scale to a whole city? | **Edge stays cheapest for this head** | 1,000 cameras with random damage and one smog episode: ≈ 56 J per camera per day for PC on the cameras (17 J for BP) vs ≈ 1.3 kJ for a rented cloud share and ≥ 7 kJ for own GPU servers. At the measured price per calculation, a shared cloud beats PC on the camera once every layer relaxes and the learned part exceeds ≈ 7,500 weights ([details](ENERGY_MODEL.md#65-a-whole-city-many-slow-edge-devices-vs-one-central-cloud)) |
| What is the computational complexity? | **BP O(W), PC O(T·W) in general; here PC = W + W₂(2T+1)** | Counted with the real update code: at T = 20 a PC update is 21,760 MACs per photo vs 16,640 for the BP backward pass, so on-device BP is cheaper in arithmetic; PC's win is against *cloud* BP ([details](ENERGY_MODEL.md#4b-computational-complexity)) |
| Does sending photos in batches help the cloud? | **Yes, but not enough** | Up to 100× less camera energy than contacting the cloud after every step, but still ≈ 14× local PC, and the improved model arrives seconds to minutes late ([details](ENERGY_MODEL.md#64-frame-by-frame-vs-in-batches)) |
| Is there a reliable label-free trigger? | **Yes, at the window level** | Per-photo free energy fails (dark and fog photos look *more* typical). A mean-shift test of the window's mean YOLO feature reaches AUROC 0.999–1.000 over 40 photos and costs 256 additions per photo ([details](RESULTS_RQ1_RQ3.md#rq1-a-label-free-signal-that-detects-scene-damage)) |
| Does the controller beat a blind switcher? | **Yes, where PC lags BP** | MNIST: +2.7 points over a periodic switcher at the same cloud share, near always-BP accuracy for 6–7 % less energy. Person task: no measurable difference; always-PC is cheapest ([details](RESULTS_RQ1_RQ3.md#rq3-does-the-controller-beat-a-blind-switcher-that-uses-the-cloud-equally-often)) |

**Main conclusion:** the right choice between PC and BP is decided by a **break-even cost ratio** between sending one byte and doing one multiply-accumulate (≈ 13–16 on the person task, ≈ 45–56 on MNIST). Below it, always-BP wins; above it, always-PC wins. A switching controller helps only when PC loses accuracy. **Measured, a Raspberry Pi 5 sits at ρ ≈ 56–59**: above the break-even, so local PC beats cloud BP, but by a factor of about 3.5, far less than published smartphone values (ρ ≈ 1,800–49,000) suggested.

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

![Learning curves of BP and PC on the person task](figures/learning_person.png)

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

![Local vs Azure comparison](figures/compare_local_vs_azure.png)

*The energy panel in this figure is empty on purpose: no energy was measured.*

### 3. Free-energy damage detector (pilot; superseded by the window test in [docs/RESULTS_RQ1_RQ3.md](RESULTS_RQ1_RQ3.md))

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

   ![MNIST closed-loop test](figures/cl_mnist.png)

Details and code: [`experiments/mnist_closed_loop/`](../experiments/mnist_closed_loop/README.md)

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

![Person-task closed-loop test](figures/cl_person.png)

![Person-task closed loop, one-photo detector](figures/cl_person_det1.png)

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

![Imperfect labels](figures/label_noise.png)

Details: [docs/ENERGY_MODEL.md, section 1.2](ENERGY_MODEL.md#12-result-accuracy-lost-with-imperfect-labels), code: [`scripts/label_noise_person.py`](../scripts/label_noise_person.py)

---

## Whole-system energy (camera + internet + cloud)

Every formula and symbol, the meaning of ρ* ≈ 16 and ρ = 100, and the full camera + internet + cloud model are in
**[docs/ENERGY_MODEL.md](ENERGY_MODEL.md)**. In short, per learning step of 8 photos (person task, T = 20):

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

![Energy per learning step](figures/energy_per_step.png)

![Where the energy of a cloud step goes](figures/energy_breakdown_bp.png)

---

## Raspberry Pi measurements

Done on 20 December 2026 with a Raspberry Pi 5 (active cooler, Raspberry Pi OS Lite 64-bit) and a FNIRSI FNB58 USB-C
power meter. Procedure: [`RASPBERRY_PI.md`](RASPBERRY_PI.md); results and method:
[docs/ENERGY_MODEL.md, section 8](ENERGY_MODEL.md#8-raspberry-pi-5-measurements-20-december-2026).

| Learning step (8 photos, T = 20) | Time per step | Energy above idle (median of 3 runs) |
|---|---|---|
| PC on the Pi | 2.72 ms | 3.65 mJ (Ethernet) · 3.58 mJ (Wi-Fi) |
| BP on the Pi | 0.54 ms | 1.07 mJ · 1.06 mJ |
| BP via Azure (8 JSON requests) | 307 ms · 319 ms | 129 mJ · 136 mJ |

Idle power 3.5–3.7 W; round trip Pi → Azure 78.2 ms; 93.5 Mbit/s up, 42.0 Mbit/s down. The measured values replace the
assumptions in `scripts/system_energy_model.py`, `scripts/batching_model.py` and `scripts/fleet_model.py` (price per
calculation 20.9 nJ instead of 1 nJ). Runs from 19 December are a pilot only (under-voltage from a thin cable).
