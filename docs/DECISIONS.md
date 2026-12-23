# Key decisions

Short decision records for the thesis: the context, what I chose, what I rejected, and the consequences. The question throughout: should an edge camera adapt by learning locally with Predictive Coding (PC), or by asking a cloud service to learn with Backpropagation (BP)?

---

## 1. Learn only a small head on a frozen YOLOv8n backbone

**Context.** A Raspberry Pi 5 cannot retrain a whole detector, and retraining the backbone would mix the learning-rule question with many other effects.

**Decision.** Keep the YOLOv8n backbone frozen and learn a small 256-64-2 head on its 256-d features.

**Rejected.** Training or fine-tuning the detector itself.

**Consequences.** Every update fits comfortably on the Pi, and PC and BP are compared on exactly the same task. The results hold for this head size; the city-scale model shows where a larger learned part would tip the balance towards the cloud (beyond about 7,500 weights).

## 2. PC and BP in the same numpy code base

**Context.** An energy comparison is only fair if both learning rules run on the same code path with the same data layout.

**Decision.** Implement both learners in numpy for the same head. Check BP against finite differences over all 21,504 weights (max error ≈ 4×10⁻⁹) and against PyTorch autograd.

**Rejected.** PyTorch for BP and a custom PC implementation, which would compare libraries rather than learning rules.

**Consequences.** Differences in time and energy come from the algorithms, not the framework. numpy in Python is not the fastest possible implementation, so absolute numbers are an upper bound; the ratios are what matter.

## 3. A low-cost CPU cloud service with the same code

**Context.** The cloud path needs to be realistic for a camera operator, and its results must not depend on where it runs.

**Decision.** A FastAPI BP service running the same head, tested locally and on an Azure Standard_DS1_v2 VM (1 vCPU, CPU only).

**Rejected.** A GPU instance (expensive, and the head is far too small to use it).

**Consequences.** Learning curves are identical locally and on Azure (max Δ validation loss < 10⁻⁵): the cloud changes the delay, not what is learned. The service uses JSON, about five times larger than raw float32; the binary best case is modelled separately.

## 4. Measure energy on real hardware

**Context.** Two early prototypes reported 48.5 %, 47.8 % and 33 % savings. Those numbers came from assumed energy constants and scripted values.

**Decision.** Measure the energy of each learning step on a Raspberry Pi 5 with a FNIRSI FNB58 USB-C power meter: 3 Ethernet and 3 Wi-Fi runs, energy above idle, phases aligned with logged timestamps. The 19 December runs (under-voltage from a thin cable) are kept as a pilot only.

**Rejected.** Using published or assumed per-operation energy values for the edge device.

**Consequences.** The core result (3.6 mJ for PC, 1.07 mJ for on-device BP, 129–136 mJ for a cloud step) is measured, and the 6 runs agree within 6 %. It also showed that published smartphone Wi-Fi values overstate the Pi's cost about 40-fold. Internet and cloud-CPU energy are still modelled with published values.

## 5. A window-level trigger instead of per-photo free energy

**Context.** The controller needs a label-free signal that the scene has changed.

**Decision.** A mean-shift test of the mean YOLO feature over a window of photos (the Gaussian free energy of the mean feature).

**Rejected.** Per-photo free energy, the original hypothesis: dark and fog photos looked *more* typical, and it reached only AUROC ≈ 0.6.

**Consequences.** AUROC 0.999–1.000 at severities 3–5 (0.95 over all severities) for 256 additions per photo. It is tested on synthetic damage only.

## 6. A hysteresis controller, evaluated against blind switchers

**Context.** A controller that switches between PC and BP must be shown to beat simple alternatives, not just to work.

**Decision.** A hysteresis controller, compared with always-PC, always-BP, an oracle and a periodic switcher that uses the cloud equally often.

**Rejected.** Comparing only against always-BP, which would make any controller look good.

**Consequences.** An honest answer: the controller helps only where PC is clearly less accurate than BP (MNIST, +1.7 to +2.7 points at the same cloud share). Where PC matches BP (the person task), always-PC is cheapest and no policy beats it.

## 7. Simulated teacher labels

**Context.** The closed-loop tests reveal the true label after each prediction, which is an upper bound. In practice, labels would come from a larger model in the cloud.

**Decision.** Agreed with the supervisor: simulate a cloud teacher with label errors, delays and sparse labels, and measure the accuracy lost.

**Rejected.** Reporting perfect-label results only.

**Consequences.** A good teacher (2–10 % wrong) keeps almost all of the gain; above about 20 % wrong labels, learning is worse than not learning. PC and BP are affected equally, so the energy comparison stands. A real large detector's labels are not tested yet.

## 8. Report everything, mark what was fixed in advance

**Context.** Some settings were run after seeing first results.

**Decision.** Report all settings, mark the one fixed in advance, and keep negative results (the failed per-photo trigger, the narrow regime where the controller helps).

**Rejected.** Reporting only the best configuration.

**Consequences.** The claims are smaller but defensible, and every number can be traced to a script and a result file in `logs/`.
