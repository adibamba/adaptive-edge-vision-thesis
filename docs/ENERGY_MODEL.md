# Mathematical model and whole-system energy

This document defines every formula used in the experiments, says what each symbol means, and extends the energy
model from "calculations + bytes on the camera" to the **whole system: camera + internet + cloud**.
Each part has a short *In plain words* note. The text is written so it can go into the thesis chapter
"Method" (sections 1–4) and "Results / Energy" (sections 5–7).

> **Status (20 Dec 2026).** Counts (calculations, bytes, number of cloud steps) are produced by the experiments.
> The edge values are now **measured on a Raspberry Pi 5** with a USB power meter (section 8): energy of a PC step,
> of an on-device BP step and of a cloud BP step on Ethernet and Wi-Fi, round-trip time to Azure and bandwidth. Cloud
> compute time is measured on the Azure VM. The internet's energy per byte and the cloud CPU's power remain
> **published values**. Every value and its source is listed in `scripts/system_energy_model.py` (`PARAMS`).

---

## 1. The small network ("head")

The YOLOv8n backbone turns each camera photo into a list of 256 numbers (features). **How they are derived:** the photo
is letterboxed to 640 × 640 pixels and passed through the pretrained, frozen YOLOv8n. We read the output of its
**layer 9, the SPPF block at the end of the backbone**: a feature map of 256 channels on a 20 × 20 grid. Averaging each
channel over the 400 grid cells (global average pooling) gives one number per channel, so 256 numbers per photo
(`scripts/extract_real_features.py`). These summarise *what* is in the image, not *where*; that is enough for the
"person present?" task, but a full detector would keep the grid. A small network then decides
"person" or "no person":

$$h = \tanh(W_1 x), \qquad y = W_2 h$$

| Symbol | Size | Meaning | In plain words |
|---|---|---|---|
| $x$ | 256 | feature vector of one photo | the photo, summarised as 256 numbers |
| $W_1$ | 64 × 256 | first-layer weights | what the network has learned (part 1) |
| $h$ | 64 | hidden activity | intermediate "impressions" |
| $\tanh$ | – | squashing function, output between −1 and 1 | keeps numbers in a safe range |
| $W_2$ | 2 × 64 | second-layer weights | what the network has learned (part 2) |
| $y$ | 2 | output scores (no person, person) | the larger one is the answer |
| $t$ | 2 | target, one-hot (e.g. $[0,1]$ = person) | the correct answer |
| $D, H, K$ | 256, 64, 2 | input, hidden, output sizes | |
| $N_\text{params}$ | $DH + HK = 16{,}512$ | number of weights | size of the "brain" |

Error being minimised (the same for both learning rules):

$$L = \tfrac12 \lVert t - y \rVert^2$$

*In plain words:* how far the answer is from the correct one, squared so that big mistakes count more.

For MNIST the same structure is used with $D = 784$ (28 × 28 pixels) and $K = 10$ digits.

---

### 1.1 Where the correct answers (labels) come from

**In the experiments.** The correct answer $t$ for each photo comes from **COCO's human annotations**. In the closed-loop
tests, the label of each photo is assumed to be revealed right after the camera's prediction ("test-then-train"). This
is an **upper bound**: it shows how well PC and BP *can* adapt when the truth is available. The assumption is the same
for PC and BP, so their comparison is fair, but the absolute accuracy gains are optimistic.

**In a real city street there are no human labels.** Possible sources, from most to least practical:

| Source | How it works | Limits, e.g. in heavy smog |
|---|---|---|
| Cloud teacher (pseudo-labels) | A larger detector in the cloud labels uploaded frames; the camera learns from these labels ("cloud as teacher, camera as learner") | The teacher also degrades in smog; keep only high-confidence labels |
| Before/after tracking | Objects detected clearly before the smog are tracked through it; their labels carry over | Fails for objects that appear during the smog |
| Other sensors | Thermal/infrared cameras or radar see through smog; overlapping cameras cross-check | Extra hardware |
| Human in the loop | An operator confirms a few uncertain frames (active learning) | Slow, costly, few labels |
| Label-free adaptation | Adapt to the new image statistics without labels: the PC layer's free energy (reconstruction), entropy minimisation (TENT), normalisation statistics | Adapts the features, not the decision; can drift |

**When nothing can see through the smog,** the information is simply not in the image. Then the right action is to
detect it (high free energy), flag low confidence and **not learn**, to avoid learning from wrong labels. This is the
controller's "frozen" option.

**Decision (agreed with the supervisor, November 2026).** The thesis adopts a **cloud teacher**: a larger detector in
the cloud labels the frames the camera uploads, and the camera learns from these labels. The cost of this choice is
measured by repeating the closed loop with **imperfect labels**: teacher labels that are wrong a given fraction of the
time (more often under heavier damage), labels that arrive late, labels for only some photos, and the model's own
confident predictions. The accuracy lost against the oracle labels used so far is reported.

### 1.2 Result: accuracy lost with imperfect labels

Same closed loop as the person-task test (same head, stream, 8 damage scenarios × 5 seeds, T = 20, lr 0.01); only the
source of the labels changes. Accuracy is always measured against the **true** labels. Code:
[`scripts/label_noise_person.py`](../scripts/label_noise_person.py), numbers: `logs/label_noise/summary.txt`.

| Label source | PC | loss vs perfect | BP | loss vs perfect |
|---|---|---|---|---|
| No learning (frozen) | 0.778 | | 0.778 | |
| Perfect labels (assumed so far) | 0.810 | — | 0.812 | — |
| Good teacher (wrong 2 % clean → 10 % at severity 5) | 0.803 | −0.007 | 0.805 | −0.006 |
| Medium teacher (5 % → 25 %) | 0.784 | −0.026 | 0.787 | −0.025 |
| Poor teacher (10 % → 45 %) | 0.730 | −0.080 | 0.732 | −0.080 |
| 10 % wrong labels | 0.797 | −0.012 | 0.800 | −0.011 |
| 20 % wrong labels | 0.773 | −0.037 | 0.777 | −0.034 |
| 30 % wrong labels | 0.734 | −0.076 | 0.744 | −0.068 |
| 40 % wrong labels | 0.660 | −0.149 | 0.674 | −0.138 |
| Labels 5 steps late (40 photos) | 0.809 | −0.001 | 0.812 | 0.000 |
| Labels 25 steps late (200 photos) | 0.803 | −0.007 | 0.805 | −0.007 |
| Only 30 % of photos labelled | 0.798 | −0.011 | 0.798 | −0.014 |
| Only 10 % of photos labelled | 0.788 | −0.022 | 0.786 | −0.026 |
| No teacher: own confident predictions | 0.773 | −0.037 | 0.772 | −0.039 |

![Accuracy with imperfect labels](figures/label_noise.png)

**What this shows.**
- **A good teacher keeps almost all of the benefit** (loss < 1 point of the ≈ 3-point gain from learning). Learning
  stops paying off at about **20 % wrong labels**; above that it is worse than not learning at all.
- **Late labels hardly matter** (a delay of 200 photos costs < 1 point), so the teacher does not need to answer in
  real time. **Labelling only 10–30 % of photos** keeps two thirds or more of the benefit, which cuts upload and
  cloud cost.
- **Learning from its own predictions is worse than not learning** (0.773 vs 0.778): a teacher is needed.
- **PC and BP react the same way** to bad labels (BP slightly more robust at ≥ 30 % errors, ≈ 1 point), so the
  energy comparison of PC vs BP is unchanged.
- **Consequence for the controller:** when the teacher is likely to be wrong (very heavy damage), the right action is
  *frozen*, not learning.

**Limitation.** Teacher errors are simulated as random flips whose rate grows with damage. A real teacher's errors
are concentrated on hard photos, which may hurt more. The next step is to replace the simulated teacher by the
predictions of a real large detector (e.g. YOLOv8x) on the damaged photos.

## 2. The two ways to learn

### 2.1 Backpropagation (BP), run in the cloud

$$\delta_2 = y - t, \qquad \delta_1 = (W_2^\top \delta_2) \odot (1 - h^2)$$
$$W_2 \leftarrow W_2 - \alpha\, \delta_2 h^\top, \qquad W_1 \leftarrow W_1 - \alpha\, \delta_1 x^\top$$

| Symbol | Meaning | In plain words |
|---|---|---|
| $\delta_2$ | output error | how wrong the answer was |
| $\delta_1$ | error sent back to the hidden layer | blame passed backwards to each hidden unit |
| $\odot$ | element-by-element product | |
| $1-h^2$ | slope of $\tanh$ | how sensitive each hidden unit is |
| $\alpha$ | learning rate (`lr`, 0.01 or 0.03) | step size of each correction |

Updates are averaged over the $B = 8$ photos of one learning step. BP is exact but needs the error to travel
**backwards** through the network, which is why it is run on the cloud server in this design.

### 2.2 Predictive Coding (PC), run on the camera

PC first lets the hidden activity $x_1$ "settle" for $T$ small steps, then changes the weights using only **local**
errors (each layer only needs what is next to it):

$$\mu_1 = W_1 x, \quad x_1 \leftarrow \mu_1 \text{ (start)}$$
$$\text{repeat } T \text{ times:}\quad f = \tanh(x_1),\; e_2 = t - W_2 f,\; e_1 = x_1 - \mu_1,\;
x_1 \leftarrow x_1 + \eta\big(-e_1 + (1-f^2)\odot (W_2^\top e_2)\big)$$
$$W_2 \leftarrow W_2 + \alpha\, e_2 f^\top, \qquad W_1 \leftarrow W_1 + \alpha\, e_1 x^\top$$

| Symbol | Meaning | In plain words |
|---|---|---|
| $\mu_1$ | prediction of the hidden layer from the input | what the hidden layer "expects" |
| $x_1$ | hidden activity being adjusted | the hidden layer's current "belief" |
| $e_1$ | hidden prediction error | belief minus expectation |
| $e_2$ | output prediction error (output clamped to the target) | correct answer minus prediction |
| $T$ | number of relaxation steps (2, 5 or 20) | how long the network "thinks" before learning |
| $\eta$ | relaxation step size (0.1) | how fast the belief moves |

Free energy of the network (what the relaxation reduces):

$$F = \tfrac12 \lVert e_1 \rVert^2 + \tfrac12 \lVert e_2 \rVert^2$$

*In plain words:* PC is like a student who thinks about the problem for $T$ moments and then corrects only what is
"near" each mistake. It does not need a global backward pass, so it suits small devices. With enough thinking steps
its update almost equals BP's: on the person task the cosine between the PC update and the BP gradient was 0.999.

---

## 3. The controller (when to switch)

### 3.1 The surprise signal
Each step the controller computes a "surprise" value $s_t$ and averages it over the last $w = 5$ steps:

$$\bar s_t = \frac1w \sum_{i=0}^{w-1} s_{t-i}$$

* **Labelled signal** (MNIST, and `hybrid_lab` on the person task): $s_t = \tfrac12\lVert t-y\rVert^2$, averaged over the
  batch. It needs the correct answers, which a real camera does not have immediately.
* **Label-free signal** (`hybrid` on the person task): a small generative PC layer (256 → 64) tries to rebuild the
  features $x$ from a hidden code $z$:
  $$z \leftarrow z + \eta_z\big(W_g^\top (x - W_g z) - \lambda z\big)\ (5 \text{ steps}), \qquad s_t = \tfrac12 \lVert x - W_g z\rVert^2$$
  $W_g$ = the layer's weights, fitted on clean training photos; $\eta_z = 0.3$; $\lambda = 0.02$ (keeps $z$ small).
  If the photo looks unlike the clean training photos, it is rebuilt badly and $s_t$ rises.

### 3.2 The switching rule (hysteresis)
During the first `cal` calm steps (30 on the person task, 50 on MNIST) the controller measures the normal level of the
signal: mean $m$ and standard deviation $\sigma$. Then:

$$\text{PC} \rightarrow \text{BP if } \bar s_t > m + k_\uparrow \sigma, \qquad
\text{BP} \rightarrow \text{PC if } \bar s_t < m + k_\downarrow \sigma \text{ and at least } n_\text{hold} \text{ steps in BP}$$

with $k_\uparrow = 3$, $k_\downarrow = 1$, $n_\text{hold} = 10$.

*In plain words:* switch to the cloud when surprise is clearly above normal, and only come back when it is near
normal again and has stayed in cloud mode for a while. The two different thresholds stop the controller from
flipping back and forth (like a thermostat).

---

## 4. What the experiments count

Per photo:

| Quantity | Formula | Person task | Meaning |
|---|---|---|---|
| inference calculations | $DH + HK$ | 16,512 MAC | answering "person?" (all strategies) |
| extra PC calculations | $4TH + DH + HK$ | 21,632 MAC at $T=20$ | settling + local weight update |
| detector calculations | $2 \cdot 5 \cdot D \cdot 64$ | 163,840 MAC per photo examined | label-free signal (`hybrid` only) |
| bytes sent per photo (BP) | $2D + 1$ | 513 B | 256 features in 16-bit + 1-byte label |

Per BP learning step ($B = 8$ photos):

| Quantity | Formula | Person task |
|---|---|---|
| bytes up | $B(2D+1)$ | 4,104 B |
| bytes down (average) | $2N_\text{params} / 5$ | 6,605 B (weights returned every 5 BP steps) |
| bytes at each switch | $2N_\text{params}$ | 33,024 B (weights uploaded or synced) |

A **MAC** (multiply-accumulate) is one "multiply two numbers and add the result" operation, the basic unit of work
of a neural network. The YOLO backbone is the same for every strategy, so it is left out of the comparison.

---

## 4b. Computational complexity

This section answers: *how much work does each learning rule do, how does it grow, and what does the whole system
cost?* All counts are in multiply-accumulates (MACs), the unit of the energy formula in section 5.

### 4b.1 General results (any fully connected network)

Notation: layers of sizes $n_0, n_1, \dots, n_L$; $W = \sum_l n_l\,n_{l-1}$ weights; $T$ relaxation steps; $B$ examples per
mini-batch; $N$ examples; $E$ epochs.

| | Backpropagation (BP) | Predictive coding (PC) |
|---|---|---|
| Time per example | $\Theta(W)$: about $3W$ MACs (1 forward, 2 backward: propagate the error, form the gradient) | $O(T\cdot W)$: each relaxation step recomputes predictions and feeds errors back, $\approx 2W$ per step, plus one weight update $O(W)$ |
| Whole training run | $O(E\cdot N\cdot W)$ | $O(E\cdot N\cdot T\cdot W)$ |
| Activation memory | $O(B\sum_l n_l)$: all activations stored for the backward pass | $O(B\sum_l n_l)$: activities and errors, updated in place |
| Parameter memory | $O(W)$ weights $+ O(W)$ gradients | $O(W)$ weights |
| Sequential depth | $O(L)$: the backward pass goes layer by layer | $O(T)$: all layers update in parallel within a step |
| Locality | No: needs the transposed forward weights and a separate backward phase | Yes: each update uses only quantities next to that layer |

**Why BP is efficient.** Differentiating each of the $W$ weights separately (finite differences) costs one forward pass
per weight, $O(W^2)$ per example. BP reuses the intermediate error terms through the chain rule (reverse-mode automatic
differentiation), so the whole gradient costs a small constant times one forward pass (Baur–Strassen; Griewank).

**Why PC costs more in general.** PC reaches (approximately) the same gradient by letting the hidden activities settle
for $T$ steps. Under conditions such as small output error, the PC weight update approximates the BP gradient
(Whittington & Bogacz 2017; Song et al. 2020; Millidge et al. 2022). It pays for this locality with a factor of about
$T$ in work. $T$ typically has to be at least the depth $L$, so the error can travel from the output to the first layer.

### 4b.2 This thesis' network: exact counts

The learned head is small: $D = 256 \to H = 64 \to K = 2$, so $W = DH + HK = 16{,}512$, of which $W_1 = DH = 16{,}384$
(first layer) and $W_2 = HK = 128$ (second layer). The counts below come from running the **actual update code** with a
counting matrix product (`scripts/complexity.py`); every count equals its formula exactly.

| Operation, per photo | Formula | MACs |
|---|---|---|
| Inference (forward pass), every strategy | $W$ | 16,512 |
| BP: full step (forward + backward), run in the cloud | $2W + W_2$ | 33,152 |
| BP: backward pass only (beyond inference) | $W + W_2$ | 16,640 |
| PC: update on the camera, $T$ steps (beyond inference) | $W + W_2(2T+1)$ | 16,896 ($T$=1) · 17,920 ($T$=5) · **21,760 ($T$=20)** · 42,240 ($T$=100) |
| Label-free detector (generative PC layer, 5 steps), per photo examined | $5 \cdot 2 \cdot D \cdot 64$ | 163,840 |
| Controller (moving average of 5 values, two comparisons) | $O(w)$ | ≈ 10 |

**Why PC is only $W + W_2(2T+1)$ here, not $T\cdot W$.** The input $x$ is clamped, so the first layer's prediction
$\mu_1 = W_1 x$ is computed once (and is the same product as the inference pass). During relaxation only the hidden
activity changes, so each step only involves the small second layer: $2W_2 = 256$ MACs. The relaxation therefore adds
just $256\,T$ MACs, about 1.5 % of $W$ per step. In a deeper network where every hidden layer relaxes, the general
$O(T\cdot W)$ applies (figure, middle panel).

![Computational complexity](figures/complexity.png)

**How to read this figure.** *Left:* MACs per photo against the number of relaxation steps $T$ for this head; blue is a PC
update, orange the BP backward pass, dashed grey inference. *Middle:* the same for a general deep network (6 layers of
256 × 256, every layer relaxing), in millions of MACs: PC grows as $T\cdot W$, BP stays at $\approx 3W$. *Right:* measured
time of one update (batch of 8) on the development machine, in milliseconds, to show the shape; it is not a Raspberry Pi
measurement.

### 4b.3 What this means for the comparison

* **PC on the camera vs BP on the camera (RQ2, on-device part).** Counted arithmetic favours BP: the PC update is
  1.00–2.54 times the BP backward pass for $T$ = 0–100 (1.31 times at $T$ = 20). In wall-clock time the gap is larger,
  because each relaxation step is a separate small operation: at $T$ = 20 a PC update took 0.26 ms against 0.05 ms for a
  full BP step on the development machine (about 5×). So **if BP can run on the camera, PC is not cheaper there**. Its
  advantages are locality (no weight transport, no separate backward phase, no stored computational graph), which
  matters for neuromorphic and analog hardware rather than for a CPU.
* **PC on the camera vs BP in the cloud (RQ2, what this thesis models).** Here the comparison is calculations against
  communication, and PC wins clearly (section 6). Measured on the Raspberry Pi 5, a PC step costs 3.6 mJ, against 70 mJ
  for a cloud step in the best case for the cloud and about 560 mJ as built (section 8).
* **Implementation note.** The energy model counts the PC step as $W + 2W_2T$ (21,632 MACs at $T$ = 20), assuming $\mu_1$
  is reused from the inference pass. The exact count with reuse is 21,760 (one extra 128-MAC product), so $\rho^*$
  becomes 16.3 instead of 16.2. The current code recomputes $\mu_1$ (38,144 MACs at $T$ = 20); without reuse, $\rho^*$
  would be about 28.5. The measured links of the Raspberry Pi 5 (ρ ≈ 56–59, section 8) are above both, so the
  conclusions do not change, but the margin without reuse is only about 2×. Reusing $\mu_1$ is a one-line optimisation.

### 4b.4 Whole system: complexity per learning step ($B$ photos)

| Part | Where | Computation | Communication | Time |
|---|---|---|---|---|
| Backbone (YOLOv8n) | camera | ≈ 8.7 GFLOPs per 640×640 image (Ultralytics); identical for all strategies, so it cancels | – | per frame |
| Inference head | camera | $B\cdot W$ | – | negligible |
| Controller | camera | $O(w)$; label-free detector $+\,B_\text{det}\cdot 163{,}840$ | – | negligible |
| PC update | camera | $B\,(W + W_2(2T+1))$ — in general $O(B\cdot T\cdot W)$ | 0 | $O(T)$ steps |
| BP update | cloud | $B\,(2W + W_2)$, i.e. $O(B\cdot W)$ | up: $B(2D+1)$ bytes $= O(B\cdot D)$; down: $2W$ bytes per sync, $O(W/s)$ | $\text{RTT} + 8N_\text{byte}/\text{bandwidth} + B\,t_\text{server}$ |
| Batching $k$ steps per message | both | unchanged per photo | weights back once per message: $O(kBD + W)$ per message | $\text{RTT}$ paid once per $k$ steps; adaptation delayed by $O(kB/\text{fps})$ |
| Whole stream of $S$ steps | both | PC: $O(S\cdot B\cdot(W + T\,W_2))$; BP: $O(S\cdot B\cdot W)$ | BP: $O(S\cdot B\cdot D + S\cdot W/s)$ bytes | BP: $O(S\cdot\text{RTT})$ unbatched |

**In words.** On the camera, the cost of learning grows with the number of weights (and, for PC, with the thinking
steps T). For the cloud, the camera's cost grows with the *size of what is sent* (features per photo, weights per sync)
and with the *number of round trips*; the computation moves to the server, but the communication and the waiting take
its place. This is why the energy model (sections 5–6) prices calculations and bytes separately.

### 4b.5 References for this section
* A. Griewank, A. Walther. *Evaluating Derivatives: Principles and Techniques of Algorithmic Differentiation*, 2nd ed., SIAM, 2008 (cost of reverse mode; Baur–Strassen theorem).
* J. C. R. Whittington, R. Bogacz. "An approximation of the error backpropagation algorithm in a predictive coding network with local Hebbian synaptic plasticity." *Neural Computation* 29(5), 2017.
* Y. Song, T. Lukasiewicz, Z. Xu, R. Bogacz. "Can the brain do backpropagation? Exact implementation of backpropagation in predictive coding networks." *NeurIPS*, 2020.
* B. Millidge, A. Tschantz, C. L. Buckley. "Predictive coding approximates backprop along arbitrary computation graphs." *Neural Computation* 34(6), 2022.
* Ultralytics YOLOv8 model table (YOLOv8n: 3.2 M parameters, 8.7 GFLOPs at 640).

Check each reference against the original before citing it in the thesis.

---

## 5. Camera-only energy and the cost ratio ρ

### 5.0 Why the energy formula has this form (the rationale)

**Starting point: energy = power × time.** A device that does some extra work for a while uses
$E = \int P(t)\,dt$ joules on top of its idle consumption. Measuring that directly needs a power meter, which we will use
on the Raspberry Pi. Before that, we need a model that (a) can be computed from what the experiment does, (b) is the
same for every strategy, and (c) separates what we *know exactly* from what we must *measure*.

**Step 1: split the work into the two things a learning step does.** A step either *computes* (PC on the camera) or
*communicates* (send data to the cloud, receive weights back). So the extra energy of a step is

$$E_\text{step} = \underbrace{E_\text{compute}}_{\text{doing arithmetic}} + \underbrace{E_\text{communicate}}_{\text{moving data}}$$

**Step 2: count each kind of work in its natural unit.**
* *Computing.* Almost all the arithmetic of a neural network is multiply-accumulates (MACs): "multiply two numbers and
  add to a running sum". Matrix-vector products, which make up both PC and BP, are nothing but MACs. The number of MACs
  can be counted *exactly* from the code (section 4), and it does not depend on the machine.
* *Communicating.* The radio's energy grows with the amount of data it has to send or receive, so the natural unit is
  the byte. The number of bytes is also counted exactly (section 4).

**Step 3: give each unit a price.** If one MAC costs $e_\text{mac}$ joules and one byte costs $e_\text{byte}$ joules, then
to first order

$$E = N_\text{mac}\,e_\text{mac} + N_\text{byte}\,e_\text{byte}.$$

This is the standard first-order energy model in edge computing and hardware design: energy is the sum, over every
kind of operation, of *how many* times it happens times *how much* each one costs. The hardware literature (e.g.
Horowitz, ISSCC 2014) reports energy per arithmetic operation and per byte moved in exactly this way, and shows that
moving data usually costs far more than computing on it.

**Step 4: why the ratio ρ, and why it is useful.** We do not yet know $e_\text{mac}$ and $e_\text{byte}$ for our
hardware. Dividing the formula by $e_\text{mac}$ gives the energy in "calculation-equivalents":

$$\frac{E}{e_\text{mac}} = N_\text{mac} + \rho\,N_\text{byte}, \qquad \rho = \frac{e_\text{byte}}{e_\text{mac}}.$$

The *ranking* of the strategies (which one uses less energy) now depends on **one number only, ρ**, not on two unknown
prices. That is why the experiments sweep ρ from 1 to 100,000 instead of guessing joules: the result holds for *any*
hardware, and the Raspberry Pi measurement only has to tell us where on that axis the real camera sits.
Comparing a PC step with a BP step, the strategies cost the same when
$\Delta N_\text{mac}\,e_\text{mac} = \Delta N_\text{byte}\,e_\text{byte}$, i.e. at

$$\rho^* = \frac{\Delta N_\text{mac}}{\Delta N_\text{byte}} = \frac{\text{extra calculations of a PC step}}{\text{extra bytes of a BP step}}.$$

**Step 5: what the simple formula leaves out, and how section 6 adds it.**
* *Idle power* is left out on purpose: the camera is on in every strategy, so it cancels in a comparison.
* *Time-based costs*: a radio stays on while it waits for the answer, and the cloud CPU draws power while it works.
  These are power × time terms, added in section 6 as $P_\text{wait}\,t_\text{round}$ and
  $P_\text{cpu}\,t_\text{server}\,\text{PUE}$.
* *Costs outside the camera*: the internet's routers ($N_\text{byte}\,e_\text{net}$) and the data centre's cooling (PUE).
* *Non-linear effects*: small transfers cost more per byte than big ones (a fixed start-up cost per message). This is
  why sending in batches changes the price per byte (section 6.4).

**Assumptions to state in the thesis.** (1) Energy is linear in the counted work; (2) the price per MAC and per byte is
constant for a given device and link; (3) the backbone (YOLO) costs the same in every strategy and cancels; (4) only the
energy *caused by learning* is counted, not the idle baseline.


$$E_\text{edge} = N_\text{mac}\, e_\text{mac} + N_\text{byte}\, e_\text{byte}$$

| Symbol | Unit | Meaning |
|---|---|---|
| $N_\text{mac}$ | – | calculations on the camera (counted) |
| $e_\text{mac}$ | J | energy of one calculation (to be measured; 1 nJ is used only for scale) |
| $N_\text{byte}$ | – | bytes sent + received by the camera (counted) |
| $e_\text{byte}$ | J | energy to send or receive one byte (to be measured) |

$$\rho = \frac{e_\text{byte}}{e_\text{mac}}$$

**ρ is the price of moving one byte, measured in calculations.** $\rho = 100$ means: sending one byte costs the camera as
much energy as doing 100 calculations.

### 5.1 The break-even point ρ* (why "16")
One PC step costs $B(4TH + DH + HK) = 173{,}056$ MAC. One BP step costs the camera $10{,}709$ bytes. Both cost the same when

$$173{,}056\; e_\text{mac} = 10{,}709\; e_\text{byte} \;\Rightarrow\; \rho^* = \frac{173{,}056}{10{,}709} \approx 16$$

* $\rho < 16$: moving data is cheap → **cloud BP is cheaper for the camera**.
* $\rho > 16$: moving data is expensive → **local PC is cheaper for the camera**.

With $T = 5$ the PC step is cheaper (142,336 MAC), so $\rho^* \approx 13$. On MNIST (bigger photos and network) $\rho^* \approx 45$–$56$.

### 5.2 Why "100"
$\rho = 100$ is **not a measurement**. It is an example of a link where sending is expensive, well above the break-even.
There a cloud step costs the camera $10{,}709 \times 100 \approx 1.07$ million MAC-equivalents, about **6 times** a PC step.

### 5.3 Where real links sit
**Measured on the Raspberry Pi 5** (section 8), the effective ρ of the camera, waiting and HTTP/JSON work included, is
about **56 on Ethernet and 59 on Wi-Fi**: above the break-even of 16, but by a factor of 3.5, not of 100 or more. With
$e_\text{mac} = 1$ nJ, published Wi-Fi values had given about 1,800 (bulk) and 49,000 (small transfers); at the
measured price per calculation they give 86 and 2,349, still above what the Pi shows.

![Energy vs rho](figures/energy_vs_rho_person.png)

**How to read this figure.** *x-axis:* ρ, the price of one byte in calculations (log scale: each grid line is ×10).
*y-axis:* camera energy for the whole 250-step stream (2,000 photos), in millijoules, log scale, assuming one
calculation costs 1 nJ. *Lines:* one per strategy. The flat lines (frozen, always-PC) do not send data, so ρ does not
affect them. Always-BP grows with ρ because it sends the most. The dashed line is the break-even ρ* ≈ 16, where
always-PC and always-BP cross. The orange vertical lines show where published Wi-Fi values place a camera; the black dash-dotted line is the
measured Raspberry Pi 5 on Wi-Fi.

---

## 6. Whole-system energy (camera + internet + cloud)

For each cloud (BP) learning step:

$$E_\text{BP step} = \underbrace{N_\text{byte} e_\text{byte}}_{\text{camera radio}}
+ \underbrace{P_\text{wait}\, t_\text{round}}_{\text{camera waiting}}
+ \underbrace{N_\text{byte} e_\text{net}}_{\text{internet}}
+ \underbrace{(P_\text{max} - P_\text{min})\, n_\text{vCPU}\, t_\text{server}\, \text{PUE}}_{\text{cloud CPU}}$$

$$t_\text{round} = \text{RTT} + \frac{8 N_\text{byte}}{\text{bandwidth}} + t_\text{server}$$

and for each local (PC) learning step:

$$E_\text{PC step} = N_\text{mac,PC}\; e_\text{mac}$$

| Symbol | Value used | Source | In plain words |
|---|---|---|---|
| $e_\text{mac}$ | **20.9 nJ** (20.7–21.1) | **measured**, Raspberry Pi 5 (section 8); earlier assumption 1 nJ from Raspberry Pi 4 power [1] | price of one calculation |
| camera cost of a cloud step, as built | **129 mJ** Ethernet, **136 mJ** Wi-Fi | **measured**, Raspberry Pi 5 (section 8); 1.16 and 1.23 µJ per byte, waiting included | what one cloud step costs the camera |
| $e_\text{byte}$ Wi-Fi, small transfers | 48 µJ/B (6 µJ/bit) | Huang et al. 2012 [2], 10 KB transfers | price of one byte over Wi-Fi when messages are small |
| $e_\text{byte}$ Wi-Fi, bulk | 0.8 µJ/B (0.1 µJ/bit) | Huang et al. 2012 [2], 10 MB transfers | same, for big files |
| $e_\text{byte}$ Ethernet | 0 | best case for the cloud; to be measured | cable assumed free |
| $P_\text{wait}$ Wi-Fi | 0.12 W | Huang et al. 2012 [2], Wi-Fi "tail" power | radio stays awake after sending |
| $P_\text{wait}$ Ethernet | 0 | best case; to be measured | |
| RTT | 78.2 ms (Azure, from the Pi), 8.9 ms (local) | **measured**: Pi 30 requests; laptop 24,000 requests (78.6 ms) | time for a message to go and come back |
| bandwidth | 41.95 Mbit/s each way | **measured** from the Pi (93.5 up, 42.0 down; slower used) | internet speed |
| $t_\text{server}$ | $8 \times 1.10$ ms | **measured** per request on the Azure VM | cloud computing time per step |
| $e_\text{net}$ | 3.6 µJ/B (0.001 kWh/GB); high 216 µJ/B (0.06 kWh/GB) | Cloud Carbon Footprint [3]; Aslan et al. 2018 [4] | routers and cables in between |
| $P_\text{min}, P_\text{max}$ | 0.78 W, 3.76 W per vCPU | Cloud Carbon Footprint, Azure averages [3] | cloud CPU power idle / busy |
| $n_\text{vCPU}$ | 1 | Standard_DS1_v2: 1 vCPU, 3.5 GiB [5] | size of your VM |
| memory power | 0.392 W/GB × 3.76 GB | Cloud Carbon Footprint [3] | always on, counted in the fixed cost |
| PUE | 1.185 | Cloud Carbon Footprint, Azure [3] | data-centre overhead (cooling, power supply) |

**Incremental vs fixed energy.** The camera and the VM are switched on anyway. The model counts only the energy
*caused by learning* (busy minus idle). The VM's always-on part is reported separately:

$$P_\text{VM,fixed} = (P_\text{min} n_\text{vCPU} + 0.392 \cdot 3.76)\,\text{PUE} = 2.67 \text{ W} \;=\; 231 \text{ kJ per day}$$

### 6.1 Results per learning step (person task, T = 20)

| Connection | bytes | $t_\text{round}$ | camera radio | camera waiting | internet | cloud CPU | **camera total** | **system total** |
|---|---|---|---|---|---|---|---|---|
| Ethernet, binary (best case for cloud) | 10,709 | 89 ms | 0 | 0 | 38.6 | 31.1 | **0** | **69.6** |
| Wi-Fi bulk rate, binary | 10,709 | 89 ms | 8.6 | 10.7 | 38.6 | 31.1 | **19.3** | **88.9** |
| Wi-Fi small transfers, binary | 10,709 | 89 ms | 514 | 10.7 | 38.6 | 31.1 | **525** | **594** |
| Wi-Fi small transfers, JSON (as built) | 110,783 | 108 ms | 5,318 | 13.0 | 399 | 31.1 | **5,331** | **5,760** |
| **Ethernet, JSON (measured, Pi 5)** | 110,783 | 307 ms\* | 129 (all included) | – | 399 | 31.1 | **129** | **559** |
| **Wi-Fi, JSON (measured, Pi 5)** | 110,783 | 319 ms\* | 136 (all included) | – | 399 | 31.1 | **136** | **566** |
| **Local PC step (any connection, measured, Pi 5)** | 0 | 0 | – | – | – | – | **3.61** | **3.61** |

\* measured duration of one step as built: 8 separate requests, one after another. The model's $t_\text{round}$
assumes one message per step. For the measured rows the camera's energy is the measured total above idle, so radio,
waiting and HTTP/JSON work are not split.

All energies in mJ. With the high internet estimate (0.06 kWh/GB) the internet part alone is 2,313 mJ per binary step.

![Energy per step](figures/energy_per_step.png)

**How to read this figure.** *x-axis:* six ways the camera can be connected; the two on the right are measured on the
Pi 5, the four on the left use published values. *y-axis:* energy of one learning step of 8 photos, in millijoules,
**log scale** (each grid line is ×10). Blue = local PC (measured), with an error bar for the range over 6 runs. Light orange = what the cloud step costs the camera. Dark orange = what it costs the whole
system.

![Where the energy goes](figures/energy_breakdown_bp.png)

**How to read this figure.** Each bar is one cloud learning step, split into its parts. Bar length is the share of the
total in percent; the total in millijoules is written at the right.

### 6.2 Internet speed

![Energy vs bandwidth](figures/energy_vs_bandwidth.png)

**How to read this figure.** *Left:* time until the cloud's answer is back (ms, log scale) against internet speed (Mbit/s,
log scale). The black line is one video frame at 30 fps (33 ms). *Right:* whole-system energy per learning step (mJ,
log scale) against internet speed; blue is local PC, which does not depend on the internet.

* Below about 10 Mbit/s the transfer time dominates. Above it, the distance to the server (RTT) dominates: with
  Azure the round trip never drops below about 88 ms, more than two video frames. A nearby server gets under 33 ms
  only above about 5 Mbit/s (binary) or 50 Mbit/s (JSON).
* Above about 1 Mbit/s, faster internet barely changes the energy, because most of the cost is per byte and per
  CPU-second, not per second of waiting. Below it, waiting starts to matter (at 0.1 Mbit/s the Wi-Fi bulk step doubles).

### 6.3 Whole stream (250 steps, mean of 8 damage scenarios × 5 seeds), whole-system energy in joules

| Strategy | accuracy during damage | cloud steps | Ethernet, binary | Wi-Fi bulk, binary | Wi-Fi small, binary | Wi-Fi small, JSON | Ethernet, JSON (measured) | Wi-Fi, JSON (measured) |
|---|---|---|---|---|---|---|---|---|
| frozen | 0.778 | 0 | 0.69 | 0.69 | 0.69 | 0.69 | 0.69 | 0.69 |
| always PC | 0.810 | 0 | **1.59** | **1.59** | **1.59** | **1.59** | **1.59** | **1.59** |
| always BP | 0.810 | 250 | 18.2 | 23.1 | 151 | 1,458 | 142 | 144 |
| hybrid (label-free) | 0.810 | 28 | 10.6 | 11.2 | 29.6 | 218 | 28.4 | 28.7 |
| hybrid (labelled) | 0.811 | 61 | 5.99 | 7.24 | 43.0 | 408 | 40.6 | 41.0 |
| oracle | 0.810 | 100 | 8.67 | 10.7 | 67.5 | 648 | 63.6 | 64.4 |

Calculations are priced at the measured 20.9 nJ per MAC (section 8), for inference and the label-free detector too.
At that price the label-free detector (163,840 MACs per photo examined) is no longer negligible. Where bytes are cheap
(Ethernet binary, Wi-Fi bulk) it costs more than the cloud steps it saves, and the labelled hybrid is cheaper
(6.0 vs 10.6 J on Ethernet binary). On the measured links and on small Wi-Fi transfers the label-free hybrid is still
cheaper (28.4 vs 40.6 J on measured Ethernet), because it calls the cloud less than half as often.

### 6.4 Frame by frame vs in batches

"Frame by frame" here means the camera contacts the cloud after **every** learning step (8 photos). "In batches" means
it saves up many steps and sends them in **one** message. Model: `scripts/batching_model.py` (same parameters as above,
Wi-Fi, Azure).

| Photos per message | Camera energy per step | Whole-system energy per step | × local PC | Improved model back after |
|---|---|---|---|---|
| 8 (every step) | 830 mJ | 995 mJ | ≈ 276× | 0.4 s |
| 40 | 193 mJ | 263 mJ | ≈ 73× | 1.5 s |
| 200 | 57 mJ | 108 mJ | ≈ 30× | 7 s |
| 1,000 | 21 mJ | 68 mJ | ≈ 19× | 35 s |
| 10,000 | 6 mJ | 52 mJ | ≈ 14× | ≈ 6 min |
| **local PC (measured)** | **3.6 mJ** | **3.6 mJ** | 1× | **next frame (33 ms)** |

Price per calculation, RTT and bandwidth are the Pi measurements; the camera's Wi-Fi cost per byte is still the
published size-dependent curve (Huang et al. 2012), which section 8 shows overstates the Pi's cost about 40-fold for
small messages, so the first rows are pessimistic for the cloud.

![Frame by frame vs batches](figures/energy_batching.png)

**How to read this figure.** *Left:* energy of one learning step (mJ, log scale) against how many photos are sent per
message (log scale). *Right:* time until the improved model is back on the camera (seconds, log scale).

**Why batching saves energy.** Each message has a fixed start-up cost: the radio wakes up, the connection is set up, and
the camera waits one round trip. Frame by frame pays this for every step; a batch pays it once for many steps, and big
transfers cost less per byte (Wi-Fi: about 6 µJ/bit for 10 KB, 0.1 µJ/bit for 10 MB). The updated weights also come
back once per message instead of once per step.

**Why batching is not enough.** What is left after batching is the internet and the cloud computer, which still have to
handle every photo. Even with 10,000 photos per message the cloud route costs about **14 times** more than learning
locally. And the help arrives **late**: the camera keeps making the same mistakes while it collects photos and waits.

**Where batching makes sense.** For slow, deep re-training that does not need to be immediate: collect difficult photos
during the day, send them overnight in one big batch, over a cable. Quick adaptation stays local (PC).

### 6.5 A whole city: many slow edge devices vs one central cloud

How do the costs scale with the number of cameras? Model (`scripts/fleet_model.py`), one simulated day in 1-minute slots:

* **Damage is random and uneven.** Each camera has its own damage probability per minute, drawn from a
  Beta(1.5, 13.5) distribution (mean 10 %, some cameras much worse). On top, **one city-wide smog episode** of 3 hours
  degrades 70 % of the cameras at the same time. A degraded camera learns once per second (8 photos per step).
* **Edge:** each camera learns on its own ARM CPU, priced with the Raspberry Pi 5 measurements: 20.7 nJ per MAC for PC
  and 8.0 nJ per MAC for BP (from the measured 3.61 and 1.07 mJ per step). Camera communication: 1.23 µJ per byte
  (measured, Wi-Fi, waiting included).
* **Cloud:** a share of a high-end GPU server. NVIDIA A100: 312 TFLOP/s (FP16) at 400 W, i.e. 2.6 pJ/MAC at peak;
  assumed 20 % utilisation for small online updates, 13 pJ/MAC. Three ways to pay for it: a **rented share** (pay only
  for use: communication + request handling + GPU work), **own servers autoscaled** (on only when needed, 250 W idle
  each), or **own servers sized for the peak** (on all day).

![City-scale model](figures/fleet_scaling.png)

**How to read this figure.** *Left:* share of 1,000 cameras that need to learn, over one day (%); the jump is the smog
episode. *Middle:* energy per camera per day (J, log scale) against the number of cameras (log scale), for this thesis'
head. *Right:* the same for 1,000 cameras against the size of the learned part (weights, log scale), when every layer
relaxes and the cloud sends weights back only every 10 minutes.

Results, this thesis' head (16,512 weights), energy **per camera per day**:

| Cameras | Edge PC | Edge BP | Cloud, rented share | Cloud, own servers, autoscaled | Cloud, own servers, sized for peak |
|---|---|---|---|---|---|
| 1 | 60 J | 18 J | 1.4 kJ | 4.9 MJ | 25.6 MJ |
| 100 | 55 J | 16 J | 1.3 kJ | 257 kJ | 257 kJ |
| 1,000 | 56 J | 17 J | 1.3 kJ | 26 kJ | 26 kJ |
| 10,000 | 56 J | 17 J | 1.3 kJ | 7.1 kJ | 21 kJ (8 servers for the smog peak) |

**What this shows.**
1. **Edge cost per camera is flat:** each camera pays only for its own learning, whatever the city size.
2. **Own cloud servers get cheaper per camera as the city grows** (idle power shared by more cameras), but stay far
   above the edge. **Correlated smog sets the peak:** at 10,000 cameras, 8 servers are needed for 3 hours and sit idle
   the rest of the day unless autoscaled.
3. **A rented cloud share is the best cloud option (~1.3 kJ),** but it still pays for communication on every step,
   about 23 times edge PC and 78 times edge BP for this head.
4. **The central cloud wins for larger learned models, and much earlier than estimated before the measurement.** If
   every layer relaxes, PC's work grows with T × W; at the measured 20.7 nJ per MAC a shared cloud (weights back every
   10 minutes) becomes cheaper than PC on the camera above about **7,500 learned weights** (estimate with 1 nJ:
   180,000). BP on the camera stays cheaper up to about **420,000** (before: 56 million). The thesis' head stays on the
   edge side because only its small second layer relaxes (21,760 MACs per photo, not 41 × 16,512).

**Limits.** GPU utilisation, server idle power, capacity and the damage statistics are assumptions (listed with sources
in the script). The edge price per MAC is measured for this head in Python; larger layers use the CPU more efficiently,
so for large models the edge cost is overstated and the crossovers are pessimistic for the edge. Labels for cloud learning are assumed available (section 1.1).

---

## 7. What this means

> **Main conclusion.** For a camera that must adapt to changing scenes, **learning locally with Predictive Coding
> should be the default.** It is as accurate as cloud Backpropagation on the tasks studied. Measured on a Raspberry
> Pi 5, a local PC step costs **3.6 mJ**; a cloud step costs the Pi alone **129–136 mJ** (35–38×) and the whole system
> about **560 mJ** as built (about 155×), and **70 mJ** even in the best case for the cloud (Ethernet, binary, free for
> the camera: 19×). It also needs no round trip. The cloud should be called **only when local learning loses
> accuracy**, and then preferably **in batches**.
> In one rule: *choose PC whenever ρ > ρ\* (≈ 16) and its accuracy is acceptable; use BP otherwise.* The measured ρ of
> the Pi on Wi-Fi is about **59**: above the break-even, but far below the 1,800–49,000 that published values gave.

1. **Break-even.** For the camera alone, local PC is cheaper whenever sending one byte costs more than about 16
   calculations (ρ > 16). Measured on the Pi 5: ρ ≈ 56 on Ethernet and 59 on Wi-Fi. Published smartphone Wi-Fi values
   (ρ ≈ 86–2,349 at the measured price per calculation) overstate the Pi's cost of a byte.
2. **Whole system.** Even in the best case for the cloud (Ethernet, binary, free for the camera), one cloud step costs
   the internet and the data centre about 70 mJ, against 3.6 mJ for a local PC step: about **19 times** more. The
   threshold set before the measurement (a PC step must cost less than ~70 mJ) passes by a factor of 19.
3. **Time.** A cloud step takes 307 ms (Ethernet) to 319 ms (Wi-Fi) as built, and the round trip alone 78 ms: more
   than two video frames. Cloud learning cannot run in the per-frame loop, whatever the internet speed.
4. **Data format.** The implemented server receives JSON text, about 10× larger than binary. Switching to binary
   divides the bytes, and the internet's share, by about 10.
5. **Fixed cost.** The VM draws about 2.67 W even when idle (231 kJ per day). All the learning in one full always-BP
   stream costs 18 J over Ethernet. Unless the VM is shared by many cameras or switched off between uses, its idle
   power is the largest energy cost of the cloud route.
6. **On the camera itself, BP is cheaper than PC.** On-device BP costs 1.07 mJ per step against 3.6 mJ for PC (3.4×) and
   is 5× faster. PC's advantage on a CPU is locality, not energy (section 4b.3).
7. **Consequence for the thesis.** On this task PC is as accurate as BP and much cheaper than the cloud. A switch to the
   cloud is justified **by accuracy, not energy**: when local PC loses accuracy (short thinking time T, or a much
   harder task), the hybrid gives BP-level accuracy using the cloud only part of the time (≈ 45 % of the steps on
   MNIST with T = 2 or 5).

### Limitations of this model
* The Pi measures the energy **above idle** of the whole board (CPU, memory, network), at the USB input. One price per
  MAC is fitted to the PC step and applied to all calculations, including inference and the detector.
* The measured cloud step is the client **as built** (8 JSON requests per step). Its cost per byte bundles radio,
  waiting and HTTP/JSON work; it is not a pure radio cost.
* The internet values are **average** energy per GB [3, 4]; the true extra energy of a few more bytes on a network that is
  on anyway is smaller. Both are shown.
* The server time (1.10 ms per photo) is mostly Python and web overhead, not arithmetic. A batched binary server would be faster.

---

## 8. Raspberry Pi 5 measurements (20 December 2026)

**Setup.** Raspberry Pi 5 with active cooler, Raspberry Pi OS Lite (64-bit), Python 3.13, numpy 2.5. Power measured at
the Pi's USB-C input with a FNIRSI FNB58 meter (about 8 readings per second), logged on a separate PC. CPU governor
`performance`, fan fixed at a constant speed (`dtparam=fan_temp0=20000`), no HDMI, keyboard or mouse. Clean power:
4.99 V at the Pi, `vcgencmd get_throttled` = `0x0` after every run.

**Procedure.** `scripts/pi_energy_phases.py` runs fixed phases and logs when each starts: idle 180 s, PC steps 120 s,
rest 120 s, on-device BP steps 120 s, rest 120 s, cloud BP steps 120 s (8 JSON requests per step to the Azure server),
rest 30 s. `scripts/meter_to_energy.py` aligns the meter recording with the phases and computes, for each phase, the
mean power minus idle, times the phase length, divided by the number of steps. 3 runs on Ethernet, 3 on Wi-Fi; the
rest phases stayed within 0.07 W of idle.

| Learning step (8 photos, T = 20) | Network | Time per step | Extra power | Energy above idle, median (range) |
|---|---|---|---|---|
| PC on the Pi | Ethernet | 2.72 ms | 1.33 W | **3.65 mJ** (3.61–3.65) |
| PC on the Pi | Wi-Fi | 2.72 ms | 1.32 W | **3.58 mJ** (3.57–3.61) |
| BP on the Pi | Ethernet | 0.54 ms | 1.99 W | **1.07 mJ** (1.05–1.08) |
| BP on the Pi | Wi-Fi | 0.53 ms | 1.98 W | **1.06 mJ** (1.05–1.07) |
| BP via Azure | Ethernet | 307 ms | 0.42 W | **129 mJ** (129–135) |
| BP via Azure | Wi-Fi | 319 ms | 0.42 W | **136 mJ** (130–139) |

Idle power: 3.63–3.65 W on Ethernet, 3.53–3.54 W on Wi-Fi. Round trip Pi → Azure (West Europe): 78.2 ms median,
80.6 ms p95. Bandwidth (speedtest-cli): 93.5 Mbit/s up, 42.0 Mbit/s down.

**What replaced what in `PARAMS`.**

| Value | Before | Measured |
|---|---|---|
| $e_\text{mac}$ | 1 nJ (0.37–3.7), Raspberry Pi 4 load power | **20.9 nJ** = 3.61 mJ / 173,056 MACs (Python overhead included) |
| camera cost of a cloud step, Ethernet | 0 (best case) | **129 mJ** (1.16 µJ per byte as built) |
| camera cost of a cloud step, Wi-Fi | 48 µJ per byte (smartphone, 2012) | **136 mJ** (1.23 µJ per byte as built) |
| RTT to Azure | 78.6 ms (laptop) | **78.2 ms** (Pi) |
| bandwidth | 20 Mbit/s | **41.95 Mbit/s** (slower direction) |

**Pilot runs (19 December) are not used.** The cable between meter and Pi dropped 0.74 V (4.39 V at the Pi), which put
the Pi in under-voltage; the fan also switched on and off during runs. Both were fixed before the runs above.

**Not yet measured.** Energy per byte of a large bulk transfer, and the radio's waiting power separately from the
HTTP/JSON work.

---

## References
1. Pi Dramble, "Power consumption benchmarks" (Raspberry Pi 4 B: 2.7 W idle, 6.4 W with `stress --cpu 4`). https://pidramble.com/node/27
2. J. Huang, F. Qian, A. Gerber, Z. M. Mao, S. Sen, O. Spatscheck. "A close examination of performance and power characteristics of 4G LTE networks." *MobiSys 2012*. (Wi-Fi: 6 µJ/bit for 10 KB, 0.1 µJ/bit for 10 MB; Wi-Fi tail 120 mW.)
3. Cloud Carbon Footprint, "Methodology" (Azure min/max watts per vCPU 0.78/3.76 W; PUE 1.185; networking 0.001 kWh/GB; memory 0.000392 kWh/GB-h). https://www.cloudcarbonfootprint.org/docs/methodology/
4. J. Aslan, K. Mayers, J. G. Koomey, C. France. "Electricity intensity of Internet data transmission: untangling the estimates." *Journal of Industrial Ecology* 22(4):785–798, 2018. doi:10.1111/jiec.12630 (0.06 kWh/GB for 2015, halving about every 2 years.)
5. Microsoft Learn, "DSv2-series" (Standard_DS1_v2: 1 vCPU, 3.5 GiB). https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/general-purpose/dsv2-series
6. M. Horowitz. "1.1 Computing's energy problem (and what we can do about it)." *IEEE International Solid-State Circuits Conference (ISSCC)*, 2014. (Energy per operation and per memory/data access.)

7. NVIDIA, "A100 Tensor Core GPU" product page and datasheet (312 TFLOPS FP16 Tensor Core; 400 W TDP, SXM). https://www.nvidia.com/en-us/data-center/a100/
8. J. Geerling, "Answering some questions about the Raspberry Pi 5", 2023 (idle 1.8 W at the wall). https://www.jeffgeerling.com/blog/2023/answering-some-questions-about-raspberry-pi-5/

Check each reference against the original before citing it in the thesis.
