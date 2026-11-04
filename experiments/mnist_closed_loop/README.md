# MNIST closed-loop feasibility test (PC / BP / hybrid)

Run: `python mnist_closed_loop.py --data <folder with MNIST idx files> --seeds 5 [--T 20] [--lr 0.01] --out results`
Needs only numpy, scipy, matplotlib (no PyTorch). Takes about 40 s for 5 seeds.

## What it does
- One shared network 784-64-10 (tanh, no bias), pretrained offline with BP on clean data (~89% clean test accuracy).
- Deployed on a stream of 800 batches (48 images) with three drift episodes: Gaussian noise (steps 100-199), 50% pixel masking (300-399), 40-degree rotation (500-599).
- Strategies: frozen (no adaptation), always-PC (local), always-BP (cloud), hybrid (windowed free energy + hysteresis), oracle (BP exactly during episodes).
- Accuracy is prequential (predict, then learn from the revealed label). Labels are assumed available.
- Free-energy signal: F0 = 0.5*||t - y||^2 at the feed-forward state, averaged over 5 batches. Thresholds from the first 50 calm steps: upper = mean + 3 sd, lower = mean + 1 sd, minimum hold 10 steps.
- Edge cost is counted, not assumed: multiply-accumulates (MACs) on the device, bytes sent and received (images as uint8, weights as fp16, sync every 5 BP steps, full upload/download at each switch). Energy = MACs*e_mac + bytes*e_byte, swept over the ratio e_byte/e_mac. No real power was measured.

## Honest notes
- The first configuration (T=20 inference steps, lr 0.01) was fixed before looking at results. The other four were run afterwards to explore sensitivity; report all five, not only the favourable ones.
- Pretraining learning rate was chosen on a held-out slice of the training set, not on the test set.
- 5 seeds (first config) or 3 seeds (others); seeds change initialisation, data order and corruption noise, but not the episode schedule.
- Clean test accuracy is measured on the first 2,000 MNIST test images.
