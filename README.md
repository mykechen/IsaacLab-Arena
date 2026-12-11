# Robot policy benchmarks on the Unitree G1 in IsaacLab-Arena

Results and notes from my work benchmarking learned robot policies in simulation with
[Isaac Lab-Arena](https://github.com/isaac-sim/IsaacLab-Arena). The main task is a **Unitree G1 humanoid picking an
apple off a shelf and placing it on a plate** ("G1 static apple pick-and-place"), evaluated mainly with NVIDIA's
GR00T N1.7 vision-language-action model, and compared with the OpenWAM world-action model and Physical Intelligence's
pi0.5. The later sections cover how reliable these measurements are and what happens when the apple and plate start
in places the robot has never seen.

This branch holds only this summary and its figures. The code lives on the other branches of this repository
(see [Code](#code)); the Arena framework itself is NVIDIA's.

## Evaluation protocol

Every number below is a closed-loop success rate in Arena simulation. The protocol settled over the project:

- **≥ 30 episodes per condition**, usually 2 runs × 30 (5 parallel environments, seed 42). Several early claims made
  at n ≤ 10 were overturned, so nothing below is based on fewer than 30 episodes.
- **Apple-position sweep**: the apple is moved from its default spot (±2 to ±6 cm toward/away from the plate and the
  robot, plus two held-out positions outside the training range); plate and robot stay fixed.
- **Physics warm-up** (100 steps) before the first episode, which removes a large first-episode penalty (below).
- **Placement check instead of the built-in success flag**: the built-in check ends a try the moment the apple
  touches the plate. It counts apples left against the rim, and it cuts off tries where the robot is still lowering
  the apple. Sections 1-7 report *on-plate* success (scored success AND final apple–plate distance < 8 cm).
  Sections 8-9 also count tries cut off mid-placement (the hand still holds the apple and is moving it onto the plate
  when the try ends). On the standard apple-position test this changes results by at most 2 points.
- Logged robot/apple state trajectories for failure classification, and the failure videos are watched.

## Results

### 1. Reproducing the reference workflow

| Policy | Success (my evaluation) |
|---|---|
| NVIDIA's released G1 apple policy | **86.7%** (30 eps) |

All failures were timeouts clustered in each robot's **first episode** (40% success vs 96% afterwards). A longer
timeout and shorter action chunks were both tested and **refuted** as fixes (chunk 8 → 53%). A short physics
warm-up removed the effect (first attempts 7/25 → 20/20) and became part of the protocol.

### 2. Fine-tuning GR00T N1.7 on different demonstration sets

| Training data | Success (60 eps) |
|---|---|
| My 20 VR-teleoperated demos | **91.7%** |
| 20 of NVIDIA's public demos | 78.3% |
| All 208 public demos (same recipe) | 26.7% — likely too little training per demo; 43 demos were empty |

The evaluation is **not bit-repeatable** at a fixed seed (27/30 vs 28/30 on reruns), one more reason for ≥ 60 eps.

### 3. Robustness to the apple's position

![success vs displacement](figures/success_vs_displacement.png)

- Moving the apple 4–6 cm toward the plate drops NVIDIA's released policy from ~88% to **3%**.
- Training on demos with the apple placed randomly (#4) helps toward the plate (72% vs 30% at 4 cm) but costs
  accuracy at the default spot.
- Logged trajectories plus a failure classifier show **62–69% of failures are the hand going to a remembered
  location** (the default spot, or where the apple was before it was pushed), not grasp-mechanics errors.
- Recovery demos (push, then re-grasp) gave 72% across 7 shifted positions, but a replicate built from a different
  10 demos gave only 50%: *which* demos are chosen mattered as much as *what kind*.

### 4. Generated demonstrations (Isaac Lab Mimic): coverage beats quantity

200 demos each were generated from a few seed demos with a narrow (±2 cm) or wide (±5 cm) apple spread
(10 positions × 60 eps):

| Model | 7 shifted positions | Reach follows the apple (slope, 1 = perfect) |
|---|---|---|
| **Mimic wide (±5 cm)** | **78%** | 0.72 / 0.81 (x / y) |
| Mimic narrow (±2 cm) | 67% | 0.44 / 0.30 |
| 20 VR demos (#4) | 65% | 0.46 / 0.07 |

With the warm-up and the stricter on-plate metric, the wide-Mimic model is the current baseline:
**80% on-plate across the 7 shifted positions**, 48% at a held-out position 8 cm toward the plate.

![rim false positives](figures/rim_false_positives.png)

*Episodes the built-in check scored as successes although the apple ended against the plate's rim (d = 11–12 cm
from the plate centre). Correcting for this lowered the held-out result from 82% to 45%.*

### 5. OpenWAM vs GR00T on the same 200 demos

Same data, same camera and joint inputs/outputs, same evaluation (10 apple positions × 2 runs × 30 episodes);
only the model changes.

| | GR00T N1.7 M-wide | OpenWAM (dual expert) |
|---|---|---|
| On-plate success, all 10 positions | **473 / 600 (79%)** | **92 / 602 (15%)** |
| Best / worst position | 57 / 60 (x+9 cm, held out) / 20 / 60 (y−8 cm, held out) | 26 / 60 (x+4 cm) / 0 / 60 (x+9 cm, held out) |
| Inference time per call (median, one A6000, bf16) | **0.11 s** for 0.80 s of motion | **5.8 s** for 0.64 s of motion |
| Compute per second of robot motion | 0.14 s (faster than real time) | ~9 s (~9× slower than real time) |
| Wall time for the 600 episodes | ~1 h | ~10 h |

How the OpenWAM model was trained, and why the first version failed:

- OpenWAM first imagines the next video frames, then reads the robot's actions off that imagined video. In training,
  the action part is shown the *real* future video.
- Full fine-tuning (7.7 B parameters) does not fit on 2 × 48 GB GPUs. So I first trained only the action expert
  (2.6 B params, 3,000 steps) with the pretrained video backbone frozen. Its training error was near zero, but in
  simulation it put the apple on the plate only **0–2 / 30** times (checkpoints at 1k / 2k / 3k steps).
- The cause: given the real future, its action error was 0.005. Given its own imagined future, the error was 0.22, no
  better than standing still (0.21). The frozen video part had never seen the G1, so it imagined a useless future.
- Fix within the memory limit: I retrained the **last 10 of the 30 video blocks** on G1 video, with the action expert
  frozen. After 1,200 steps the model reached 6 / 30 at the default position. Training further (3,400 steps) did not
  improve it in simulation (0 / 30 and 5 / 30), although the offline action error kept falling (0.09 → 0.03).
  That offline error was measured on training demos, so it rewarded memorising.

This is OpenWAM as it can be trained on this hardware, not the full published recipe. Its failures look the same at
every position: it reaches the apple, misses or knocks it, then carries an empty hand to the plate.

### 6. pi0.5 vs GR00T on the same 200 demos

Same 200 demos, inputs (head camera + joint state), 31 upper-body joint targets in 40-step chunks, and evaluation.
pi0.5 was fine-tuned with openpi from `pi05_base` using LoRA for 10,000 steps (about 18 h on one A6000; the planned
30,000 steps would have taken 55 h).

| | GR00T N1.7 M-wide | pi0.5 (LoRA, 10k steps) |
|---|---|---|
| On-plate success, all 10 positions | **473 / 600 (79%)** | **361 / 600 (60%)** |
| y−8 cm (held out, hardest) | 20 / 60 | **35 / 60** |
| y+2 cm | **44 / 60** | 19 / 60 |
| Missed grasps / reached for the wrong spot | 10 / 29 | 48 / 93 |
| Inference time per call (median) | 0.11 s, 5 robots batched | 0.14 s, 1 robot per call |

GR00T is ahead overall; pi0.5 is clearly better only at the hardest held-out position. Its failures are mostly missed
grasps and reaching where the apple used to be. This is a light fine-tune (LoRA, one third of the planned steps), so
361 is a lower bound for pi0.5 on this task.

### 7. Training on the policy's own attempts, with and without pi0.7-style quality labels

pi0.7 keeps failed attempts in its training data and labels each one ("Quality", "Mistake"), then asks for high quality
at test time. I tried a simple version: GR00T retrained on the 200 demos plus 1,200 of its own logged test attempts
(939 on plate, 88 on the rim, 173 failed), same recipe as M-wide.

| Model | Training text | Test instruction | On plate / 600 |
|---|---|---|---|
| A: M-wide | demos only | plain | **473** |
| B | + own attempts, no labels | plain | 463 |
| C | + own attempts, "Quality: 5/3/1. Mistake: false/true." (15% dropped) | "Quality: 5. Mistake: false." | 431 |
| C | same | plain | 410 |

Adding the policy's own attempts did not help (B is within noise of A). The labels made it worse (C is 5 points
below B). The "Quality: 5" instruction does help C a little (431 vs 410), so the model reads the labels; the loss comes
from training on them. My version labelled whole attempts and used no classifier-free guidance, unlike pi0.7, so this
does not rule out the method. Each model was trained once; gaps under about 4 points are within noise.

### 8. Measuring reliably: retraining noise and rim cases

**Retraining the same recipe gives a different robot.** I trained the M-wide recipe five times, changing only the
random seed, and tested each run on the same 600 tries (10 apple positions × 60).

![retraining spread](figures/retrain_spread.png)

- The five runs scored **76-85%** (474, 499, 507, 454, 481 / 600; SD ≈ 21 tries, about twice what chance between
  tries alone gives).
- So a single new model has to reach about **88%** (a gain of about 7 points) before it counts as better. Single
  positions swing by up to 25 points between runs, so position-by-position comparisons of single models are noise.

**Rim cases are not all failures.** I split every try the built-in check calls a success but where the apple ends
10-13 cm from the plate centre (touching the rim; the plate is 15 cm across), using the logged hand position:

![rim cases split](figures/rim_cases_split.png)

- *Cut off while placing*: the hand still holds the apple and is moving it toward the plate centre. On moved-plate
  layouts this is two thirds to three quarters of rim cases. I count these as successes (this assumes the placement
  would have finished; a success check that waits for the release would confirm it).
- *Let go on the rim* and *nudged into the rim without a lift* stay failures. The built-in flag overcounts by 5-8
  points for every model.

### 9. Randomizing where the apple and plate start

M-wide only ever saw the plate in one spot. I added a scene option that draws new apple and plate positions at every
reset (`--layout_area stage1|full`: about half of, or all of, the table the robot can see and reach; branch
`mykechen/feature/g1-random-layout`), generated 200 Mimic demos on it, and tested on **10 new layouts drawn at random
once, before testing any model**: 5 inside the half-table area (In-1 to In-5), 5 outside it (Out-1 to Out-5).

![layout map](figures/layout_map.png)

| Model | Original setup (600 tries) | 10 new layouts (600 tries) |
|---|---|---|
| M-wide baseline (5 runs; 3 on new layouts) | 76-85% | 5-8% |
| Random layouts, half table (2 runs) | 59%, 78% | **60%, 60%** |
| Random layouts, whole table (1 run) | 67% | **75%** |
| Half table, rim-case demos removed (1 run) | 79% | 58% |
| pi0.5 (trained on M-wide's data) | 61% | 9% |

![random layouts summary](figures/random_layouts_summary.png)

- Random-layout training works on new layouts: **5-8% → 60%**. Inside their training area the half-table models
  succeed 87-100% of the time; the baseline and pi0.5 only succeed at the layout closest to the original.
- Whole-table training adds the outer layouts (59% outside the half-table area vs 26-29%), reaching 75% overall.
- The cost is at the original setup (59% and 78% vs 76-85%). The original plate spot lies just outside the half-table
  area, but that does not explain the loss: the whole-table model trained around that spot and still fails there
  the same way (the hand closes beside the apple without lifting it). The cause is still open.
- The whole-table model's low scores with the apple 6-8 cm toward the plate are mostly nudges: the apple starts
  13-15 cm from the plate centre, the hand pushes it into the rim, and the try ends before any lift.
- Removing the 29 rim-case demos from the training data changed little (58% vs 60% on new layouts), so they were not
  causing the rim cases.
- Every VR demo moves the apple right to left, and Mimic cannot reverse that (3% of attempts work), so no layout puts
  the apple to the right of the plate. The new layouts cover half of the possible arrangements.

## Lessons

- No conclusions below ~30 episodes; three claims were overturned at n ≤ 10.
- Verify a suspected cause in the data before acting on it; change one variable at a time.
- Check what a metric actually measures (the rim false positive), and watch the videos.
- "It runs" is not "it's right": read the load reports and warnings of every training start.
- A near-zero training loss can hide a train/test mismatch: compare the error with the real input against the error
  with the model's own input (OpenWAM's imagined video), and pick checkpoints in simulation, not on training data.
- More data is not automatically better: the policy's own attempts added nothing, and coarse quality labels hurt.
- A success check can be wrong in both directions: it counted apples left on the rim and cut off placements that were
  still in progress. Split the borderline cases with logged state before trusting either number.
- Retrain the same recipe a few times before claiming a small gain: five seeds spanned 9 points.

## Code

| Branch | What it adds |
|---|---|
| `mykechen/feature/g1-static-apple-robustness` | apple/plate offset options, logged sweeps, state-trajectory logging |
| `mykechen/feature/g1-static-apple-mimic` | Isaac Lab Mimic config and tooling for the G1 apple task |
| `mykechen/feature/g1-static-apple-recovery` | recovery-demo (push + re-grasp) generation |
| `mykechen/feature/openwam-policy` | OpenWAM remote-policy client for the G1 |
| `mykechen/feature/pi05-g1-policy` | openpi (pi0.5) G1 adapter and request-latency logging |
| `mykechen/feature/g1-random-layout` | randomized apple + plate layout option (`--layout_area stage1\|full`); contains the robustness, Mimic and recovery branches |
| `mykechen/wip/forced-failure-eval` | work in progress, untested |
| `mykechen/archive/droid-mug-experiments-2026-09` | earlier Franka/DROID mug benchmark (reference) |

Built on Isaac Lab-Arena (Apache-2.0) by NVIDIA; GR00T N1.7 by NVIDIA; OpenWAM by its authors (AGPL-3.0, kept in a
separate repository).
