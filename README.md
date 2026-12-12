# Quantum-Assisted PINNs for Shock Formation in the Viscous Burgers' Equation

## At a glance

**The question.** Can a small quantum circuit at the input of a physics-informed neural network help it learn the sharp shock that forms in the viscous Burgers' equation?

**What a PINN is.** A physics-informed neural network (PINN) is a neural network trained using the governing differential equation and its initial and boundary conditions as part of its loss function. PINNs can also incorporate measured data, but the models in this project are trained using the physics constraints.

**What the QAPINN does here.** My quantum-assisted PINN (QAPINN) feeds the inputs (x, t) into a 4-qubit circuit, simulated on an ordinary computer, and passes the circuit's four expectation values to a small classical network that outputs the solution u(x, t). It never runs on quantum hardware.

**Project background.** It started as our team project for the BQP WISER Summer Challenge 2026, where we built a classical PINN and a QAPINN and ran ablations over encoding, qubit count, circuit depth, entanglement, optimiser and collocation density (those original results are carried over as reported, not re-audited here). The `experiments/indoml-round2` branch holds the follow-up I did afterwards: classical networks matched in size to the QAPINN, repeated seeds, classical preprocessing, a larger-head QAPINN, and spatial and Fourier-spectrum comparisons against a numerical reference solution.

**Main finding.** In the matched-size comparison (85 trainable parameters each), the classical PINN performed better than the QAPINN on all three error measures: global error (21.31% vs 47.02%), shock-region error (53.71% vs 78.79%), and Fourier-spectrum error (8.80% vs 33.45%). These results do not demonstrate a quantum advantage or show that the quantum circuit improves high-frequency learning.

**About this comparison.** This comparison consists of one run per model. Both models have 85 trainable parameters. The classical run's seed (42) and training schedule are confirmed. The QAPINN run log confirms the same nominal training schedule and training-point counts, but its random seed was not recorded. The exact evaluation-code version used for the QAPINN run is also not independently confirmed. The models are therefore matched in parameter count and nominal training schedule, but the comparison is not fully controlled. The QAPINN run took 6,913.9 seconds, compared with 241.9 seconds for the classical run. The details are discussed in Section 6.

**What still needs to be tested.** I still need to separate the effect of the quantum representation from differences in model capacity, preprocessing and training budget. Some three-seed results (B107 and Q109) have not been verified. The Q85 repeated-seed runs also use different training budgets, and the schedules of some other QAPINN runs remain unconfirmed. The reference solution needs further validation. My next experiment will compare quantum-side preprocessing with and without the preprocessing block, while keeping model capacity fixed (Section 9).

### Reading guide

| If you want... | Go to |
|---|---|
| The idea and why I chose this problem | Sections 1 and 2 |
| The models, with diagrams | Section 3 |
| How training and scoring work | Section 4 |
| The order in which things were done, and how well each step is checked | Section 5 |
| The results, starting with the headline comparison | Section 6, then Section 8 for what can and cannot be concluded |
| Spatial and frequency behaviour | Section 7 |
| What comes next | Section 9 |
| To reproduce or inspect the code | "Reproducing the experiments", "Repository layout" and the Appendix |

### Terms used throughout

| Term | Meaning |
|---|---|
| Relative L2 error | Size of the error relative to the size of the reference solution, as a percentage. Lower is better. Shock-region and Fourier versions are defined in Section 4 |
| Adam, L-BFGS | Two optimisation methods. Adam runs first, then L-BFGS refines the result |
| Seed | The random-number seed. It sets the network initialisation and the training points |
| A85, A107, B107, Q85, Q107, Q109 | Short names for the model configurations compared; the table in Section 3 defines each |

---

## 1. Why this problem

**PINNs and sharp features.** A PINN is a neural network `u(x, t)` trained to satisfy a partial differential equation (PDE) directly. It is trained using the PDE residual at many points, together with the initial and boundary conditions. This project uses those physics constraints rather than measured training data. Networks tend to learn smooth, low-frequency structure first and have trouble with sharp features (the "spectral bias" of Rahaman et al.). A shock is about as sharp as a feature gets.

**Why a quantum circuit.** A circuit that encodes its input through gates produces an output that is a Fourier series in that input, and the encoding determines which frequencies are available (Schuld, Sweke & Meyer, 2021). So I wondered whether a quantum feature map could give a PINN better access to the high-frequency content of a shock. That was a hypothesis to test, not a result.

**Why Burgers' equation.** The viscous Burgers' equation is a small, well-known problem with a shock that forms in finite time, which makes it a controlled place to study how a network represents a high-gradient region. It is not a CFD or hypersonic-flow solver, and I make no aerospace claims from it.

**How the question changed.** I started with "does a quantum feature map help a PINN learn the shock?" The first results were bad for the quantum model, and the interesting questions turned into: was that because of the quantum representation itself, or because the QAPINN was far smaller than the classical baseline, possibly trained with a smaller budget (a reduced default exists in the code), or given different preprocessing? Most of the later experiments try to pull those apart. They have only partly succeeded, as the results sections show.

## 2. The benchmark

```text
u_t + u·u_x − ν·u_xx = 0,    x ∈ [−1, 1],  t ∈ [0, 1],   ν = 0.01/π
u(x, 0) = −sin(πx),          u(−1, t) = u(1, t) = 0
```

A near-discontinuity forms around x = 0 as t approaches 1. Models are trained only on the PDE, the initial condition and the boundary condition. A separately computed numerical solution is used for scoring and never seen in training.

The reference solution (`reference_solution.py`) uses second-order central differences on 401 nodes (Δx = 0.005) and SciPy's BDF integrator (rtol 1e-8, atol 1e-10), saved at 201 times. **I have not validated it in this repository against an analytic solution or with a grid-refinement study**, so it should be read as a good numerical solution, not as an established ground truth. The shock layer is only a few grid cells wide at this resolution (the cell Péclet number is about 1.1 at t = 1 and at most 1.57, below the usual threshold of 2 for central-difference oscillations, but not by much). The appendix describes a quick self-convergence check I ran outside the repository scripts.

## 3. The models

With the problem defined, here are the models I compared and how each one is built.

### How I report the results in this README

Different results have different levels of verification. I use the following labels throughout the README:

| Label | Meaning |
|---|---|
| **Verified** | Read from, or recomputed from, metrics files in the repository |
| **Computed** | Arithmetic on verified numbers |
| **From the code** | Read from the source, not measured in a run |
| **Reported** | A number I have from a summary file or earlier report, but whose underlying per-run files I did not cross-check |
| **Hypothesis** | My interpretation, not tested by any experiment here |

### A. Classical PINN

This diagram shows how any PINN is trained: the network's output is checked against the equation and the starting and boundary conditions, and the combined error is used to update the network.

```mermaid
flowchart LR
    IN["Input (x, t)"] --> NN["Classical network<br/>fully connected, tanh"]
    NN --> U["Predicted u(x, t)"]
    U --> AD["Automatic differentiation<br/>u_t, u_x, u_xx"]
    AD --> R["PDE residual at collocation points<br/>u_t + u·u_x − ν·u_xx"]
    U --> IC["Initial-condition loss at t = 0 points<br/>u(x, 0) vs −sin(πx)"]
    U --> BC["Boundary-condition loss at x = ±1 points<br/>u(±1, t) vs 0"]
    R --> L["Combined training loss<br/>PDE + IC + BC"]
    IC --> L
    BC --> L
    L -->|"Adam, then L-BFGS<br/>(L-BFGS optional in the code)<br/>update the weights"| NN
```

Derivatives come from automatic differentiation of the network, not from finite differences, so the residual can be enforced at any point in the domain. The same structure applies to A85, A107 and the full baseline, which differ only in layer sizes. B107 puts the preprocessing block from diagram C in front of the A85 body, with no circuit and no rescaling step.

### B. Direct QAPINN

This is the QAPINN with the inputs going straight into the circuit. The circuit's four measurements feed a small classical network. All of it is simulated on an ordinary computer.

```mermaid
flowchart LR
    IN["Input (x, t)<br/>t rescaled to [−1, 1]"] --> ENC["Amplitude encoding<br/>16 polynomial features of x and t,<br/>normalised into a 4-qubit state"]
    ENC --> VQC["Variational circuit<br/>PennyLane default.qubit simulator, noiseless<br/>4 qubits, 3 layers; each layer: Rot gates<br/>on every qubit, then a circular CNOT ring"]
    VQC --> MEAS["Pauli-Z expectation values<br/>one per qubit, 4 numbers"]
    MEAS --> HEAD["Classical head<br/>4 → 8 → 1, tanh<br/>(Q109 uses 4 → 12 → 1)"]
    HEAD --> U["Predicted u(x, t)"]
    U --> LOSS["Physics-informed loss<br/>PDE + IC + BC as in diagram A,<br/>derivatives by autodiff through the circuit"]
    LOSS -->|"Adam, then L-BFGS (optional in the code):<br/>gradients flow back through the head<br/>and the simulated circuit"| HEAD
    LOSS -.->|"update circuit weights"| VQC
```

The circuit has 3 × 4 × 3 = 36 trainable weights. **It runs on PennyLane's noiseless `default.qubit` simulator with exact expectation values and backpropagation; it never touches quantum hardware.** The 85-parameter version uses a 4 → 8 → 1 head (49 parameters); the 109-parameter version uses 4 → 12 → 1 (73 parameters).

### C. Preprocessed QAPINN

This is the same QAPINN with a small classical network in front of the circuit, so the circuit receives learned features of (x, t) instead of (x, t) itself.

```mermaid
flowchart LR
    IN["Input (x, t)"] --> PRE["Classical preprocessing<br/>2 → 4 → 2, tanh after each layer<br/>22 parameters"]
    PRE --> RS["Rescale second channel: c → 2c − 1<br/>(its range becomes −3 to 1)<br/>first channel unchanged"]
    RS --> ENC["Amplitude encoding<br/>16 polynomial features,<br/>normalised into a 4-qubit state"]
    ENC --> VQC["Variational circuit<br/>PennyLane default.qubit simulator, noiseless<br/>4 qubits, 3 layers; each layer: Rot gates<br/>on every qubit, then a circular CNOT ring"]
    VQC --> MEAS["Pauli-Z expectation values<br/>one per qubit, 4 numbers"]
    MEAS --> HEAD["Classical head<br/>4 → 8 → 1, tanh"]
    HEAD --> U["Predicted u(x, t)"]
    U --> LOSS["Physics-informed loss<br/>PDE + IC + BC as in diagram A,<br/>derivatives by autodiff through the whole model"]
    LOSS -->|"Adam, then L-BFGS (optional in the code):<br/>gradients flow back through the head"| HEAD
    LOSS -.->|"update circuit weights"| VQC
    LOSS -.->|"update preprocessing weights"| PRE
```

The small classical block in front is the main structural difference from diagram B. The rescaling step is the same operation as in B, but here it acts on the preprocessed second channel; implementation note 2 below explains the awkward side-effect.

### The configurations I compare

I use short names throughout.

| Name | What it is | Parameters |
|---|---|---:|
| Full classical baseline | 2-64-64-64-64-64-1 tanh MLP (the original WISER baseline) | 16,897 |
| **A85** | Classical 2-7-7-1 | 85 |
| **A107** | Classical 2-12-5-1, no preprocessing | 107 |
| **B107** | Classical preprocessing (2→4→2, tanh) followed by the A85 body | 22 + 85 = 107 |
| **Q85** | Direct QAPINN, head 4→8→1 | 36 + 49 = 85 |
| **Q109** | Direct QAPINN, larger head 4→12→1 | 36 + 73 = 109 |
| **Q107** | Preprocessed QAPINN, preprocessing 22 + circuit 36 + head 49 | 107 |

All counts check out against the code (computed). Three things to keep in mind when reading comparisons:

- No exact 107-parameter direct QAPINN exists with a single-hidden-layer head (a hidden width of 8 gives 85, and 12 gives 109). So **Q109 and Q107 are approximately capacity-matched, not exactly matched, and they also differ in architecture** (bigger head versus a preprocessing block).
- **A107 and B107 have exactly the same parameter count but different architectures** (2-12-5-1 versus preprocessing plus 2-7-7-1). That is a useful comparison, but it is not an isolated test of preprocessing.
- The quantum models all use 4 qubits, depth 3, circular entanglement and amplitude encoding.

### Implementation notes worth knowing (from the code)

1. **Amplitude-feature ordering.** The docstring in `model_b.py` lists the features as `[1, x, t, x², xt, t², …]`. The code actually builds each total degree d as `x^i t^(d−i)` for i = 0…d, so the real order is `[1, t, x, t², xt, x², t³, xt², x²t, x³, t⁴, xt³, x²t², x³t, x⁴, t⁵]`. The 16-feature truncation includes `t⁵` but no `x⁵`. The vector is normalised for each input point, so the circuit sees only its direction, not its scale. The ordering permutes the amplitudes and so changes the state the circuit receives; I have not tested whether that matters. I have left the code unchanged.
2. **Time rescaling after preprocessing.** `QAPINN.forward` maps the second input channel with `2·c − 1`. In direct mode that channel is t in [0, 1], which maps to [−1, 1] as intended. In preprocessed mode it is a tanh output in (−1, 1), which maps to (−3, 1): off-centre, and no longer "time". So the direct and preprocessed QAPINNs differ in input conditioning as well as in the learned preprocessing map. The classical preprocessed model has no such rescale.
3. **Initialisation differs by component.** The classical PINN body uses Xavier-normal weights with zero bias. The preprocessing blocks and QAPINN heads use PyTorch defaults, and the circuit weights use the PennyLane `TorchLayer` default.
4. **The seed controls both initialisation and the collocation points**, so seed-to-seed variation mixes the two.

## 4. How the models are trained and scored

Before the results, here is how the models are trained and how errors are measured.

**Training** (`train.py`, shared by every model; from the code). The standard full schedule in the code is full-batch Adam at lr 1e-3, halved every 2,000 epochs, for 8,000 epochs, followed by L-BFGS (strong-Wolfe line search, history 50, `max_iter` 2,000). This is the default in `config.py` and the classical configs; it is **not necessarily what every experiment used**. `config_b.py` defaults the QAPINN to a reduced budget (4,000 collocation points, 3,000 Adam epochs, 300 L-BFGS iterations), `--match_model_a` and `config_b_direct_109.py` set the full one, and the schedules of several QAPINN runs are unconfirmed (Section 6). The loss is the plain sum of PDE, initial-condition and boundary-condition terms. Under the full schedule the training points are 10,000 Latin-hypercube collocation points, 200 initial-condition points and 200 points per boundary, fixed throughout. Everything runs in float32 on CPU. Early stopping is off.

Some details that affect how to read the logs and metrics:

- **L-BFGS is counted in closure evaluations, not iterations.** The "LBFGS n" log lines and the L-BFGS rows of the loss-history CSV count calls to the loss function. A line search can call it several times per iteration, and PyTorch's default cap (1.25 × `max_iter`, so 2,500 calls) can end the run before 2,000 iterations. The metrics files do not record whether any run hit that cap.
- **Final model versus best checkpoint.** In the entry-point scripts, metrics are computed on the final in-memory model (after L-BFGS if enabled). After L-BFGS, `train.py` overwrites the main `.pt` checkpoint with that final state, so the file is the final state too, not the best-loss one. The reported `best_loss` is the lowest training loss seen (best Adam loss or final L-BFGS loss) and does not necessarily belong to the weights that were evaluated.
- Wall times depend on the machine and its load, so I only use them as rough indicators.

**Metrics** (`evaluate.py`, on the 401 × 201 reference grid; from the code):

- **Global L2**: relative L2 error over the whole grid.
- **Shock-region L2**: the same, restricted to |x| < 0.1 and t > 0.6, about 3,200 of the 80,601 grid points.
- **Fourier L2**: relative L2 difference between the *amplitude* spectra (`|rfft|`) of the prediction and the reference at t = 1, on a linear scale. It ignores phase, so it is **not** a direct measure of how accurately the shock is reconstructed in space. A smoothed shock and a sharp but misplaced one can score differently on the two metrics.
- **Amplitude versus energy.** By "amplitude" I mean `|rfft(u)_k|`, which is what `evaluate.py` compares; by "energy" I mean its square. About 98.75% of the reference spectrum's energy at t = 1 sits at spatial frequency f ≤ 10 cycles per unit length (computed; definition and script in the appendix). So the denominator of the Fourier metric is almost entirely low-frequency. I did not decompose the numerator, so my reading that the metric mostly reflects low- and mid-frequency amplitude deficits is an inference from the spectra in Section 7, not a measured result (hypothesis).
- PDE-residual statistics are computed on the same grid, which includes boundary and initial-time points, so they are not a held-out interior check.
- Maximum absolute error and shock-region maximum are reported too. Lower maximum error does not mean better overall reconstruction.

## 5. How the project developed

This diagram shows the order of the project's steps and how far each one has been completed and checked; the legend is below it.

```mermaid
flowchart TD
    subgraph W["Original BQP WISER project (team)"]
        S1["1. Benchmark defined<br/>viscous Burgers' equation"]:::done
        S2["2. Classical PINN baseline implemented<br/>16,897 parameters"]:::done
        S3["3. QAPINN implemented<br/>PennyLane simulator, 85 parameters"]:::done
        S4["4. WISER ablations: encoding, qubits, depth,<br/>entanglement, optimiser, collocation density<br/>(completed; original metrics not re-audited)"]:::reported
        S1 --> S2 --> S3 --> S4
    end
    S5["5. Limits of the original comparison identified<br/>85 vs 16,897 parameters; reduced QAPINN default<br/>budget in config_b.py (actual WISER run<br/>budgets not independently confirmed)"]:::done
    S4 --> S5
    subgraph R["Round 2 (this branch)"]
        S6["6. Parameter-matched classical baselines<br/>A85 and A107, three seeds"]:::done
        S7["7. Preprocessing and repeated-seed runs<br/>B107, Q85, Q107, Q109"]:::partial
        S8["8. Spatial and Fourier-spectrum comparison<br/>(Q109 figures reviewed)"]:::partial
        S9["9. Review of what is and is not established<br/>(Sections 6 to 8)"]:::done
        S6 --> S7 --> S8 --> S9
    end
    S5 --> S6
    subgraph P["Planned, not yet run (Section 9)"]
        N1["Exact fixed-capacity<br/>quantum-side preprocessing ablation"]:::next
        N2["Budget-matched runs,<br/>more seeds"]:::next
        N3["Frequency-band analysis"]:::next
        N4["Reference-solution validation"]:::next
    end
    S9 -.-> N1
    S9 -.-> N2
    S9 -.-> N3
    S9 -.-> N4

    classDef done fill:#d8f0d8,stroke:#2e7d32,color:#000;
    classDef reported fill:#d6e6f5,stroke:#1f5f99,color:#000;
    classDef partial fill:#fff3c4,stroke:#b58900,color:#000;
    classDef next fill:#e8e8e8,stroke:#777,stroke-dasharray:4 3,color:#000;
```

The colours show how far a step has been completed and checked, not whether its results are good. **Green**: completed, and supported by code or metrics files in the repository that I checked. **Blue**: completed, but the original results have not been re-audited in this README (the WISER ablations). **Yellow**: completed with open caveats, so only partly verified. **Dashed grey**: planned, not yet run. Step 7 is yellow because the B107 and Q109 three-seed numbers are reported but not cross-checked and some QAPINN training budgets are unconfirmed. Step 8 is yellow because I have only looked closely at the Q109 figures. Steps 1 to 4 were done as a team and steps 6 to 9 are the round-2 work; step 5 is drawn between the two phases and is not attributed to either. The arrows show the order in the project history; they do not mean one step caused or validated the next. Section 9 lists two smaller planned items that are not drawn here (an architecture-matched classical control and checkpoint hygiene).

**The original WISER work** (steps 1–4) was a team project: Meenakshi R., Krishna Priya Kaku and Mallampati Geethika. We built the classical PINN and the QAPINN and ran ablations over encoding strategy, qubit count, circuit depth, entanglement topology, optimiser (Adam versus Adam then L-BFGS) and collocation density. Those results are carried over from the original report; I have not re-checked them against the saved metrics files while preparing this README. The original report and presentation are available in: report/ and presentation/ .

**The round-2 work** (steps 6–9) is what this branch adds. The original comparison had two limitations that get in the way of reading it as quantum versus classical: the classical baseline had 16,897 parameters against 85 for the QAPINN, and `config_b.py` sets a reduced default training budget for the QAPINN (whether the actual WISER runs used it is not independently confirmed). To address these limitations, I added smaller classical networks with parameter counts closer to the QAPINN, repeated-seed experiments, preprocessing and a larger QAPINN head.

## 6. Results: the original comparison and what changed

### The original result

*Main observation:* in the original WISER comparison the QAPINN was far less accurate than the large classical network.

The original comparison was not close. These are the WISER numbers, carried over as reported:

| Metric | Classical PINN (16,897 params) | QAPINN baseline (85) | QAPINN, amplitude + L-BFGS (85) |
|---|---:|---:|---:|
| Global L2 | 4.01% | 98.36% | 55.47% |
| Shock-region L2 | 11.83% | 99.85% | 89.12% |
| Fourier L2 | 1.35% | 88.90% | 53.99% |

*Status: reported.* The 16,897 figure is verified by arithmetic from the layer sizes. The comparison may also not have been budget-matched: `config_b.py` sets the QAPINN default to a reduced budget (4,000 collocation points, 3,000 Adam epochs, 300 L-BFGS iterations) against 10,000 / 8,000 / 2,000 for the classical baseline, and its docstring says this deviation must be disclosed. That is a configuration default. I have not independently confirmed the budgets the actual WISER runs used, so a budget mismatch in these numbers is possible, not established. In these reported results, the amplitude-encoded QAPINN with L-BFGS reached a much lower error than the baseline QAPINN (55.47% versus 98.36% global), and I made amplitude encoding the main configuration for the follow-up comparisons. That does not mean other encodings were never explored: the WISER ablations covered other encoding strategies too. These are historical numbers carried over as reported, and I have not re-verified them here.

### A fairer first comparison: 85 parameters each

*Main observation:* with a classical network of the same size as the QAPINN, the classical model is still clearly ahead, though the gap is much smaller than in the original table.

| Metric | Classical A85 | QAPINN Q85 |
|---|---:|---:|
| Global L2 | **21.31%** | 47.02% |
| Shock-region L2 | **53.71%** | 78.79% |
| Fourier L2 | **8.80%** | 33.45% |

*Status: verified* from `model_a_matched_85params_metrics.json` and `amplitude_matched_budget_metrics.json`. A re-run of the classical seed-42 model reproduces the same metric values to 16 digits (the timings differ, 241.9 s versus 133.7 s, so wall time is not comparable across those runs).

This is **one run per model**, and I want to be precise about what is and is not confirmed:

- *The classical run is confirmed from source.* `config_a_matched.py` sets 10,000 collocation points, 200 initial and 2 × 200 boundary points, 8,000 Adam epochs (lr 1e-3, halved every 2,000) and up to 2,000 L-BFGS iterations. The seed is 42.

- *The QAPINN run is confirmed from its run log for the nominal schedule and training-point counts.* outputs/logs/amplitude_matched_budget_run.log records 10,000 collocation points, 200 initial-condition points, 200 points per boundary, 8,000 Adam epochs and 2,000 L-BFGS iterations. These match the classical run's nominal schedule. However, the QAPINN random seed was not recorded, and I cannot independently establish the exact version of evaluate.py used for this run. The run took 6,913.9 seconds in total (Adam: 5,728.9 s; L-BFGS: 1,184.8 s), compared with 241.9 seconds for the classical run. Matching the nominal schedule does not mean matching computational cost.

- Other diagnostics do not all rank the models the same way (verified). The classical model has lower mean absolute error (0.067 versus 0.176) and lower mean and RMS PDE residual (0.080 / 0.123 versus 0.147 / 0.202). The QAPINN has lower *maximum* absolute error (0.945 versus 1.441) and lower maximum residual (0.99 versus 2.23). My guess is that a sharp but misplaced shock produces a large pointwise error, whereas a smoothed profile caps it, so a lower maximum error does not mean a better reconstruction (hypothesis).

### Three seeds, and where the picture gets muddier

*Main observation:* the classical models stay ahead on average, but the spread between seeds is large and some rows have a weaker evidence status, so read the tables together with their labels.

Seeds 42, 7 and 99. All numbers are relative L2 errors in %, shown as mean ± **population** standard deviation (ddof = 0, as `exp2_full_summary.py` computes it). Sample SDs would be about 22% larger. With three runs these are descriptive, not significance tests. The Q85 "seed 42" run is the single run from the previous section, which I have placed in the seed-42 column on the assumption that it used seed 42 (not recorded).

**Rows I recomputed from the seed-level metrics files (verified):**

| Config | Params | Global L2 | Shock L2 | Fourier L2 | Caveat |
|---|---:|---:|---:|---:|---|
| A85 classical | 85 | 18.33 ± 2.38 | 34.92 ± 15.66 | 5.79 ± 2.33 | Same config for all seeds |
| A107 classical (2-12-5-1) | 107 | 28.72 ± 6.99 | 66.04 ± 21.85 | 10.15 ± 4.82 | Same config for all seeds |
| Q85 QAPINN direct | 85 | 51.32 ± 3.30 | 84.72 ± 4.39 | 43.72 ± 7.44 | Budgets possibly mixed (see below) |
| Q107 QAPINN preprocessed | 107 | 43.90 ± 0.75 | 72.46 ± 3.56 | 24.66 ± 0.75 | Budget unconfirmed |

**Rows that are reported but NOT verified (a different evidence status):**

| Config | Params | Global L2 | Shock L2 | Fourier L2 | What is missing |
|---|---:|---:|---:|---:|---|
| B107 classical + preprocessing | 107 | 25.30 ± 5.39 | 36.54 ± 11.69 | 9.44 ± 2.81 | Seed 7 and 99 metrics files not cross-checked. Only seed 42 is verified: 30.35 / 40.29 / 10.09. The aggregate is as stated in `exp2_2x2_summary_3seed.json` |
| Q109 QAPINN direct | 109 | 45.98 ± 1.44 | 76.02 ± 3.36 | 29.92 ± 3.08 | No seed-level metrics files and no aggregation script found, so none of it is verified |

**Per-seed values (global / shock / Fourier L2, %), verified rows only:**

| Config | Seed 42 | Seed 7 | Seed 99 |
|---|---|---|---|
| A85 | 21.3 / 53.7 / 8.8 | 15.5 / 15.4 / 3.1 | 18.2 / 35.7 / 5.4 |
| A107 | 32.9 / 79.6 / 10.5 | 18.9 / 35.2 / 4.1 | 34.4 / 83.3 / 15.9 |
| B107 | 30.4 / 40.3 / 10.1 | not cross-checked | not cross-checked |
| Q85 | 47.0 / 78.8 / 33.5 (assumed seed 42) | 55.0 / 89.2 / 50.9 | 51.9 / 86.1 / 46.8 |
| Q107 | 42.8 / 67.8 / 24.4 | 44.5 / 76.4 / 25.7 | 44.4 / 73.2 / 23.9 |
| Q109 | not available | not available | not available |

**A training-budget warning.** Adam wall time per run (seconds; machine and load are not recorded, so this is only a rough indicator):

| Config | Seed 42 | Seed 7 | Seed 99 |
|---|---:|---:|---:|
| Q85 | 5,729 | 1,211 | 1,103 |
| Q107 | 2,300 | 1,766 | 1,625 |

For Q85 the seed-42 run took roughly 4.7–5.2 times longer than seeds 7 and 99. That fits seed 42 having used a longer schedule than the other two, but I do not have those schedules recorded. **Until I confirm them, I would not assume the Q85 and Q107 aggregates share a single training budget**, and the Q85 aggregate (51.32%) should not be substituted for the single-run result above (47.02%). `config_b_direct_109.py` sets Q109 to the full schedule (10,000 points, 8,000 Adam epochs, 2,000 L-BFGS iterations), but whether those runs executed that way is not verified, since there are no Q109 metrics or logs to check.

### What I take from this

The main patterns I see in these results are:

1. **Classical is ahead of the QAPINN in the comparisons I can verify.** Among the verified rows, classical means are lower than QAPINN means on all three metrics. Seed by seed, A85 beats Q85 on every metric, and on global and Fourier error every A107 run beats every Q107 run. On shock-region error that is not true: two A107 runs (79.6% and 83.3%) are worse than every Q107 run (67.8–76.4%), so the shock-region ordering of A107 against Q107 rests on the means.
2. **Seed variation in the classical models is large.** A85's shock-region error ranges from 15% to 54% across three seeds, so any single-run number should be read with that spread in mind.
3. **Adding parameters to a classical network did not help here.** Going from A85 to A107 (without preprocessing) made all three errors worse in all three seeds (paired global differences of +11.6, +3.4 and +16.2 points). A107 is also shaped differently (hidden widths 12 and 5 instead of 7 and 7), so this is not a clean capacity effect.
4. **Classical preprocessing at 107 parameters looks helpful for the shock.** B107 and A107 have the same number of parameters. At seed 42 (verified), B107's shock-region error is 40.3% against 79.6% for A107, with similar global and Fourier error. The reported three-seed aggregate points the same way (36.54% against 66.04%), but two of its three inputs are not verified. This comparison isolates "spend 22 of the 107 parameters on a preprocessing front-end" versus "spend them on a differently shaped network". It does not isolate preprocessing by itself, because the two bodies are different architectures. So I treat it as a promising pointer for the shock region, not a measured preprocessing effect.
5. **On the quantum side the picture is murkier.** Going from Q85 to Q109 to Q107, the errors in the table fall step by step (Q85 → Q109: −5.34, −8.70 and −13.80 points on global, shock and Fourier error; Q109 → Q107: −2.08, −3.56 and −5.26; computed). But the Q109 aggregate is unverified, some training budgets are unconfirmed (see the warning above), and Q109 versus Q107 differs in head size, preprocessing and the input-rescaling quirk in implementation note 2. So I cannot say how much of any improvement comes from capacity, how much from preprocessing, and how much from training budget.
6. **Capacity pushes in opposite directions on the two sides**: classical error rose with parameters, QAPINN error fell. Both comparisons are confounded as above, and none of my experiments explains the asymmetry.

## 7. Spatial and spectral behaviour

The three Q109 runs (seeds 7, 42 and 99) are the models whose figures I looked at closely. They come from `exp3_direct109_seed.py`, and the code writes each run's figures to `outputs/figures/model_b_qapinn_direct_109params_seed<N>/` as `heatmap_comparison.png`, `snapshots.png` and `fourier_spectrum.png` (paths inferred from the code and the plot titles). I have not examined figures for A85, A107, B107, Q85 or Q107, nor `spectral_comparison_all_models.png`, nor any loss-history plot, so I draw no conclusions from them here. The Q109 metrics files are also not available to me, so the readings below are approximate estimates from the plots (good to roughly ±0.05 in u, or a factor of about 2 on the log-amplitude axis), and are not computed metrics.

**In space (approximate readings, similar in all three seeds):**

- The prediction is a smoothed version of the true solution. Away from the centre (|x| ≳ 0.5) it follows the reference closely.
- Amplitudes come out too low. The predicted range is roughly ±0.65–0.75 against ±1 for the reference, and at t = 0.25 the predicted peak is about 0.6–0.7 against about 1.0. So the problem is already there well before the shock window (t > 0.6).
- At t = 0.99 the reference has a nearly vertical jump of about ±0.7 at x ≈ 0. The QAPINN smears it over roughly 0.2–0.3 in x. The profiles differ between seeds; seed 99 has a visibly flatter top.
- The error maps show a wedge around x = 0 that peaks at roughly t = 0.3–0.6, with colour-bar maxima of about 0.9–1.0 and a thin zero-error line at x = 0. I see no oscillation or overshoot.

**Where the largest error sits (verified, from the metrics files I do have, which exclude Q109).** For every Q85 and Q107 run, the global maximum absolute error is larger than the maximum inside the shock window (for example 0.945 versus 0.905 for Q85 seed 42), so the biggest error lies outside the window I defined as "the shock region". For classical A85 seed 42 the two are equal (1.4406), so its biggest error is inside it. The Q109 error maps look similar in placement to the QAPINN pattern, but that is a visual impression, not a check.

**In frequency (approximate readings from the log-scale plots at t = 1):**

- All three spectra match the reference only at the lowest frequency (f ≈ 0.5) and fall below it from f ≈ 1–2. By f ≈ 5–10 they sit roughly one to two orders of magnitude below it. That is consistent with the smoothing seen in space.
- Each spectrum has irregular structure at a different frequency depending on the seed: a kink near f ≈ 4–5 (seed 42), a dip near f ≈ 6 (seed 7), a zigzag across f ≈ 8–13 (seed 99). So irregularity in one frequency band is not, on this evidence, a signature of one architecture.
- Above f ≈ 80 the QAPINN amplitude (at the 10⁻² level) lies above the reference, which decays towards about 10⁻³. More amplitude there is not evidence of better high-frequency learning; what matters is the distance to the reference spectrum.
- The spectra cover the whole domain at t = 1. The plot title says "near shock", which is loose wording in `visualize.py`.

**What I am and am not claiming about frequencies.** I have not shown that preprocessing changes the learned spectrum beyond what capacity does: I did not re-check the cross-model comparison script and figure, and the seed-to-seed variation above means a single spectrum cannot carry that claim. What I can support is the verified Fourier L2 values in the tables above, and the Q109 readings in this section. I also have not shown that any model removes spectral bias. If I add a frequency-band analysis later, it should use the same seeds and models and a log-scale error per band.

## 8. What I can and cannot conclude

I can say, from verified results:

- At the parameter counts I tested, the classical PINN has lower global, shock-region (on average) and Fourier error than the QAPINN.
- Run-to-run variation is large, especially for the small classical networks.
- Extra classical parameters, without preprocessing, did not reduce error in these runs.

**From approximate visual readings.** In the Q109 figures, the QAPINN smooths the shock and under-represents mid-frequencies in all three seeds I looked at (Section 7). These are estimates from the plots, not computed metrics.

I cannot yet say:

- That any quantum representation beats a classical one. The results here point the other way.
- That quantum encoding removes or reduces spectral bias, or improves high-frequency learning.
- How much of the Q85-to-Q107 improvement comes from capacity, preprocessing or training budget (Section 6, point 5).
- That preprocessing helps in general, or that the classical and quantum preprocessing effects have the same cause.
- That any difference is statistically significant. Three seeds and wide spreads rule that out.
- That the reference solution is independently validated.

Also, all quantum results come from a noiseless simulator on one benchmark. The unrecorded details of the primary QAPINN run and the unverified B107 and Q109 aggregates are covered in Section 6.

## 9. What I am working towards next

1. **An exact fixed-capacity quantum ablation.** The same total parameter count, the same head and the same budget, with preprocessing on and off, and with the input-rescaling quirk (note 2) either fixed as a separate, clearly labelled code change or controlled for. This is the comparison the current Q109-versus-Q107 pair is standing in for.
2. **Budget-matched runs and more seeds.** Rerun or document Q85 (seeds 7 and 99) and Q107 with an identical, recorded schedule, add an aggregation script that covers Q109, and report which seed each figure shows. Also report sample SDs or intervals.
3. **An architecture-matched classical control**, so that B107 is compared with a same-body classical model without preprocessing, isolating the preprocessing block.
4. **Frequency-band analysis**: low-, mid- and high-frequency error on a log scale, and spectral energy distribution, for the same models and seeds.
5. **Reference-solution validation** inside the repository: a grid-refinement study and a comparison with an analytic (Cole–Hopf) solution.
6. **Checkpoint hygiene**: evaluate the best-loss and final checkpoints separately.

---

## Reproducing the experiments

**Environment** (reported, not re-checked): Python 3.13.7, PyTorch 2.13.0 (CPU), PennyLane 0.45.1, PennyLane-Qiskit 0.45.0, Windows 11, no GPU, quantum backend `default.qubit`. `requirements.txt` gives only lower bounds (`torch>=2.0`, `numpy>=1.24`, `scipy>=1.10`, `matplotlib>=3.7`, `pandas>=2.0`, `pennylane>=0.35`, `pennylane-qiskit>=0.35`), and there is no lock file.

```bash
pip install -r requirements.txt
```

**Commands** (I checked each script's flags against its source):

```bash
# Classical A85, seed 42 (flags: --adam_epochs --lbfgs_iters --no_lbfgs --collocation --seed --resume ...)
python main_a_matched.py
python main_a_matched.py --adam_epochs 200 --lbfgs_iters 50 --collocation 1000   # quick smoke test

# Classical A85 and A107, seeds 42 7 99 (about 2.3–2.8 minutes per run, from the recorded wall times)
python exp1_matched_seeds.py --seeds 42 7 99

# Classical preprocessing (B107)
python exp2_preprocessing_ablation.py --seed 42     # see overwrite warning below
python exp2b_preprocessed_seeds.py --seed 7
python exp2b_preprocessed_seeds.py --seed 99

# Q109 (direct, 4-12-1 head), one seed per call
python param_check_109.py                            # asserts 109 parameters
python exp3_direct109_seed.py --seed 42              # likewise 7 and 99

# Aggregate the 2x2 comparison (population SD)
python exp2_full_summary.py

# General QAPINN entry point
python main_b.py --encoding amplitude --match_model_a --run_name amplitude_matched_budget
```

The last command is my reconstruction from the code and the metrics file name. It would give the 85-parameter amplitude QAPINN with the full schedule and the output path `amplitude_matched_budget_metrics.json`. The run log now confirms that the QAPINN used the full nominal schedule, but I cannot confirm that this exact command was used to launch the original run, or establish its random seed. The commands and budgets for the `amplitude_seed7`, `amplitude_seed99` and `preprocessed_amplitude*` runs are not recorded either. QAPINN runs are slow: the Q85 matched-budget run recorded 6,913.9 seconds, about 1.9 hours.

**Overwrite warnings:**

- `exp2_preprocessing_ablation.py` does not put the seed in the model name and always rewrites `outputs/metrics/exp2_2x2_summary.json`, so running it with `--seed 7` overwrites the seed-42 B107 outputs. `exp2b_preprocessed_seeds.py` uses seed-specific names.
- `main_a_matched.py` and `main_b.py` write to names derived from `MODEL_NAME` (use `--run_name` with `main_b.py`). `train.py` deletes an existing loss-history CSV at the start of a fresh run, and checkpoints are overwritten.
- `exp2_full_summary.py` overwrites `exp2_2x2_summary_3seed.json`.

I re-ran classical A85 with seed 42 and reproduced its metrics exactly using CPU and float32. I have not performed the same check for the QAPINN runs.

**Outputs** go to `outputs/`: `metrics/` (one JSON per run, plus `exp1_matched_seeds_summary.{json,csv}`, `exp2_2x2_summary.json` and `exp2_2x2_summary_3seed.json`), `figures/<MODEL_NAME>/` (heatmap, snapshots, loss history and Fourier spectrum per run), `logs/`, `checkpoints/`, and `reference/burgers_reference.npz` (the cached reference solution). `spectral_comparison.py` writes `outputs/figures/spectral_comparison_all_models.png`.

## Repository layout

```text
config.py  config_a_matched.py  config_a_matched_107.py  config_a_preprocessed_107.py
config_b.py  config_b_direct_109.py
model.py  model_b.py  model_a_preprocessed.py
train.py  evaluate.py  visualize.py  sampling.py  reference_solution.py  pinn_losses.py  utils.py
main.py  main_a_matched.py  main_a_matched_107.py  main_b.py  ablation_runner.py
exp1_matched_seeds.py  exp2_preprocessing_ablation.py  exp2b_preprocessed_seeds.py
exp2_full_summary.py  exp3_direct109_seed.py  param_check_109.py  spectral_comparison.py
outputs/{checkpoints,figures,logs,metrics,reference}/
report/  presentation/
requirements.txt  README.md
```

`ablation_runner.py` runs the encoding, qubit-count, depth and entanglement ablations from the WISER stage. I did not re-read `main.py`, `main_a_matched_107.py`, `ablation_runner.py` or `spectral_comparison.py` while preparing this README, so I have not described them in detail.

## References

- Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). Physics-informed neural networks. *Journal of Computational Physics*, 378, 686–707.
- Rahaman, N., et al. (2019). On the spectral bias of neural networks. *ICML*.
- Schuld, M., Sweke, R., & Meyer, J. J. (2021). Effect of data encoding on the expressive power of variational quantum-machine-learning models. *Physical Review A*, 103, 032430.
- Wang, S., Teng, Y., & Perdikaris, P. (2021). Understanding and mitigating gradient pathologies in physics-informed neural networks. *SIAM Journal on Scientific Computing*, 43(5), A3055–A3081.
- McClean, J. R., et al. (2018). Barren plateaus in quantum neural network training landscapes. *Nature Communications*, 9, 4812.

## Licence

There is currently no licence file in this repository, so no licence is granted or implied.

---

## Appendix: reference-solution self-convergence check and spectral energy share

I ran these outside the repository's own scripts (SciPy 1.18.1). The script is not part of the repository; I reproduce it below so the numbers can be re-derived. The stored `burgers_reference.npz` was not what I used. The nx = 401 solution here is a re-computation that I assume, but have not verified, matches it. This is not repository-reproducible evidence and should not be read as validation of the stored reference.

**Self-convergence.** I re-implemented the method of `reference_solution.py` (interior-node central differences, zero Dirichlet boundaries, SciPy BDF, rtol 1e-8, atol 1e-10, tridiagonal Jacobian sparsity) and ran it at nx = 401 (the repository grid) and at nx = 801, 1,601 and 3,201, each with 201 output times on [0, 1]. I restricted each fine solution to the 401 coarse nodes by taking every k-th node, k = (nx − 1)/400, so both solutions share the same 401 × 201 points. The errors are: global relative L2 = ‖U₄₀₁ − U_fine‖₂ / ‖U_fine‖₂ over all 80,601 points; shock-region relative L2 = the same restricted to |x| < 0.1 and t > 0.6 (3,200 points, the mask `evaluate.py` uses); and the maximum absolute difference.

| Fine grid | k | Global rel. L2 | Shock-region rel. L2 | Max abs difference |
|---|---:|---:|---:|---:|
| 801 | 2 | 0.73% | 2.03% | 0.099 |
| 1,601 | 4 | 0.88% | 2.45% | 0.117 |
| 3,201 | 8 | 0.91% | 2.55% | 0.121 |

This is self-convergence of one discretisation, not an error against an exact solution. The differences grow slightly with refinement before levelling off, and I made no analytic comparison. It also assumes my transcribed solver matches the repository module.

**Spectral share.** The amplitude is a_k = |rfft(U[t = 1])_k| on the 401-node solution (201 bins, f_k = `rfftfreq(401, 0.005)`). The energy share is Σ over f ≤ 10 of a_k² divided by Σ of a_k² over all bins including DC, which gives 0.9875. The amplitude-norm share, ‖a_{f≤10}‖ / ‖a‖, is 0.9937.

```python
import math, numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import diags
nu = 0.01/math.pi
def solve(nx, nt=201):
    x = np.linspace(-1, 1, nx); dx = x[1]-x[0]; te = np.linspace(0, 1, nt)
    def rhs(t, ui):
        u = np.zeros(nx); u[1:-1] = ui
        return -u[1:-1]*(u[2:]-u[:-2])/(2*dx) + nu*(u[2:]-2*u[1:-1]+u[:-2])/dx**2
    n = nx-2
    s = solve_ivp(rhs, (0, 1), -np.sin(math.pi*x)[1:-1], method="BDF", t_eval=te,
                  jac_sparsity=diags([1., 1., 1.], [-1, 0, 1], shape=(n, n)), rtol=1e-8, atol=1e-10)
    U = np.zeros((nt, nx)); U[:, 1:-1] = s.y.T
    return x, te, U
x, t, U = solve(401)
X, T = np.meshgrid(x, t); mask = (np.abs(X) < 0.1) & (T > 0.6)
for nx in (801, 1601, 3201):
    Uf = solve(nx)[2][:, ::(nx-1)//400]
    d = U - Uf
    print(nx, np.linalg.norm(d)/np.linalg.norm(Uf),
          np.linalg.norm(d[mask])/np.linalg.norm(Uf[mask]), np.abs(d).max())
amp = np.abs(np.fft.rfft(U[-1])); f = np.fft.rfftfreq(401, d=x[1]-x[0])
print((amp[f <= 10]**2).sum()/(amp**2).sum(), np.linalg.norm(amp[f <= 10])/np.linalg.norm(amp))
```
