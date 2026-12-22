# Privacy-Preserving Federated Autoencoder for ECG Anomaly Detection on Edge Devices

[![tests](https://github.com/kardakyol/ecg-federated-ae/actions/workflows/tests.yml/badge.svg)](https://github.com/kardakyol/ecg-federated-ae/actions/workflows/tests.yml)
[![arXiv](https://img.shields.io/badge/arXiv-2606.11556-b31b1b.svg)](https://arxiv.org/abs/2606.11556)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

This repository accompanies the paper *"Privacy-Preserving Federated
Autoencoder for ECG Anomaly Detection on Edge Devices"*
([arXiv:2606.11556](https://arxiv.org/abs/2606.11556)), accepted at FLTA 2026.

It implements an end-to-end pipeline that combines (i) federated learning
across ten simulated hospital clients, (ii) client-side differential privacy
via DP-SGD with a Rényi-DP accountant, and (iii) INT8 post-training
quantization benchmarked on a Raspberry Pi 4. Three autoencoder families are
evaluated under a shared interface: `VanillaAE`, `ConvAE`, and `VAE`.

### Results at a glance

| Model       | AUROC, federated  | Size, FP32 → INT8   | Raspberry Pi 4 latency, FP32 → INT8 |
| ----------- | ----------------- | ------------------- | ----------------------------------- |
| `ConvAE`    | **0.782 ± 0.004** | 5.71 → **2.76 MB**  | 16.9 → **14.1 ms**                  |
| `VAE`       | 0.761 ± 0.005     | 8.30 → 3.87 MB      | 21.0 → 16.6 ms                      |
| `VanillaAE` | 0.648 ± 0.000     | 48.07 → 12.07 MB    | 45.2 → 25.2 ms                      |

AUROC on PTB-XL with ten clients, mean ± std over three seeds (Table V); size
and single-recording CPU latency (Table III). Numbers are from the arXiv
version. `ConvAE` is the d=128 variant in Table V and the d=32 variant in
Table III.

* INT8 quantization changes AUROC by at most 0.001 in Table III.
* DP-SGD is the expensive part: it lowers AUROC to between 0.61 and 0.64
  (Table IV), depending on the budget.
* The sizes in Table III are checked by the test suite
  (`tests/test_quantisation.py`).

---

## 1. Repository Structure

```
ecg-federated-ae/
├── configs/              # Hyperparameter dataclasses (AEConfig, VAEConfig)
├── data/                 # Preprocessed PTB-XL splits (not tracked in git)
├── evaluation/           # Metrics, ROC/PR plots, compute-cost utilities
├── fl/                   # Flower client/server, FedAvg strategy, model factory
├── models/               # VanillaAE, ConvAE, VAE, shared BaseAutoencoder
├── privacy/              # Opacus DP-SGD wrapper (Rényi-DP accountant)
├── quantisation/         # INT8 post-training quantization + Pi 4 benchmarking
├── scripts/              # Top-level entry points (preprocessing, training, eval)
├── tests/                # Unit tests: metrics, VAE, partitioning, FedAvg, INT8
├── training/             # Centralised training loops and ablations
├── utils/                # Dataset loaders, reproducibility helpers, CSV logger
├── LICENSE
├── pyproject.toml
├── requirements.txt
└── README.md
```

The code follows a strict separation between (a) **architecture-agnostic
plumbing** in `fl/`, `privacy/`, `quantisation/`, and `evaluation/`, and
(b) **architecture-specific code** in `models/`, `configs/`, and `training/`.
All three autoencoders share a single `BaseAutoencoder` interface
(`models/base.py`), which is what allows the same Flower client, the same
Opacus DP-SGD wrapper, and the same INT8 PTQ pipeline to operate on every
variant unmodified, a property the paper relies on in §IV.B.

---

## 2. Installation

Tested with Python 3.10-3.12 on Linux (CUDA 11.8 / 12.1) and macOS
(CPU / MPS). Edge benchmarking targets Raspberry Pi 4 (AArch64,
Ubuntu Server 22.04).

```bash
git clone https://github.com/kardakyol/ecg-federated-ae.git
cd ecg-federated-ae

# Recommended: isolated environment
python -m venv .venv
source .venv/bin/activate

# Install with all optional extras (FL + DP + quantization + edge)
pip install -e ".[all]"

# Or pin to the exact versions used in the paper
pip install -r requirements.txt
```

Optional extras can also be installed individually:

| Extra      | Provides                              | Required for                |
| ---------- | ------------------------------------- | --------------------------- |
| `fl`       | `flwr[simulation]`                    | Flower-based FL experiments |
| `dp`       | `opacus`                              | DP-SGD experiments          |
| `quant`    | `onnxruntime`, `psutil`               | INT8 quantization pipeline  |
| `edge`     | `ptflops`                             | FLOPs / edge cost reporting |
| `dev`      | `pytest`, `pytest-cov`                | Running the test suite      |

---

## 3. Data

The pipeline operates on the publicly available **PTB-XL v1.0.3** dataset
(Wagner et al., *Scientific Data*, 2020), distributed via PhysioNet under the
Open Data Commons Attribution License v1.0. The dataset is **not redistributed
in this repository**; users must download it from PhysioNet directly.

### 3.1 Download and preprocess

```bash
# Step 1. Download PTB-XL into data/ptb-xl-raw/ (≈ 1.7 GB at 100 Hz)
#   See: https://physionet.org/content/ptb-xl/1.0.3/

# Step 2. Run the preprocessing pipeline. Applies a 4th-order zero-phase
#         Butterworth bandpass (0.05-45 Hz) per §IV.A of the paper, a
#         patient-level 70/15/15 split (seed 42), and per-lead min-max
#         scaling fitted on the training split only.
python scripts/preprocess_ptbxl.py \
    --raw_dir data/ptb-xl-raw \
    --output_dir data/ptb-xl \
    --seed 42

# Step 3. Apply per-lead z-score normalization (see §3.2). All experiments
#         in the paper read from data/ptb-xl-zscore.
python scripts/fix_normalization.py \
    --data_dir   data/ptb-xl \
    --output_dir data/ptb-xl-zscore
```

Each step writes six `.npy` files (`{train,val,test}_{signals,labels}.npy`)
with signals shaped `(N, 12, 1000)` in `float32`.

After preprocessing, the training set is filtered to the **6,294
normal-only records** described in §IV.A of the paper.

### 3.2 Normalization

`scripts/fix_normalization.py` computes per-lead mean and standard deviation
from the **training split only** (matching the "training-set statistics
only" wording in §IV.A), applies the resulting z-score transform to all
three splits, persists the fitted statistics as `norm_means.npy` /
`norm_stds.npy` for downstream inference, and copies any existing subclass
labels and client splits across to the new directory. Because min-max
scaling and z-score normalization are both per-lead affine maps, the
two-step result is identical to applying z-score normalization to the
filtered signals directly. The statistics are computed on the pooled
training data before client partitioning, a preprocessing assumption stated
in §IV.A of the paper.

Several scripts default to the min-max directory `data/ptb-xl`; pass
`--data_dir data/ptb-xl-zscore` explicitly, as in the commands below.

### 3.3 Quick smoke-test without PTB-XL

Every training script accepts `--synthetic`, which substitutes a small
randomly generated tensor for PTB-XL. This is useful for verifying that the
pipeline runs end-to-end on a new machine before downloading the real
dataset.

---

## 4. Reproducing the Paper

The experiments are organized to mirror the paper's evaluation axes
(centralized baseline → Dirichlet client partitioning → federated learning
→ differential privacy → edge quantization → component ablation).

Two federated protocols are used, as described in §IV.A of the paper: the
architecture comparison (Table V) runs R=50 rounds of E=5 local epochs on an
IID equal-size client split over seeds {42, 123, 456}, and the privacy sweep
and component ablation (Tables IV and VI) run R=100 rounds of E=1 local
epoch on the Dirichlet partition of §4.2 over seeds {42, 123}.

### 4.1 Centralised baseline (Table V, "Central.")

```bash
# Three seeds (42, 123, 456) for ConvAE and VanillaAE
python scripts/train_baseline.py --model conv_ae    --data_dir data/ptb-xl-zscore --all_seeds
python scripts/train_baseline.py --model vanilla_ae --data_dir data/ptb-xl-zscore --all_seeds

# Centralised VAE (separate entry point due to KL annealing schedule and
# the ReduceLROnPlateau scheduler). --data_dir is required: the script
# defaults to the min-max directory.
python scripts/run_vae_baseline.py --data_dir data/ptb-xl-zscore
```

The centralized VAE sweeps β ∈ {0.1, 0.5, 1.0}; the paper uses β=0.5
(Table V; Table VI, Cfg. 1).

### 4.2 Non-IID Dirichlet partitioning across K=10 clients

The paper allocates the 6,294 normal training samples across K=10 clients
via a Dirichlet draw (α=0.5), producing the 75.7× volume disparity reported
in §IV.A and §V. This step writes per-client index files
(`data/ptb-xl-zscore/client_splits/client_{id}_indices.npy`) that are
consumed by `fl/flower_server.py` (§4.4). `run_federated.py` (§4.3)
instead draws its own IID split.

```bash
python scripts/partition_clients.py \
    --data_dir    data/ptb-xl-zscore \
    --num_clients 10 \
    --alpha       0.5 \
    --seed        42
```

### 4.3 Federated learning: architecture comparison (Table V, "Fed.")

The architecture comparison uses K=10 clients on an IID equal-size split,
R=50 rounds, E=5 local epochs, fixed-rate Adam, and seeds {42, 123, 456}, matching the "Federated
learning" paragraph of §IV.A and the "Implementation" paragraph of §V.

`run_federated.py` implements the FedAvg aggregation rule of Eq. (1)
directly against the Flower client/server interfaces in `fl/`, and is the
path used to produce Table V. The privacy sweep and component ablation
(§4.4 and §4.6) run through `fl/flower_server.py`. `run_federated.py`
draws an IID equal-size split internally (`partition_iid`), whereas
`fl/flower_server.py` reads the Dirichlet index files written by §4.2.

```bash
# Architecture comparison (Table V)
python scripts/run_federated.py --model conv    --data_dir data/ptb-xl-zscore
python scripts/run_federated.py --model vanilla --data_dir data/ptb-xl-zscore
python scripts/run_federated.py --model vae     --data_dir data/ptb-xl-zscore

# Optional: Flower-simulation backend for cross-checking.
python scripts/run_federated.py --model conv --data_dir data/ptb-xl-zscore --use-flower
```

### 4.4 Differential privacy sweep (Table IV, Fig. 2, Fig. 3)

The ε ∈ {1, 4, 8, 24, ∞} sweep runs through `fl/flower_server.py` under the
second protocol (R=100, E=1, seeds {42, 123}), for both `vae` and `conv` and
for both FP32 and INT8 precision:

```bash
# One configuration; repeat for --model {vae, conv},
# --epsilon {1, 4, 8, 24, inf} and --precision_type {fp32, int8}
python fl/flower_server.py --model vae --alpha 0.5 --epochs 1 --rounds 100 \
    --clients 10 --epsilon 4 --precision_type fp32 --seed 42
# Repeat each configuration with --seed 123. Results are appended to
# outputs/ablation_results.csv.
```

DP-SGD uses the Opacus `PrivacyEngine` wrapper in `privacy/dp_sgd.py`, with
δ fixed to 10⁻⁵ and the noise multiplier σ calibrated per client in
`fl/flower_client.py` via the Opacus Rényi-DP accountant. The privacy unit
is one ECG recording (example-level DP), per the threat model in §VI of the
paper. The `int8` runs at ε=∞ provide the federated FP32 → INT8 comparison
shown in Fig. 2.

### 4.5 INT8 post-training quantization (Table III)

```bash
# Quantize all three architectures and write the cost CSV
python -m quantisation.ptq --model all --seed 42 --output outputs/quantisation_results.csv
```

The script measures FP32 / INT8 model size, FLOPs (via `ptflops`), and CPU
latency. Dynamic PTQ quantizes the fully-connected layers; convolutional
layers remain in FP32 at inference (§IV.A). INT8 FLOPs are reported equal to
FP32, since PTQ does not change the architecture. Because size, FLOPs, and
latency depend only on the architecture, the script instantiates each model
with random weights and synthetic inputs; detection quality under INT8 is
evaluated in the federated runs of §4.4. The ConvAE benchmarked in Table III
is the d=32 variant, as stated in the table caption.

Raspberry Pi 4 latencies in Table III are obtained by running the same
script directly on the device. Energy figures in the paper are computed
analytically as *E = P × t<sub>inf</sub>* with *P ≈ 4.0 W* sustained CPU
load (footnote 1 of §VII.A); direct wattmeter validation is listed as
future work in §VIII.B.

### 4.6 Component ablation (Table VI)

The seven-configuration ablation (FL × DP × INT8) combines the centralized
VAE baseline of §4.1 (Cfg. 1) with the federated FP32 and INT8 VAE runs of
§4.4 at ε ∈ {∞, 4, 1} (Cfgs. 2-7), and is regenerated by:

```bash
python scripts/run_evaluation.py --results outputs/ablation_results.csv --compute_costs
```

Note that Tables IV and VI use two seeds {42, 123} rather than three, as
documented in §VIII.B of the paper.

### 4.7 Bottleneck ablation (paper §V, "Implementation" paragraph)

Used to justify the *d=128* bottleneck choice for ConvAE referenced in §V
(ConvAE AUROC scales monotonically from 0.653 at d=8, through 0.715 at d=32,
to 0.771 at d=128):

```bash
python -m training.ablation_bottleneck --model conv_ae --data_dir data/ptb-xl-zscore
```

The federated VAE uses the architecture default *d=32*, declared in
`configs/vae_config.py` and used unchanged in §VII.C and Table VI.

### 4.8 Scripts not used in the paper

The following scripts are retained for reference but do not produce any
result reported in the paper:

* `scripts/extract_subclass_labels.py`, `scripts/run_perclass_breakdown.py`,
  and `training/ablation_perClass.py` (per-class analysis). The subclass
  labels are derived from PTB-XL's `strat_fold` split rather than the
  patient-level split of §3.1, so they do not align with the test set used
  in the paper.
* `scripts/preprocess_raw.py`, an alternative preprocessing pipeline that
  writes to `data/ptb-xl-clean` with different split sizes.
* `scripts/res_conv_ae.py`, `scripts/resconvae_max_auroc.py`, and
  `scripts/convae_ablation.py`, exploratory experiments.

---

## 5. Reproducibility

* The project-wide seed list is fixed in `utils/reproducibility.py`:
  `SEEDS = [42, 123, 456]`. `set_seed()` fixes Python, NumPy, and PyTorch
  (CPU + CUDA) RNGs and disables cuDNN nondeterminism.
* Exact bit-level reproducibility under Opacus and the Flower simulation
  backend is **not** guaranteed across CUDA versions; results in the paper
  are reported as mean ± std over the seeds stated for each experiment
  (three for the architecture comparison, two for the privacy sweep and
  ablation) for that reason.
* The patient-level 70/15/15 split is deterministic in PTB-XL `patient_id`
  given `--seed 42`.
* All result CSVs are written under `outputs/` and consumed by
  `scripts/run_evaluation.py` to produce the figures and tables. The CSV
  logger appends to existing files, so re-running a configuration adds rows
  rather than replacing them; clear `outputs/` before a fresh reproduction.
* With at most n=3 seeds per configuration, formal nonparametric
  significance testing is uninformative (the minimum achievable Wilcoxon
  signed-rank p-value is 0.25); the paper therefore reports mean ± std and
  relies on effect-size magnitude, as discussed in §VIII.B.
* The architecture comparison (Table V; R=50, E=5) and the privacy sweep and
  ablation (Tables IV and VI; R=100, E=1) use different federated
  protocols and client partitions (IID vs. Dirichlet), so their absolute
  values are not directly comparable (§VII.C).

---

## 6. Mapping from Paper to Code

| Paper artifact                               | Script / module                                  |
| -------------------------------------------- | ------------------------------------------------ |
| §IV.A Pipeline (Fig. 1 stages)               | `scripts/preprocess_ptbxl.py` → `scripts/fix_normalization.py` → `scripts/partition_clients.py` → `scripts/run_federated.py` / `fl/flower_server.py` → `quantisation/ptq.py` |
| §IV.A z-score normalization                  | `scripts/preprocess_ptbxl.py` → `scripts/fix_normalization.py` |
| §IV.B `BaseAutoencoder` interface            | `models/base.py`, `models/{vanilla_ae,conv_ae,vae}.py` |
| §V Dataset (PTB-XL one-class framing)        | `scripts/preprocess_ptbxl.py`                    |
| §V Dirichlet (α=0.5) non-IID partition       | `scripts/partition_clients.py` (run before §4.4) |
| §VI Threat model (DP scope, privacy unit)    | `privacy/dp_sgd.py`; see §9 of this README       |
| Table III INT8 PTQ + Pi 4 latency            | `quantisation/ptq.py`                            |
| Fig. 2 FP32 → INT8 transition (federated)    | `fl/flower_server.py` (`--precision_type fp32` / `int8`) |
| Fig. 3, Table IV DP ε-sweep                  | `fl/flower_server.py` + `privacy/dp_sgd.py`      |
| Table V Architecture comparison (central./fed.) | `scripts/train_baseline.py`, `scripts/run_vae_baseline.py`, `scripts/run_federated.py` |
| Table VI Component ablation (FL × DP × INT8) | `scripts/run_evaluation.py` (consumes CSVs from above) |

---

## 7. Edge Deployment (Raspberry Pi 4)

The INT8 models produced by `quantisation/ptq.py` are PyTorch-native
and run unmodified on AArch64. The reference deployment uses:

* Raspberry Pi 4 Model B, 4 GB RAM
* Ubuntu Server 22.04 LTS (64-bit)
* Python 3.10, PyTorch 2.x (CPU build, AArch64 wheels)
* Sustained CPU governor; thermal throttling disabled during measurement

Latency figures in Table III are mean ± std over the three project seeds
(per the table caption in §VII.A). Energy figures are estimated
analytically from sustained power draw; the paper flags direct wattmeter
validation as future work (§VIII.B).

---

## 8. Tests

```bash
pytest tests/                                       # runs on a CPU in seconds, no dataset needed
pytest tests/ --cov=. --cov-report=term-missing     # with coverage
```

| File                         | What it checks                                                        |
| ---------------------------- | --------------------------------------------------------------------- |
| `tests/test_smoke.py`        | Dataset loaders, metrics, result logging, the shared model interface  |
| `tests/test_vae.py`          | VAE shapes, loss terms, gradients, anomaly scoring, parameter exchange |
| `tests/test_federated.py`    | IID and Dirichlet partitions, FedAvg weights, one full round          |
| `tests/test_quantisation.py` | INT8 sizes of Table III, which layers are quantized, output agreement |

GitHub Actions runs the suite on every push to `main`.

---

## 9. Threat Model and Privacy Scope

The deployed mechanism is **example-level differential privacy at the
client**. The privacy unit is a single ECG recording. Reported ε values
are the target budgets passed to each client, with δ=10⁻⁵; see
`fl/flower_client.py` for how the noise multiplier is derived from them.

The aggregation server is honest-but-curious; secure aggregation,
Byzantine robustness, and colluding-majority reconstruction are
**out of scope** and discussed as future work. The full threat matrix is
given in §VI of the paper: the curious server, curious client, network
observer, membership-inference attacker, and gradient-inversion attacker
are mitigated up to the (ε, δ) budget, while Byzantine clients, colluding
majorities, and query-time attackers on the deployed edge model are out of
scope.

---

## 10. License and Citation

This source code is released under the MIT License (see `LICENSE`). The
PTB-XL dataset retains its original
[ODC-BY 1.0 license](https://physionet.org/content/ptb-xl/1.0.3/).

If you use this code, please cite:

```bibtex
@inproceedings{akyol2026privacy,
  title     = {Privacy-Preserving Federated Autoencoder for {ECG} Anomaly Detection on Edge Devices},
  author    = {Akyol, Kaan Arda and Szel{\k{a}}g, Jakub Kacper and Abadi, Aydin and
               Alghamdi, Maha and Albalawi, Ghadah and Kaleelullah, Ghouse Ibrahim and
               Tutus, Hilal and {Al Subaiei}, Sarah and Kapse, Shardul and
               Raheeb, Syed Mohammed and Ahmed, Mujeeb and Ullah, Rehmat},
  booktitle = {Proceedings of the 4th International Conference on Federated Learning Technologies and Applications (FLTA)},
  year      = {2026}
}
```
