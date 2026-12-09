# MCMamba3D — Weekly Resource Budget & Lab Protocol

## 1. Hardware & Time Constraints

| Resource | Specification / Availability | Role in Workflow |
|---|---|---|
| Personal Workstation | MacBook Air M5 | Code authoring, unit tests, CPU math checks, documentation, Git management, result analysis |
| Personal Research Time | **3 hours / day** (**21 hours / week**) | Dedicated to offline engineering, test writing, paper drafting, and experiment prep |
| Research GPU | NVIDIA RTX 3070 Ti (**8 GB VRAM**), Windows lab workstation | Numerical stability tests, VRAM benchmarks, training, sliding-window validation/testing |
| Lab GPU Access Window #1 | **Saturday, 1:00 PM – Sunday, 1:00 AM** (`Asia/Dhaka`, 12 hours) | Primary training & evaluation block |
| Lab GPU Access Window #2 | **Monday, 1:00 PM – Tuesday, 1:00 AM** (`Asia/Dhaka`, 12 hours) | Primary training & evaluation block |
| Total Weekly GPU Access | **24 hours / week** | Strictly reserved for GPU-dependent execution |

---

## 2. Work Partitioning Strategy

### Offline CPU Days (MacBook Air M5 — 21 hrs/week)
- Write and run CPU unit tests (masking invariants, `mod_ctx` shapes/edge cases, loss terms, scheduler/checkpoint round-trips, synthetic tiny-volume end-to-end tests).
- Prepare dataset integrity & split audit scripts.
- Prepare deterministic CLI flags, JSON config logging, and unified evaluation scripts.
- Analyze exported CSVs, run statistical tests (Wilcoxon signed-rank), and update `EXPERIMENT_REGISTRY.md` / `RESEARCH_LOG.md`.
- **Prohibited on MacBook:** GPU-intensive 3D training, downloading large datasets or checkpoints.

### Lab GPU Sessions (RTX 3070 Ti — 24 hrs/week)
- **Zero-waste policy:** Never write or debug basic Python syntax during lab hours. All code must pass CPU unit tests *before* Saturday/Monday 1:00 PM.
- **Priority allocation inside 24h GPU budget:**
  1. Dataset & baseline checkpoint audit + SHA-256 verification (first session only).
  2. Short numerical stability & VRAM/throughput smoke tests (15–30 min).
  3. Matched-budget controlled training runs (`E00`, `E02`, `E07`, `E12` pilots first).
  4. Unified 15-subset Dice + HD95 validation evaluation.
  5. Locked final test evaluation (`split="test"`) only after model selection is frozen.

> [!NOTE]
> Actual training durations per epoch for v1.1 clean runs will be recorded after the first lab timing benchmark (`TBD` — not fabricated).

---

## 3. Lab-Session Preparation Checklist

Complete every item **before** arriving at the Saturday or Monday 1:00 PM lab session:

- [ ] Pull latest `research/v1.1` branch cleanly onto the lab workstation.
- [ ] Run CPU unit tests (`pytest` / smoke suite) on MacBook before leaving; verify zero failing tests.
- [ ] Prepare exact queued command list (CLI flags, `--exp_name`, `--seed`, output paths) in a ready-to-paste runbook.
- [ ] Verify backup plan for checkpoints (`best_model.pt`, `last_model.pt`, `config.json`, `train_log.csv`) and lightweight CSV artifacts to sync back to Git.
- [ ] On first upcoming lab session ONLY:
  - [ ] Inspect `D:\USER2\backups\mcmamba3d_base\final_ep33\best_model.pt` and `checkpoints/mcmamba3d_base/train_log.csv` (record SHA-256, epoch, exact log rows).
  - [ ] Run dataset & `splits.json` integrity audit on `C:\USER2\datasets\BraTS2023_proc` and `D:\USER2\backups\BraTS2023_raw`.
  - [ ] Resolve the 989 vs. 1,251 case-count question with exact folder/file counts.
  - [ ] Confirm RTX 3070 Ti PyTorch/CUDA version and run updated `bfloat16` VRAM + throughput check (`96^3`).
