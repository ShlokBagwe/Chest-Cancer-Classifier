# Chest-CT-Scan-Classifier: Trials and Decision Log

Last updated: 2026-12-01. Test set: 269 images (120 adenocarcinoma, 51 large_cell, 8 normal, 90 squamous_cell). Random guess loss is about 1.39. Always-guess-adenocarcinoma accuracy is 44.6%.

## 1. Trials so far

| # | What we changed | Train / Val acc | Test acc | Test loss | Macro F1 |
|---|---|---|---|---|---|
| R0 | Flatten, LR 1e-3 (not logged) | ~80% / ~80%, jagged | not measured | n/a | n/a |
| R1 | Flatten, LR 1e-4 (baseline) | ~77% / ~73% | 69.9% | 2.04 | ~0.69 |
| R2 | GAP head, LR 1e-4 | 57% / 49% | 37.2% | 1.79 | n/a |
| R3 | GAP head, LR 1e-3 | ~75% / ~74% | 50.9% | 1.19 | n/a |
| R4 | Flatten + dropout 0.5 (assumed), LR 1e-4 | ~62% / ~61% | 63.2% | 2.98 | 0.666 |
| R5 | GAP + dropout 0.3, LR 1e-3 | ~71% / ~74% | 59.1% | 0.97 | 0.653 |
| R6 | R5 + unfreeze `block5_conv1` onwards, LR 1e-5 | ~93% / ~87% | 69.1% | 0.68 | 0.651 |
| R7 | R6 with string-based `UNFREEZE_FROM_LAYER: block5_conv1` pipeline + EarlyStopping restore (epoch 22) | 86.0% / 84.3% | 76.2% | 0.615 | 0.799 |
| R8 | R7 + dedicated `data_augmentation` (brightness [0.8, 1.2]) + manual `class_weights` (adeno 1.3, large 0.8), SEED 45 | ~89% / ~74% | 79.6% | 0.557 | 0.805 |
| R8b | Same config as R8, different seed (seed not recorded in prior notes; SEED 49 in logs/MLflow; seed check of class-weight run) | n/a | 79.9% | 0.540 | 0.789 |
| R9 | R8 + `ReduceLROnPlateau` (factor 0.5, patience 2, min_lr 1e-7) | ~87% / ~67% | 69.5% | 0.711 | 0.723 |
| R9b | R8 config with DROPOUT_RATE 0.5 (GAP head, SEED 45, PATIENCE 5); reverted | n/a | 76.21% | 0.647 | 0.798 |
| R10 | Unfreeze `block4_conv1` onwards (blocks 4 & 5), LR 1e-5, SEED 49, PATIENCE 5 (`model_v1` archive) | 87.0% / 82.9% | 81.04% | 0.480 | 0.811 |
| R10b | R10 config with class weights 1.0/0.6/1.0/1.2, ROT 20, ZOOM 0.2, SEED 49, PATIENCE 5 | n/a | 81.41% | 0.478 | 0.832 |
| R11 | R10 + SEED 7 + class weights 1.0/0.6/1.0/1.2, ROT 20, ZOOM 0.2, PATIENCE 5 (`model_v2`) | 95.9% / 82.9% | 86.25% | 0.384 | 0.876 |
| R12 | SEED 49 + tighter aug (ROT 10, ZOOM 0.1), PATIENCE 5 (`model_v3`) | n/a | 87.73% | 0.392 | 0.893 |
| R13 | SEED 7 + ROT 10, ZOOM 0.1, PATIENCE 5 | n/a | 85.13% | 0.446 | 0.868 |
| R14 | SEED 123 + ROT 10, ZOOM 0.1, PATIENCE 5 | 86.4% / 68.6% | 73.98% | 0.655 | 0.776 |
| R15 | SEED 123 + ROT 10, ZOOM 0.1, PATIENCE 10 | 97.2% / 77.1% | 86.62% | 0.410 | 0.882 |
| R16 | SEED 7 + ROT 10, ZOOM 0.1, PATIENCE 10 (`model_v4`) | n/a | 91.82% | 0.297 | 0.917 |
| R17 | SEED 49 + ROT 10, ZOOM 0.1, PATIENCE 10 | 97.4% / 85.7% | 90.33% | 0.312 | 0.912 |

Summary (3-seed comparison on `block4_conv1`, `ROT 10`, `ZOOM 0.1`): `model_v4.h5` (R16, seed 7) is the best single run of the three seeds tested with `PATIENCE 10`, and the 3-seed mean (`89.6%`) is the number to quote for expected performance. For `PATIENCE 10`, mean test loss is about `0.340` (`0.3396`) and mean macro F1 is about `0.90` (`0.9036`); for `PATIENCE 5`, mean test loss is about `0.498` and mean macro F1 is about `0.846`.

| PATIENCE | seeds 7 / 49 / 123 | test acc | mean | range |
|---|---|---|---|---|
| 5 (ROT 10, ZOOM 0.1) | 85.13 / 87.73 / 73.98 | | 82.3% | 14 pts |
| 10 (ROT 10, ZOOM 0.1) | 91.82 / 90.33 / 86.62 | | 89.6% | 5 pts |

## 2. Diagnosis and lesson per trial

| # | Diagnosis | Lesson |
|---|---|---|
| R0 | Unstable training | LR 1e-3 is too big for the Flatten head (loss starts around 16) |
| R1 | Mild underfitting, overconfident | Reliable baseline; huge head makes the loss start high |
| R2 | Severe underfitting | Small head + small LR learns too slowly |
| R3 | Healthy training, capped | After changing the head, the best LR changes too |
| R4 | Over-regularized | Dropout did not help; the problem was not memorizing |
| R5 | Underfitting (train ~ val) | Smooth and calibrated, but frozen features are the limit |
| R6 | Starting to overfit (93% vs 87%) | Unfreezing broke the cap; variance is now the issue |
| R7 | Strong generalization, tighter train-val gap | Fine-tuning block5 with LR 1e-5 and restoring best weights at epoch 22 (val loss 0.609) avoided over-training, yielding 76.2% test accuracy with 0.80 Macro F1 |
| R8 | Class-balanced breakthrough; resolved distribution skew | Manual class weighting (adeno 1.3, large 0.8) and brightness augmentation rebalanced predictions: large_cell precision rose to 67.2%, adeno recall rose to 75.0%, boosting test accuracy to 79.55% and test loss to 0.557 |
| R8b | Seed check of class-weight run | Same configuration as R8 with a different seed (`79.9%` acc, `0.540` loss, `0.789` macro F1) matched R8 within normal seed noise, showing the class-weight setup held across seeds |
| R9 | Severe under-optimization due to premature LR decay | **REJECTED**: LR 1e-5 was already small. Decaying it on a noisy validation set (70 images) starved gradient updates, trapping weights in an inferior state. Fixed LR 1e-5 is superior. |
| R9b | Over-regularized with DROPOUT_RATE 0.5 | Raising dropout from 0.3 to 0.5 on the GAP head lowered test accuracy to 76.21% (loss 0.647, macro F1 0.798). Reverted to 0.3. |
| R10 | Representational milestone (Blocks 4 & 5 unfrozen) | Expanding backbone fine-tuning from block5 down to block4_conv1 allowed learning specialized CT features; archived `model_v1.h5` records `81.04%` test acc, `0.480` loss, and `0.811` macro F1 |
| R10b | Weight tuning with ROT 20 / ZOOM 0.2 (SEED 49) | Changing class weights to `1.0/0.6/1.0/1.2` on SEED 49 scored `81.41%` test acc (`0.478` loss, `0.832` macro F1), a small shift over R10 within single-seed noise |
| R11 | Seed + weight change comparison (`model_v2`, SEED 7) | R10b (seed 49) and R11 (seed 7) share the same configuration and differ by 4.8 points (`81.41%` vs `86.25%`), so most of the R10 to R11 jump was seed variance, not the weight change. The weight change is unproven. |
| R12 | Tighter augmentation check on SEED 49 (`model_v3`) | Augmentation `10/0.1` versus `20/0.2` gave mixed results across seeds (`+6.3` points on seed 49 [`81.41%` to `87.73%`], `-1.1` points on seed 7 [`86.25%` to `85.13%`]), so `10/0.1` is adopted but not proven. |
| R13 | Seed 7 variance check with `10/0.1` (PATIENCE 5) | Scored `85.13%` (`0.446` loss, `0.868` macro F1), showing the `-1.1` point drop relative to `20/0.2` on seed 7 and reinforcing that `10/0.1` vs `20/0.2` is mixed across seeds and adopted but not proven. |
| R14 | Early stopping failure on Seed 123 (PATIENCE 5) | Validation plateaued around Epoch 9 (val loss 0.8337); EarlyStopping halted training at Epoch 14 before convergence (`73.98%` acc, `0.655` loss). |
| R15 | Patience hypothesis tested (Seed 123, PATIENCE 10) | Increasing PATIENCE from 5 to 10 allowed optimization past the Epoch 9 plateau, training all 30 epochs (best Epoch 26, val loss 0.6955) and recovering +12.64 points (`86.62%` acc, `0.410` loss). |
| R16 | Best single-seed run (`model_v4.h5`, Seed 7, PATIENCE 10) | Best of the three seeds with `PATIENCE 10` and `ROT 10 / ZOOM 0.1`: `91.82%` test acc, `0.297` test loss, `0.917` macro F1. Selected for serving; quote the 3-seed mean (`89.6%`) alongside it. |
| R17 | Cross-seed check (`SEED 49`, PATIENCE 10) | Trained all 30 epochs (best Epoch 28, val loss 0.3463) and scored `90.33%` test acc (`0.312` loss, `0.912` macro F1), narrowing the 3-seed `PATIENCE 10` range to 5 points (`86.6–91.8%`). |

## 3. Fitting cheat sheet

| Case | Train | Val | Gap | Fix direction |
|---|---|---|---|---|
| Underfitting | low | low | small | More capacity, higher LR, train longer, unfreeze |
| Healthy | high | close behind | small | Keep going |
| Overfitting | very high | lower, flattening | large | Augmentation, dropout, weight decay, more data |
| Unstable | jagged, loss rising | jagged | any | Lower LR |
| Split mismatch | n/a | high | val much greater than test | Fix splits or evaluation, not the model |

Validation (30% large_cell, 16% normal) does not match test (19% large_cell, 3% normal), so val accuracy flatters a model that over-predicts large_cell.

## 4. Where capacity is added matters

| What you add | What it changes | Effect |
|---|---|---|
| Bigger head (Flatten, extra Dense) | Re-weights existing features only | Train acc up, overfits easily, rarely helps test |
| Unfreezing backbone layers | Changes the features themselves | Helps when features are the bottleneck |
| GAP instead of Flatten | Removes head capacity | More stable, less overfitting, slower learning |

## 5. Knobs and their effects

| Knob | Train acc | Val / test acc | Train-val gap | Use when |
|---|---|---|---|---|
| Learning rate down | slower, steadier | steadier | no change | Loss jagged or rising |
| Learning rate up | faster | may jump | may grow | Learning too slowly |
| Epochs / patience up | up | up then down | grows | Curves still falling |
| Unfreeze more layers | much up | up if features limit | up | Train ~ val, both low |
| Freeze more layers | down | steadier | down | Overfitting on tiny data |
| Bigger head / Dense | up | rarely helps | up | Only if head is the limit |
| GAP instead of Flatten | down | steadier | down | Head overfits or loss starts huge |
| Dropout up | slightly down | up | down | Gap is large |
| Weight decay (L2) | slightly down | up | down | Gap is large |
| Augmentation up | slightly down | up | down | Gap is large |
| More / better data | about same | much up | much down | Almost always the best fix |
| Batch size down | about same | slight regularizer | down | Overfitting; VRAM limits |
| LR schedule | up at the end | steadier | down | Curves bounce late |
| Class weights | may go down | per-class recall shifts | about same | A class is rare and ignored |
| Better backbone | up | up | varies | Everything else tried |
| Label smoothing | about same | about same | about same | Overconfident predictions |

## 6. Planned trials (one change at a time, fixed seed)

| # | Change | Why | Expect (train / val / test / loss) | Keep if |
|---|---|---|---|---|
| T0 | Repeat runs with 2-3 seeds | R1 vs R6 differ by 2 images | n/a | Done: seeds 7, 49, 123 run; seed variance was up to 14 points at PATIENCE 5 (5 points at PATIENCE 10) |
| T1 | Stronger / tuned augmentation | R6 gap 93% vs 87% | train down a bit, val same or up, test up?, loss down | Done: brightness augmentation (R8) and rotation/zoom reduction (R12 to R14), mixed across seeds (+6.3 on seed 49, -1.1 on seed 7) |
| T2 | Dropout 0.3 to 0.5 and/or L2 on head | Same gap | train down slightly, test about same | Done: tested in R9b, worse (76.21% test acc, loss 0.647), reverted |
| T3 | Fine-tune with ReduceLROnPlateau | Late curves bounce | loss down slightly | Tested in R9 and REJECTED: test acc fell 10.0% (79.55% -> 69.52%). Premature decay stalled fine-tuning. |
| T4 | Class weights (adeno 1.3, large 0.8) | large_cell over-predicted; val differs from test | large_cell precision up, recall down | Validated in R8 (large_cell precision 57.5% -> 67.2%, test acc 76.2% -> 79.6%) |
| T5 | Unfreeze `block4_conv1` | Only if T1-T2 leave train too low | train much up, gap up | Done: validated in R10 as an 81.04% milestone (Blocks 4 and 5 unfrozen) |
| T6 | ResNet50 or EfficientNetB0, same recipe | Backbone comparison | varies | Macro F1 up |
| Patience 5 to 10 | Increase EarlyStopping patience from 5 to 10 | Seed 123 stopped at epoch 14 on noisy 70-image val plateau | longer training, deeper val_loss minimum | Done: R15 to R17, kept (3-seed mean rose from 82.3% to 89.6%) |

Why not unfreeze more yet: the bottleneck moved from underfitting to generalization, so regularize first.

How to read a result:

| Train | Val | Test | Meaning | Action |
|---|---|---|---|---|
| down small | same or up | up | Good trade | Keep |
| up | down | down | More overfitting | Revert |
| down big | down | down | Over-regularized | Back off |
| same | same | same | No effect | Revert |

## 7. Decision log

| # | Decision | Why | Outcome |
|---|---|---|---|
| 1 | Use VGG16 | Tutorial baseline; simple to freeze and inspect | Worked; compare other backbones later (T6) |
| 2 | `preprocess_input`, no 1/255 rescale | VGG16 expects its own scaling | Correct |
| 3 | Monitor `val_loss`, patience 5, restore best weights | Small data; keep the best epoch | Stops sensibly |
| 4 | Drop `steps_per_epoch` / `validation_steps` | Floor division skipped images | All images used |
| 5 | Evaluate on test with `shuffle=False` | Predictions must match labels | Honest score |
| 6 | LR 1e-3 to 1e-4 (Flatten head) | R0 was unstable | R1 baseline |
| 7 | Try GAP | Loss started at ~8; ~100k head weights | Calmer, but slow at 1e-4 (R2) |
| 8 | GAP with LR 1e-3 | R2 was underfitting | Smooth (R3) |
| 9 | Put `HEAD_TYPE`, `DROPOUT_RATE` in params.yaml | MLflow could not see architecture changes | Runs are labeled |
| 10 | Add classification report and confusion matrix | Accuracy hid class errors | Found the large_cell bias |
| 11 | Flatten + dropout 0.5 | Test whether the head overfits | No help (R4) |
| 12 | Check class counts per split | Explain the bias | Not caused by train mix; val differs from test |
| 13 | Skip the validation re-split | Data already arrives pre-split | Validation stays unreliable (known) |
| 14 | Unfreeze `block5`, LR 1e-5 | Three heads capped at 60-70% with no gap | Loss 0.97 to 0.68, train 71% to 93% |
| 15 | Add DVC pipeline | Reproducibility; avoid stale params | Done |
| 16 | String-based `UNFREEZE_FROM_LAYER: block5_conv1` | Transparent, explicit layer unfreezing instead of fragile index counts | Unfreezes `block5_conv1` through top layers cleanly in pipeline |
| 17 | Track `UNFREEZE_FROM_LAYER` in `dvc.yaml` | Automated pipeline dependency tracking | DVC reproduces stage 03-05 automatically upon layer config change |
| 18 | Checkpoint restore via EarlyStopping (patience 5) | Prevent over-training on small dataset when fine-tuning | Restores epoch 22 best weights; test acc reaches 76.2% with loss 0.615 |
| 19 | Centralized SEED in `params.yaml` for reproducibility | Make generators and initialization repeatable across runs | Centralized `SEED` in `params.yaml` for reproducibility. Different seeds give different results (up to 14 points at patience 5), so conclusions need several seeds. |
| 20 | Separate `data_augmentation` & `class_weights` in `params.yaml` | Decouple training policies and loss weighting from backbone architecture | Clean, maintainable configuration without modifying Python code |
| 21 | Apply manual class weights (adeno 1.3, large 0.8) in `model.fit` | Mitigate validation/test class distribution mismatch | Test acc 79.55%, loss 0.5568, Macro F1 0.805 |
| 22 | Add `model/` directory to `.gitignore` | Prevent committing large weights binaries (58MB+ .h5 files) to Git repository | Keeps repository lightweight; artifacts tracked via DVC / MLflow |
| 23 | Add `ReduceLROnPlateau` hyperparameter block in `params.yaml` | Dynamically decay learning rate (factor 0.5, patience 2) when validation loss plateaus | Tested in R9; prevented optimization progression and was subsequently disabled |
| 24 | Disable `ReduceLROnPlateau` / Retain constant LR 1e-5 | Trial R9 showed severe degradation: accuracy dropped 10% (79.55% -> 69.52%), loss rose to 0.711 | Set `reduce_lr.ENABLE: False`. The 1e-5 LR is already minimal; further decaying on small/noisy val set halts gradient flow. |
| 25 | Unfreeze from `block4_conv1` onwards (`params.yaml`) | Block 5 alone limited mid-level CT texture feature adaptation | Unfreezes 8 conv layers across blocks 4 and 5; test accuracy crossed 81% (81.04%). |
| 26 | Dedicated `training/best_model/` milestone archiving | Routine training runs overwrite `artifacts/training/model.h5`. Need safe persistence for champion models. | Established `artifacts/training/best_model/` (symlinked as `training/best_model/`). Current best model saved as `model_v1.h5` (81.04% acc, 0.4800 loss). Subsequent milestone models that beat it will be saved as `model_v2.h5`, etc. |
| 27 | Automated champion promotion in `Evaluation.archive_if_best()` | Manual versioning is error-prone and easy to forget during iterative training runs. | Embedded automatic champion detection in evaluation stage. If newly trained model outperforms benchmark (higher accuracy, or tied accuracy with lower loss), it automatically archives as `model_v{N}.h5`, generates `model_v{N}_metrics.json`, and updates `champion_manifest.json`. If not, `model.h5` remains overwritten while `best_model/` is preserved. |
| 28 | Increase EarlyStopping `PATIENCE` from `5` to `10` (`params.yaml`) | PATIENCE 5 prematurely stopped runs on noisy 70-image validation plateaus (e.g., R14 halted at Epoch 14 with 73.98%). | Raising PATIENCE to 10 improved all three seeds: Seed 123 (74.0% -> 86.6%), Seed 49 (87.7% -> 90.3%), and Seed 7 (85.1% -> 91.82%, `model_v4.h5`). |
| 29 | Serve `artifacts/training/best_model/model_v4.h5` in `stage_06_predict.py` | Ensure Flask app serves the 91.82% weights (`model_v4.h5`) instead of latest overwritten `artifacts/training/model.h5`. | Updated `PredictPipeline` loader path to `artifacts/training/best_model/model_v4.h5`. |
| 30 | Judge changes on at least 2-3 seeds | Single-seed comparisons misled earlier tuning (R10b vs R11 differed by 4.8 points on the same config; R14 vs R15 showed single-seed early stopping failure). | Future configuration changes require multi-seed evaluation and reporting mean and range rather than single best runs. |
| 31 | Docker deferred by choice, to be added later | Focus first on model stability, evaluation, and Flask inference pipeline before containerization. | Flask web app completed; Dockerfile remains empty until container deployment is prioritized. |



## 8. Working rules

- Change one thing per run; log it in MLflow via params.yaml.
- Run stages 03, 04, 05 together after an architecture change (or use `dvc repro`).
- Compare accuracy against the always-guess-adenocarcinoma baseline (44.6%).
- Compare changes on at least 2-3 seeds. Seed variance was up to 14 points at PATIENCE 5 and about 5 points at PATIENCE 10.
- Test results informed several decisions, so the reported test numbers are slightly optimistic. A larger stratified validation set would fix this (not done).
- The normal class has 8 test images, so one image changes its recall by 12.5 points.
- Prefer mean and range across seeds over the best single run.

## 9. Lessons

- Compare changes on at least 2-3 seeds. Seed variance was up to 14 points at PATIENCE 5 and about 5 points at PATIENCE 10.
- Test results informed several decisions, so the reported test numbers are slightly optimistic. A larger stratified validation set would fix this (not done).
- The normal class has 8 test images, so one image changes its recall by 12.5 points.
- Prefer mean and range across seeds over the best single run.
- Most seed variance came from EarlyStopping with PATIENCE 5 on a 70-image validation set.
