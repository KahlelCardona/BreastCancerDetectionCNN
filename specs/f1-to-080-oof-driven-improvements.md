# Raise held-out F1 toward 0.80 using out-of-fold decisions, two-view fusion, faster training, breast cropping and a stronger EfficientNet

This ExecPlan is a living document. The sections `Progress`, `Surprises & Discoveries`, `Decision Log`, and `Outcomes & Retrospective` must be kept up to date as work proceeds.

This repository does not check in a copy of PLANS.md. The authoring and execution rules for this document live at `~/.agents/PLANS.md` on the machine of whoever is running this plan, and this document must be maintained in accordance with that file. It builds on the checked-in ExecPlans `specs/resnet-1536x864-and-patch-pretraining.md` (which produced the current best models) and `specs/serve-patchinit-1536x864-models.md` (which made the web app serve them). Everything needed from them is restated below.

## Approval

Status: Milestone 1 approved and complete. Revised Milestone 2 approved by the owner on 2026-11-22 (chat: "Approved"), covering the scope listed below for Milestone 2. Later milestones pending.

Approved by: Repository owner, chat instruction on 2026-11-20: "do step one for now. wait on the rest" (Milestone 1 only). On 2026-11-22 the owner said "Do step 1" about the revised priority list, and this plan is awaiting the owner's approval of the written Milestone 2 below.

Date: 2026-11-20 (Milestone 1)

Approved scope: Milestone 1 only, meaning the new file `oof_predict.py` and the probability files it writes to `eval_results/oof/`. Proposed scope of revised Milestone 2, pending approval: in `make_patches.py`, new options `--jitter N` and `--out-dir`, plus a `jitter` column in the index; in `PatchPretrain.py`, new options `--patch-dir`, `--out-dir` and `--select-by loss|lesion_auc`, plus per-epoch lesion-AUC logging; in `posthoc.py` (new), only the `--compare` report; new directories `data/patches_1536x864_jit4/`, `checkpoints_patch_resnet_1536x864_aucsel/`, `checkpoints_patch_resnet_1536x864_jit4/` and one new ResNet 5-fold run directory; and an additive `--tag` option in `ResNet.py`. All defaults stay unchanged. Earlier full proposed scope, superseded where the revision says so: new scripts `oof_predict.py`, `posthoc.py` and `make_cache.py`; additive command-line options in `DataSetAugmentation.py`, `ResNet.py`, `EfficientNet.py`, `PatchPretrain.py`, `make_patches.py` and `evaluate.py` (cached images, breast cropping, EfficientNet-B3, random seed, patch-pretraining epochs); new checkpoint, patch, cache and `eval_results/oof/` directories; up to five 5-fold training runs. No change to `app.py`, `inference.py`, `gradcam.py`, the templates or `eval_results/selected_models.json`. What the app serves changes only in a later plan.

## Purpose / Big Picture

The project classifies a mammogram (a breast X-ray) as benign or malignant. The best model today is a five-model ResNet-50 ensemble at 1536 by 864 pixels. On the 704 held-out test images it scores F1 0.725 (accuracy 0.774, precision 0.693, recall 0.761). The patch-pretrained EfficientNet-B0 scores F1 0.703. F1 is the harmonic mean of precision (of the images called malignant, the fraction that really are) and recall (of the malignant images, the fraction caught). The team's goal is F1 0.80.

After this plan, the team will have three things they don't have today. First, a trustworthy measurement on the training data: an out-of-fold score for every model, which lets them pick settings without peeking at the test set. Second, a set of measured, adopted improvements, each one kept only if it helped on that out-of-fold score. Third, one final held-out number for the best combination, reported two ways: for a single uploaded image (what the app does today) and for a breast where both standard views are available.

Reaching 0.80 is not guaranteed, and the plan says so plainly. The gap is +0.075 F1. On 704 test images, one F1 measurement has a sampling error of roughly plus or minus 0.025 to 0.03, so the plan targets improvements that are large and confirmed on 2,864 training images, not small test-set wiggles. The levers, in order of cost, and a rough guess of what each is worth based on this project's history and common results on this dataset (CBIS-DDSM): choosing the decision threshold and the ResNet/EfficientNet blend on out-of-fold data (+0.01 to +0.02), fusing the two views of the same breast (+0.02 to +0.04, two-view number only), cropping each image to the breast before resizing (+0.01 to +0.03), a larger EfficientNet (B3) with patch pretraining (+0.01 to +0.03), and extra training seeds in the ensemble (+0.005 to +0.01). These guesses are not additive and may be wrong. Every one is measured before it is adopted.

## Progress

- [x] (2026-11-20) Milestone 1: wrote `oof_predict.py`. Produced four probability files in `eval_results/oof/` (2,864 OOF rows and 704 test rows per run). Both test files reproduce the recorded ensemble metrics to four decimals: ResNet F1 0.7254, EfficientNet F1 0.7029 (PASS). All four runs together took about 12 minutes (10:45 to 10:57).
- [x] (2026-11-22) Diagnostic of the OOF/test gap (see Surprises & Discoveries). Result: dropped threshold and blend tuning; reordered the remaining work.
- [x] (2026-11-22) Milestone 2 code. Added to `PatchPretrain.py`: `--patch-dir`, `--out-dir`, `--select-by`, a per-epoch Lesion AUC and a per-fold SUMMARY line. Added to `make_patches.py`: `--jitter` and `--out-dir`. Added `--tag` to `ResNet.py`. New file `posthoc.py --compare`; on the baseline file it reproduces AUC 0.9021 and hard-benign AUC 0.8640. Run A1 and the jittered patch extraction were started.
- [x] (2026-11-22) Jittered patch set `data/patches_1536x864_jit4/` built. The `jitter == 0` counts equal the original set (7,096 / 1,633 / 1,165), with 11,192 jittered copies (6,532 benign, 4,660 malignant). The `jitter == 0` file names match the original set, and 50 sampled files are byte-identical. A contact sheet (scratchpad `jitter_sheet.png`) shows the lesion still in view in every jittered copy (PASS).
- [x] (2026-11-22) Run A1 finished, with an empty error log and five backbones in `checkpoints_patch_resnet_1536x864_aucsel/`. Per-fold lesion AUC under the old rule (lowest val loss, epoch in brackets): 0.8634 (7), 0.8227 (5), 0.8913 (8), 0.8083 (5), 0.8414 (5), mean 0.8454. With lesion-AUC selection: 0.8660 (9), 0.8449 (10), 0.8913 (8), 0.8083 (5), 0.8529 (8), mean 0.8527 (+0.0073). Caveat: lesion-AUC selection picks the epoch on the same validation patches it is scored on, so its gain is slightly optimistic. Run A2 was started.
- [x] (2026-11-22, 18:05 to 19:34) Run A2 finished, with an empty error log and five backbones in `checkpoints_patch_resnet_1536x864_jit4/`. Lesion AUC with lesion-AUC selection (epoch in brackets): 0.8622 (5), 0.8234 (4), 0.8556 (2), 0.8115 (3), 0.8223 (5), mean 0.8350. That is 0.0104 below the old-rule baseline and 0.0177 below A1.
- [x] (2026-11-22) Gate verdict: FAIL. The best candidate, A1, is +0.0073 over baseline, under the required +0.01. Stage B (the 13 h whole-image run) was not started. The milestone stops here as written; continuing needs the owner's decision.
- [x] (2026-11-23) Code reverted at the owner's request (chat: "revert it to how it was before"). `PatchPretrain.py`, `make_patches.py` and `ResNet.py` were restored from git HEAD. `posthoc.py` and the four `patch_resnet_{aucsel,jit4}` logs were deleted. Kept: `oof_predict.py` and `eval_results/oof/` (Milestone 1). The Stage A data and checkpoint directories are still on disk, pending the owner's decision.
- [ ] Milestone 2 (revised 2026-11-22): stronger patch pretraining for ResNet-50. Stage A: patch-level gate (two patch runs, about 3 h). Stage B: whole-image 5-fold run with the winning backbones (about 13 h), then OOF comparison and one held-out check.
- [ ] (Dropped 2026-11-22) Old Milestone 2: threshold, blend and fusion tuning on OOF. The diagnostic showed threshold and blend choices don't carry over to test. Two-view fusion moves to the final milestone.
- [ ] Milestone 3: write `make_cache.py` and the `--cache-dir` options; prove cached training is pixel-identical; measure the speed-up.
- [ ] Milestone 4a: experiment E1, breast cropping (ResNet-50, new patches, patch pretraining, 5-fold run).
- [ ] Milestone 4b: experiment E2, EfficientNet-B3 with patch pretraining (memory probe, 5-fold run).
- [ ] Milestone 4c: experiment E3, two extra seeds of the best configuration.
- [ ] Milestone 5: assemble the final combination on out-of-fold data, freeze it, single held-out evaluation, write Outcomes & Retrospective.

## Surprises & Discoveries

- Observation: the dataset has one row per abnormality, not per image. 243 training images appear on more than one row (649 rows), and 13 of them carry conflicting labels (one benign and one malignant abnormality on the same image). In the test set, 50 images appear on more than one row (109 rows) and 4 have conflicting labels. A whole-image model can't get both rows of a conflicting image right.
  Evidence: planning-time scan of the four CSVs (2026-11-20): `train rows 2864 unique images 2458 images w/ >1 row 243 rows on such images 649 images w/ conflicting labels 13`; `test rows 704 unique images 645 ... 50 ... 109 ... 4`.

- Observation: most breasts were imaged in both standard views. CC is the craniocaudal view, taken from above. MLO is the mediolateral oblique view, taken at an angle from the side. In training, 1,062 of 1,358 breasts (patient and side) have both views. In the test set, 272 of 369 do. Today every image is scored alone, so this second look is unused.
  Evidence: same scan: `breasts 1358 with both CC+MLO 1062`, `breasts 369 with both CC+MLO 272`.

- Observation (2026-11-20, M1): out-of-fold scores are clearly higher than test scores for the same models. ResNet: OOF AUC 0.902 and F1 0.779, against test AUC 0.856 and F1 0.725. EfficientNet: OOF AUC 0.899 and F1 0.777, against test AUC 0.839 and F1 0.703. So the 0.80 target is already almost met on training-data validation, and the whole gap is in how well the models carry over to the test set. Two likely causes, neither measured yet. First, each fold's checkpoint was picked by lowest loss on that same validation fold, which makes OOF a little optimistic. Second, the CBIS-DDSM test split comes from different studies and may be harder or differently distributed. Consequence for later milestones: an OOF gain may shrink on the test set, so choices that improve OOF AUC by only a small margin should be treated with caution. Once Milestone 2 is approved, the held-out check there will show how much of an OOF gain carries over.
  Evidence: per-fold OOF AUC for ResNet 0.8952, 0.9035, 0.9301, 0.8773, 0.9053 (F1 at 0.5: 0.7709, 0.8090, 0.8208, 0.7032, 0.7847); for EfficientNet 0.8809, 0.8926, 0.9242, 0.8856, 0.9123. `[resnet oof] n=2864 auc=0.9021 acc=0.8174 prec=0.7769 rec=0.7815 f1=0.7792`; `[resnet test] n=704 auc=0.8561 acc=0.7741 prec=0.6931 rec=0.7609 f1=0.7254`; `[efficientnet oof] n=2864 auc=0.8987 ... f1=0.7774`; `[efficientnet test] n=704 auc=0.8393 ... f1=0.7029`.

- Observation (2026-11-22, diagnostic requested by the owner, no training, scratchpad script `diag.py` over the Milestone 1 files): the gap between OOF and test comes mostly from a harder test set, not from overfitting that tuning could fix. (1) Test benign rows are mostly the hard kind. BENIGN, meaning benign lesions that needed a callback, is 324 of 428 test benign rows (76 percent), against 1,105 of 1,683 in training (66 percent). BENIGN_WITHOUT_CALLBACK is easy in both sets (AUC against malignant 0.975 OOF, 0.978 test). Malignant against BENIGN is the hard comparison, and it is harder on test too (AUC 0.864 OOF, 0.817 test). Test benign images also get higher scores (mean 0.307 against 0.251). (2) Threshold and blend tuning on OOF don't carry over. The ResNet threshold chosen on OOF (0.40) lowers test F1 from 0.7254 to 0.7158. The 50/50 blend raises OOF AUC (0.902 to 0.908) but lowers test AUC (0.856 to 0.851). ResNet and EfficientNet scores correlate 0.957 on test, so blending them adds almost nothing. (3) Two-view fusion helps a little on both: AUC 0.908 to 0.920 OOF and 0.851 to 0.860 test (50/50 blend). (4) The 31 test patients who also appear in training don't inflate the result (test AUC 0.855 for them against 0.858 for the rest). (5) The densest breasts (density 4) are the weakest group on test (AUC 0.788). (6) On OOF, AUC 0.90 goes with F1 about 0.78 to 0.80. So test F1 0.80 probably needs test AUC around 0.90, about 0.05 above today's 0.856.

- Observation (2026-11-22, M2 Stage A): jittered lesion copies made the patch model overfit faster, not generalise better. Training loss fell to 0.06 by epoch 12, against about 0.23 to 0.25 without jitter, and the best lesion AUC came at epochs 2 to 5. Four near-duplicate crops per lesion behave like seeing each lesion five times per epoch, so the network memorises lesions sooner. They do not show it genuinely new lesions. Lesion AUC also swings a lot from epoch to epoch (for example A2 fold 1: 0.852, 0.823, 0.824, 0.824, 0.862, 0.819, ...), so per-fold differences of about 0.01 to 0.02 are within epoch-to-epoch noise.
  Evidence: `patch_resnet_jit4.log` fold 1, epochs 1 to 12; fold summaries in Progress.

- Observation (2026-11-20, M1): output files are named after the run directory without the `checkpoints_` prefix, for example `eval_results/oof/resnet_sam_grouped_1536x864_patchinit_5fold_oof.csv`. That replaces the shorter placeholder names in the Milestone 2 commands below.

- Observation: "BENIGN_WITHOUT_CALLBACK" is folded into benign. It is 578 of 2,864 training rows and 104 of 704 test rows. This plan keeps that mapping, so results stay comparable with every earlier number.

- Observation: `timm` is not installed. Only torchvision models are available. Python is run as `py` (3.13) with PyTorch on an 8 GB RTX 3070 Ti and 12 CPU threads. The desktop used about 2,100 MiB of GPU memory at planning time.

## Decision Log

- Decision: make every choice (threshold, blend weight, fusion rule, which experiment to adopt, which models go in the final ensemble) on out-of-fold predictions of the 2,864 training images. Use the 704-image test set only to confirm frozen choices: at most once at the end of Milestone 2 and once in Milestone 5.
  Rationale: an "out-of-fold" (OOF) prediction for a training image comes from the fold model that did not train on it. Each image belongs to exactly one validation fold, so all 2,864 images get an honest score. That is four times more data than the test set, so it is less noisy, and it keeps the test set from being slowly overfit by repeated peeking. Earlier plans compared runs directly on the test set. With a target this close to the noise level, that would risk declaring victory on noise.
  Date/Author: 2026-11-20, agent (proposal).

- Decision: report two final numbers. The primary one is single-image F1, each test row scored from its own image, which is what the app does. The secondary one is two-view F1, where each row's probability is averaged with the other view of the same lesion when it exists. The 0.80 target is judged on the single-image number unless the repository owner decides otherwise at approval.
  Rationale: two-view fusion is a genuine, clinically normal improvement, since radiologists read both views. But it needs two uploads, and the app takes one, so the two numbers measure slightly different tasks and must not be mixed up. Changing the app to accept a second view is a follow-up plan.
  Date/Author: 2026-11-20, agent (proposal; owner to confirm at approval).

- Decision: an experiment is adopted only if, compared with the baseline run on the same folds, its pooled OOF ROC-AUC rises by at least 0.005 and its OOF F1 at its own OOF-chosen threshold doesn't fall. ROC-AUC is the probability that a random malignant image gets a higher score than a random benign one. It measures ranking quality and doesn't depend on any threshold.
  Rationale: AUC is steadier than F1 at a fixed threshold. The previous plan found F1 at 0.5 swinging by up to 0.05 from tiny probability shifts. The F1 condition makes sure the AUC gain shows up in the metric the team cares about.
  Date/Author: 2026-11-20, agent (proposal).

- Decision: cache resized images to disk before running any further training (Milestone 3).
  Rationale: the 1536 by 864 ResNet run took 12 h 54 min with the GPU about 43 percent busy. The bottleneck is decoding the roughly 3,000 by 5,100-pixel JPEGs on the CPU, at about 63 ms each. A pre-resized 8-bit PNG decodes in a few milliseconds. Three to five 5-fold runs are planned, so this pays for itself in the first run. It also needs fewer data-loader worker processes, which avoids the Windows "paging file is too small" crash seen on 2026-09-28.
  Date/Author: 2026-11-20, agent (proposal).

- Decision: experiments run on ResNet-50 first (E1). The winning input pipeline is then reused for EfficientNet-B3 (E2). The resolution stays at 1536 by 864.
  Rationale: ResNet-50 is the stronger architecture so far. The resolution ladder already showed 2048 by 1152 scoring below 1536 by 864 for both models (ResNet ensemble single-best F1 0.680, EfficientNet 0.656), so a larger size isn't retried.
  Date/Author: 2026-11-20, agent (proposal).

- Decision (2026-11-22): drop OOF threshold and blend tuning. Keep threshold 0.5 and average all fold models equally.
  Rationale: on the Milestone 1 files, the OOF-chosen threshold lowered test F1 from 0.7254 to 0.7158, and the OOF-chosen blend lowered test AUC from 0.856 to 0.851. ResNet and EfficientNet correlate 0.957 on test, so blending them adds little.
  Date/Author: 2026-11-22, agent, after the owner asked to re-evaluate.

- Decision (2026-11-22): the next milestone strengthens patch pretraining, and EfficientNet-B3 is replaced in the queue by a different architecture family (for example ConvNeXt-Tiny), to be planned later.
  Rationale: patch pretraining is this project's largest measured gain (ResNet ensemble F1 from about 0.66 to 0.725), and the diagnostic shows the weakness is telling malignant lesions from benign lesions that needed a callback. That is exactly what the patch stage teaches. A B3 would likely correlate with B0 as strongly as B0 does with ResNet.
  Date/Author: 2026-11-22, agent.

- Decision (2026-11-22): the patch stage gets two changes, not "train longer". (1) Select each fold's best epoch by benign-vs-malignant AUC on that fold's lesion validation patches (`--select-by lesion_auc`) instead of 3-class validation loss. (2) Add N = 4 jittered copies of every training lesion patch (`--jitter 4`), each centred at a random offset inside the lesion's bounding box. Epochs (12), learning rate, transforms and normal-tissue patches stay the same.
  Rationale: the existing logs show the patch model overfits early. In both the ResNet and EfficientNet runs, the best validation loss is at epoch 3 to 5 of 12, and validation loss then rises while training loss keeps falling (ResNet fold 5: train 0.80 to 0.23, validation best 0.63 at epoch 5). So more epochs would not help. The data are small: one centred patch per lesion, 1,633 benign and 1,165 malignant. Jittered copies show each lesion at many positions, a cheap way to get more varied lesion data without changing scale or appearance. Selection by validation loss is dominated by the normal class, which is 72 percent of validation patches. Selecting by lesion AUC targets the distinction the whole-image model fails on. Stronger photometric augmentation is not used, because it lowered held-out F1 earlier in this project (see `specs/efficientnet-kfold-comparison.md`). Up-weighting callback-benign patches was considered and not done, because it is unproven and would be a third simultaneous change.
  Date/Author: 2026-11-22, agent.

- Decision (2026-11-22): use a two-stage gate so a 13-hour whole-image run only happens if the cheap patch stage improves. Stage A runs the patch stage twice for ResNet: A1 uses the existing patches with lesion-AUC selection, and A2 uses the jittered patches with lesion-AUC selection. A1's per-epoch log also gives the baseline (the lesion AUC at the epoch with the lowest validation loss, which is the old selection rule), so no third run is needed. Both runs are validated on the identical centred patches. The winner by mean 5-fold lesion AUC goes to Stage B if it beats the old-rule baseline by at least 0.01. Otherwise the milestone stops and records a negative result.
  Rationale: the patch stage takes about 1 h per run, and the whole-image stage about 13 h. A 0.01 lesion-AUC gain is small enough to be reachable and large enough to be worth 13 hours.
  Date/Author: 2026-11-22, agent.

- Decision (2026-11-22): Stage B is judged on pooled OOF AUC overall and on OOF AUC for malignant against BENIGN (callback-benign). It is adopted if overall OOF AUC rises by at least 0.005 and the hard-benign AUC doesn't fall, compared with `eval_results/oof/resnet_sam_grouped_1536x864_patchinit_5fold_oof.csv` (0.9021 overall, 0.864 hard-benign). Then one held-out check is run with the five new fold models (threshold 0.5) and recorded whatever the result.
  Rationale: the diagnostic showed test difficulty is concentrated in the hard-benign comparison, so that subset is the best available stand-in for the test set inside the training data.
  Date/Author: 2026-11-22, agent.

- Decision (2026-11-22): the Stage A gate failed (A1 +0.0073, A2 -0.0104 against a +0.01 requirement), so Stage B is not run under this approval.
  Rationale: this is the rule approved in advance. A1's gain is smaller than the epoch-to-epoch swing of lesion AUC and is measured on the same patches used to pick the epoch. Spending 13 GPU hours on it is the owner's call, not the agent's.
  Date/Author: 2026-11-22, agent.

- Decision (2026-11-23): revert the Milestone 2 code changes.
  Rationale: the owner asked for it after the failed gate. The results stay recorded here, so the code can be rebuilt from this plan if needed.
  Date/Author: 2026-11-23, owner.

## Outcomes & Retrospective

Milestone 1 (2026-11-20): the out-of-fold harness works and scores models exactly as `evaluate.py` does, since the test metrics match to four decimals. The most important finding is the gap between OOF and test (AUC about 0.90 against 0.84 to 0.86; see Surprises & Discoveries). It means reaching test F1 0.80 depends more on how well the models generalise to the test studies than on fitting the training data better. Milestones 2 to 5 await the owner's approval.

Milestone 2, Stage A (2026-11-22): negative result. Selecting the patch epoch by lesion AUC gave mean lesion AUC 0.8527 against 0.8454 under the old rule (+0.0073). That is under the agreed +0.01 gate, partly optimistic (the epoch is chosen and scored on the same patches) and within epoch-to-epoch noise. Jittered copies lowered it to 0.8350. Stage B was not run. Lesson: the patch stage is limited by how few distinct lesions it sees (about 2,800), not by how it picks checkpoints or how many crops it takes of each lesion. A real improvement needs more distinct lesion data or a model that overfits less, not more copies of the same lesions. The code changes remain, all with unchanged defaults. The A1 and A2 backbones and `data/patches_1536x864_jit4/` stay on disk until the owner decides whether to keep or delete them.

## Context and Orientation

All paths are relative to the repository root `A:\Projects\BreastCancerDetectionCNN`. Commands are run from that directory in PowerShell or Git Bash with `py`. The training scripts use CRLF line endings, and edits must keep CRLF.

Data. `data/raw/csv/` holds the four CBIS-DDSM description files: `mass_case_description_train_set.csv`, `calc_case_description_train_set.csv`, `mass_case_description_test_set.csv` and `calc_case_description_test_set.csv`. Each row is one abnormality, with columns including `patient_id`, `left or right breast`, `image view` (CC or MLO), `abnormality id`, `pathology` (MALIGNANT, BENIGN or BENIGN_WITHOUT_CALLBACK) and `image file path`, whose third `/`-separated part is the folder name (a "UID") under `data/raw/jpeg/` that holds the full mammogram JPEG. There are 2,864 training rows and 704 test rows (428 benign, 276 malignant). `ROI mask file path` points at a folder holding the lesion's outline mask and a cropped patch.

`DataSetAugmentation.py` defines `MammogramRawDataset(csv_types)`. It reads the given CSVs in order, drops rows with no pathology, labels a row 0 if its pathology contains "benign" and otherwise 1, finds the JPEG and stores `self.samples` (a list of (path, label)) and `self.patient_ids`. `__getitem__` returns a PIL RGB image and the label. `TransformDataset` applies a transform. `get_light_train_transforms(size)` resizes, flips horizontally at random and rotates up to 10 degrees. `get_val_transforms(size)` only resizes. Both normalise with ImageNet statistics.

Training. `ResNet.py` trains `ResNetWithAttnPool` (an ImageNet ResNet-50 with an attention-pooling layer and a small head). It uses the SAM optimiser ("sharpness-aware minimisation", which takes two gradient passes per step to prefer flat minima), progressive unfreezing, a cross-entropy-plus-focal loss and 5-fold patient-grouped cross-validation: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` split on labels with `groups=patient_ids`, so no patient is in both train and validation. Per fold it saves `fold{k}_best.pth` (lowest validation loss after epoch 8) into `checkpoints_resnet_sam_grouped_<H>x<W>[_patchinit]_5fold/`. Options include `--image-hw H W`, `--batch-size`, `--accum-steps`, `--amp` (bfloat16 mixed precision) and `--patch-init DIR`. `EfficientNet.py` does the same for torchvision EfficientNet-B0 (`create_efficientnet()`), saving `best_model_fold_{k}.pth`. Both scripts use the identical fold split, so fold k is the same patients in both.

Patch pretraining. `make_patches.py --image-hw H W` resizes each training mammogram to H by W and cuts 288 by 288 patches around each lesion (label 1 benign, 2 malignant) plus up to 3 normal-tissue patches (label 0). It writes them to `data/patches_<H>x<W>/` with `index.csv` (9,894 patches at 1536 by 864). `PatchPretrain.py --model resnet|efficientnet --image-hw H W` trains a 3-class patch classifier per fold on that fold's training patients only, for 12 epochs, and saves the backbone to `checkpoints_patch_<model>_<H>x<W>/fold{k}_backbone.pth`. Starting whole-image training from these backbones (`--patch-init`) was this project's largest single gain: ResNet ensemble F1 from about 0.66 to 0.725.

Evaluation. `evaluate.py` has `build_test_dataset(size)` (the 704 test rows), `load_model(name, path, device)`, `_collect_probs_and_labels(models, loader, device, use_tta, amp)` (returns averaged malignant probabilities; "TTA", test-time augmentation, averages the image with its horizontal and vertical flips) and `find_best_threshold`. Models trained with `--amp` must be scored with `amp=True`. The previous plan proved ranking quality drops by about 0.04 AUC when they're scored in 32-bit.

Current best runs, both trained with `--amp` at 1536 by 864 from patch-pretrained backbones:

    checkpoints_resnet_sam_grouped_1536x864_patchinit_5fold/fold{1..5}_best.pth
        test ensemble (TTA, amp, thr 0.5): acc 0.7741 prec 0.6931 rec 0.7609 F1 0.7254
    checkpoints_efficientnet_sam_grouped_1536x864_patchinit_5fold/best_model_fold_{1..5}.pth
        test ensemble: acc 0.7514 prec 0.6613 rec 0.7500 F1 0.7029
    App "Combined answer" (accuracy-weighted average of both): F1 0.7126

Known caveats that this plan does not change: 31 test patients also appear in training, and `MammogramRawDataset` loads one sample per abnormality row, so duplicate images repeat (see Surprises & Discoveries).

## Plan of Work

Milestone 1, out-of-fold predictions for the current best models. Create `oof_predict.py`. It takes `--model resnet|efficientnet`, `--run-dir DIR`, `--image-hw H W`, `--amp`, `--tta`, `--split oof|test`, `--out CSV` and later `--cache-dir` and `--breast-crop`. For `--split oof` it builds `MammogramRawDataset(["mass_train", "calc_train"])` and recreates the training split with exactly the same `StratifiedGroupKFold(5, shuffle=True, random_state=42).split(np.zeros(n), labels, groups=patient_ids)`. For each fold k it loads that fold's checkpoint (`fold{k}_best.pth` for ResNet, `best_model_fold_{k}.pth` for EfficientNet) with `evaluate.load_model` and scores only that fold's validation indices with `evaluate._collect_probs_and_labels`, using the validation transform. For `--split test` it scores the 704 test rows with the average of all five fold models, which is the same thing `evaluate.py` measures.

Each output row carries metadata so later steps can group views. To keep `DataSetAugmentation.py` untouched in this milestone, the script re-reads the same CSVs in the same order with the same `dropna(subset=["pathology"])`, and asserts that the row count and every label match `raw.samples`. It then writes these columns: `row`, `patient_id`, `side`, `view`, `kind` (mass or calc), `abnormality_id`, `image_uid`, `label`, `fold` (blank for test) and `prob`. Output goes to `eval_results/oof/<run-name>_<split>.csv`. A file that already exists is skipped, unless `--force` is given.

Milestone 2 (revised 2026-11-22), stronger patch pretraining. This replaces the old Milestone 2 below, which is kept only for the record.

In `make_patches.py`, add `--jitter N` (default 0, today's behaviour) and `--out-dir DIR` (default `data/patches_<H>x<W>`, as now). The index gains a column `jitter`: 0 for the centred lesion patch and every normal patch, and 1 to N for the jittered copies. For each lesion, after saving the centred patch exactly as now, save N more 288 by 288 patches. Each is centred at (cx + dx, cy + dy), where dx is drawn uniformly from minus a to plus a with a = min(72, max(16, lesion bounding-box width / 2)), and dy likewise with the height. They come from a separate generator, `np.random.default_rng(1234)`, so the existing generator (seed 42) draws exactly the same normal patches as before. Because of that, the centred lesion patches and the normal patches in the new set are pixel-identical to `data/patches_1536x864/`, which makes the validation sets of runs A1 and A2 identical.

In `PatchPretrain.py`, add `--patch-dir` (default `data/patches_<H>x<W>`), `--out-dir` (default `checkpoints_patch_<model>_<H>x<W>`) and `--select-by loss|lesion_auc` (default `loss`). If the index has a `jitter` column, validation uses only rows with `jitter == 0`, while training uses all rows of the training patients. Each epoch's log line gains `Lesion AUC`: the ROC-AUC of (malignant score minus benign score) over validation lesion patches, labelled malignant or not. At the end of each fold, print one summary line with the best epoch and lesion AUC under both selection rules, so a single run gives both numbers.

Add `--tag TEXT` to `ResNet.py` (appended to the checkpoint directory and log names; default empty, so names stay unchanged). Create `posthoc.py` with only the `--compare BASE_OOF NEW_OOF` report: pooled OOF AUC, OOF AUC for malignant against BENIGN rows (pathology re-read from the CSVs in the same order as `oof_predict.py`), OOF F1 at 0.5, and an ADOPT or REJECT line by the Decision Log rule.

Stage A, about 3 h: run A1 (existing patches, `--select-by lesion_auc`, output `checkpoints_patch_resnet_1536x864_aucsel/`), then make the jittered patches and run A2 (output `checkpoints_patch_resnet_1536x864_jit4/`). Record per-fold and mean lesion AUC for the baseline (the old rule, taken from A1's log), A1 and A2. Stage B, about 13 h, only if the gate passes: `ResNet.py --image-hw 1536 864 --amp --patch-init <winning dir> --tag <aucsel|jit4>`, then `oof_predict.py` for OOF and test, then `posthoc.py --compare`.

Milestone 2 (old, dropped 2026-11-22), decisions on OOF data only. Create `posthoc.py`. It takes one or more OOF CSVs (ResNet and EfficientNet) and reports pooled OOF AUC and F1 at 0.5 for each. Then it chooses three things.

Blend weight: w from 0.00 to 1.00 in steps of 0.05, where the blended probability is w times ResNet plus (1 minus w) times EfficientNet. It picks the w with the highest OOF AUC.

Threshold: from 0.05 to 0.95 in steps of 0.01, the value that maximises pooled OOF F1 of the chosen blend. Pooling all folds gives one threshold. This replaces the earlier practice of averaging per-fold thresholds, which didn't transfer.

Two-view fusion: each row is grouped with the other rows that share `patient_id`, `side`, `kind` and `abnormality_id`. In CBIS-DDSM the same lesion keeps its abnormality id across the CC and MLO images. The fused probability is the mean over the distinct images in the group, and a row with only one view keeps its own probability. A second, broader rule (group by `patient_id` and `side` only) is also scored, and the better one by OOF AUC is kept. The threshold is chosen again for the fused probabilities.

`posthoc.py` prints a summary and writes `eval_results/oof/posthoc_choices.json` with the chosen w, the thresholds and the fusion rule. Once these choices are copied into the Decision Log, `posthoc.py --apply-test` applies the frozen JSON to the matching `_test.csv` files. It prints single-image and two-view test metrics, so there is one held-out check of Milestone 2. Its result doesn't change any choice.

Milestone 3, image cache. Create `make_cache.py --image-hw H W [--breast-crop]`. For every training and test mammogram it opens the JPEG in grayscale (`L`), optionally crops to the breast (see Milestone 4a) and resizes to (W, H) with `Image.BILINEAR`, which is exactly what `torchvision.transforms.Resize((H, W))` does to a PIL image. It saves an 8-bit PNG to `data/cache_<H>x<W>[_crop]/<uid>/<original stem>.png` and skips files that already exist.

In `DataSetAugmentation.py`, `MammogramRawDataset.__init__` gains an optional `cache_dir=None`. When it's set, `__getitem__` opens `cache_dir / img_path.parent.name / (img_path.stem + ".png")` instead of the JPEG, then converts to RGB as now. `ResNet.py`, `EfficientNet.py`, `evaluate.py` (`build_test_dataset` and the command line) and `oof_predict.py` each gain `--cache-dir DIR`, passed through to the dataset. With no flag, behaviour is unchanged. The resize inside the transforms stays and is a no-op on an image that's already the right size.

Milestone 4a, experiment E1, breast cropping. Add `breast_bbox(gray)` to `DataSetAugmentation.py`. It downsamples the image by 8, thresholds at pixel value 20, keeps the largest connected region (`scipy.ndimage.label`; scipy is already installed with scikit-learn), takes its bounding box, pads it by 2 percent and scales it back to full-resolution coordinates. Cropping to this box removes the black background and scanner labels, so more of the 1536 by 864 pixels land on breast tissue. `make_cache.py --breast-crop` applies it before resizing.

`make_patches.py` gains `--breast-crop`. It applies the same box, computed from the mammogram, to both the mammogram and its ROI mask before resizing, so patch scale matches cropped whole-image training. It writes to `data/patches_<H>x<W>_crop/`. `PatchPretrain.py` gains `--patch-dir` and `--out-dir` (defaults unchanged) and `--epochs` (default 12, unchanged).

The run itself: make the crop cache and crop patches, patch-pretrain ResNet on them, then run `ResNet.py --image-hw 1536 864 --amp --patch-init <crop backbones> --cache-dir data/cache_1536x864_crop` with an output name suffix `_crop`. `ResNet.py` gains `--tag TEXT`, which is appended to the output directory and log names, so nothing earlier is overwritten. Then run `oof_predict.py` for OOF and test, and apply the adoption rule against the Milestone 1 ResNet OOF file.

Milestone 4b, experiment E2, EfficientNet-B3. `EfficientNet.py` and `PatchPretrain.py` gain `--arch b0|b3` (default b0). With `b3`, `create_efficientnet` builds `models.efficientnet_b3` with ImageNet weights, and its classifier input is 1536 features instead of 1280. The unfreeze schedule addresses `features` blocks by index, which both variants have, numbered 0 to 8. `evaluate.load_model` and `oof_predict.py` gain the same `--arch`. Before training, a memory probe (a scratchpad script running three SAM training steps on random tensors at 1536 by 864, with the last unfreeze stage trainable) must peak at or below 4,500 MB, allowing for the desktop's use of the 8,192 MB. If it doesn't, lower `--batch-size` and raise `--accum-steps` so the effective batch stays the same. Training uses whichever input pipeline E1 adopted (cropped or not), its own B3 patch pretraining and `--tag b3`. It is compared against the Milestone 1 EfficientNet-B0 OOF file with the same adoption rule.

Milestone 4c, experiment E3, seeds. `ResNet.py` and `EfficientNet.py` gain `--seed N` (default: no seeding, as today). It seeds `torch`, `numpy` and `random` for training only. The fold split keeps `random_state=42`, so OOF files stay comparable. Run the best ResNet configuration with seeds 1 and 2 (`--tag s1`, `--tag s2`). E3 is adopted if the OOF AUC of the per-row average of the three seeds beats the single run by at least 0.005. If time is short, E3 is the one to skip.

Milestone 5, final assembly. Run `posthoc.py` on the OOF files of every adopted run. A seeded group counts as one averaged model per architecture. It picks the blend weight, threshold and fusion rule as in Milestone 2. Copy the choices into the Decision Log with the date, then run `posthoc.py --apply-test` once. Write Outcomes & Retrospective with single-image and two-view test metrics, the OOF metrics, and an honest statement of whether 0.80 was reached and how much of any gap is within sampling noise. A 95 percent bootstrap interval for test F1 (resampling the 704 rows 2,000 times, printed by `posthoc.py --apply-test`) quantifies that. List the follow-ups needed to serve the result: thresholds and blend in `selected_models.json` and `inference.py`, the breast crop in inference, and a second-view upload.

## Concrete Steps

All commands are run from `A:\Projects\BreastCancerDetectionCNN`. Long runs are started in the background with output redirected to `<name>.log` and `<name>.err.log`, as earlier plans did, and use `py -u` so the log is written line by line.

Milestone 1:

    py -u oof_predict.py --model resnet --run-dir checkpoints_resnet_sam_grouped_1536x864_patchinit_5fold --image-hw 1536 864 --amp --tta --split oof
    py -u oof_predict.py --model resnet --run-dir checkpoints_resnet_sam_grouped_1536x864_patchinit_5fold --image-hw 1536 864 --amp --tta --split test
    py -u oof_predict.py --model efficientnet --run-dir checkpoints_efficientnet_sam_grouped_1536x864_patchinit_5fold --image-hw 1536 864 --amp --tta --split oof
    py -u oof_predict.py --model efficientnet --run-dir checkpoints_efficientnet_sam_grouped_1536x864_patchinit_5fold --image-hw 1536 864 --amp --tta --split test

Expected: each OOF run prints per-fold validation sizes 573, 574, 573, 571, 573 and `wrote eval_results/oof/..._oof.csv (2864 rows)`. Each test run prints `n=704`, and at threshold 0.5 its metrics equal the recorded ensemble metrics to four decimals (ResNet F1 0.7254, EfficientNet F1 0.7029). Each run is limited by JPEG decoding, about 2,864 or 704 images times 63 ms per image per pass, so expect roughly 15 to 40 minutes each.

Milestone 2 (revised):

    py -u PatchPretrain.py --model resnet --image-hw 1536 864 --select-by lesion_auc --out-dir checkpoints_patch_resnet_1536x864_aucsel > patch_resnet_aucsel.log 2> patch_resnet_aucsel.err.log
    py -u make_patches.py --image-hw 1536 864 --jitter 4 --out-dir data/patches_1536x864_jit4
    py -u PatchPretrain.py --model resnet --image-hw 1536 864 --patch-dir data/patches_1536x864_jit4 --select-by lesion_auc --out-dir checkpoints_patch_resnet_1536x864_jit4 > patch_resnet_jit4.log 2> patch_resnet_jit4.err.log
    (gate: compare mean lesion AUC; record in Decision Log)
    py -u ResNet.py --image-hw 1536 864 --amp --patch-init <winner> --tag <winner tag> > resnet_<tag>.log 2> resnet_<tag>.err.log
    py -u oof_predict.py --model resnet --run-dir <new run dir> --image-hw 1536 864 --amp --tta --split oof
    py -u oof_predict.py --model resnet --run-dir <new run dir> --image-hw 1536 864 --amp --tta --split test
    py posthoc.py --compare eval_results/oof/resnet_sam_grouped_1536x864_patchinit_5fold_oof.csv eval_results/oof/<new run>_oof.csv

Checks before the long runs: `make_patches.py --jitter 4` reports the same normal, benign and malignant counts as before for `jitter == 0` (7,096 / 1,633 / 1,165), plus 4 times the lesion count in jittered copies (11,192). A scratchpad check confirms that 50 random `jitter == 0` files are byte-identical to their counterparts in `data/patches_1536x864/`. Save a contact sheet of 12 jittered patches with their centred originals to the scratchpad, and look at it: the lesion must still be visible in each.

Old Milestone 2 (dropped):

    py posthoc.py eval_results/oof/resnet_1536x864_patchinit_oof.csv eval_results/oof/efficientnet_1536x864_patchinit_oof.csv
    (copy the printed choices into the Decision Log)
    py posthoc.py --apply-test eval_results/oof/posthoc_choices.json

Milestone 3:

    py -u make_cache.py --image-hw 1536 864
    py -u oof_predict.py --model resnet --run-dir checkpoints_resnet_sam_grouped_1536x864_patchinit_5fold --image-hw 1536 864 --amp --tta --split test --cache-dir data/cache_1536x864 --out <scratchpad>/cache_check.csv

Expected: the cache holds 3,103 PNGs (2,458 training plus 645 test images). A scratchpad script comparing `get_val_transforms((1536, 864))` tensors from the JPEG and from the cache for 50 random images prints a maximum absolute difference of 0.0. The cached test run reproduces F1 0.7254. A 2-epoch timing run, `py -u ResNet.py --image-hw 1536 864 --amp --patch-init checkpoints_patch_resnet_1536x864 --cache-dir data/cache_1536x864 --tag timing`, logs its minutes per epoch. Its outputs are then deleted.

Milestone 4a (E1):

    py -u make_cache.py --image-hw 1536 864 --breast-crop
    py -u make_patches.py --image-hw 1536 864 --breast-crop
    py -u PatchPretrain.py --model resnet --image-hw 1536 864 --patch-dir data/patches_1536x864_crop --out-dir checkpoints_patch_resnet_1536x864_crop
    py -u ResNet.py --image-hw 1536 864 --amp --patch-init checkpoints_patch_resnet_1536x864_crop --cache-dir data/cache_1536x864_crop --tag crop > resnet_crop.log 2> resnet_crop.err.log
    py -u oof_predict.py --model resnet --run-dir <new run dir> --image-hw 1536 864 --amp --tta --split oof --cache-dir data/cache_1536x864_crop
    py -u oof_predict.py ... --split test ...
    py posthoc.py eval_results/oof/resnet_1536x864_patchinit_oof.csv eval_results/oof/<crop run>_oof.csv --compare

Before the long run, save 12 random cropped cache images (6 training, 6 test) as a contact sheet in the scratchpad and look at it. Each crop must contain the whole breast and cut away most of the black background. `posthoc.py --compare` prints both runs' OOF AUC and OOF tuned F1 and says "ADOPT" or "REJECT" by the rule in the Decision Log.

Milestones 4b, 4c and 5 follow the same pattern with the commands given in the Plan of Work. Each fills in its exact commands and transcripts here as it runs.

## Validation and Acceptance

Milestone 1 is accepted when the four probability files exist with 2,864 or 704 rows, and the two test files reproduce the recorded ensemble metrics to four decimals. That proves the OOF harness scores models exactly as `evaluate.py` does.

Revised Milestone 2 is accepted when Stage A has recorded per-fold and mean lesion AUC for the baseline, A1 and A2, with a gate verdict. If the gate passed, Stage B must also have finished with an empty error log and five checkpoints, and recorded `posthoc.py --compare` output (OOF AUC overall and hard-benign, ADOPT or REJECT) and one held-out result (AUC, accuracy, precision, recall, F1 at threshold 0.5). A REJECT or a failed gate is a valid, recorded outcome. Non-regression: running `make_patches.py` and `PatchPretrain.py` without the new options gives today's behaviour (the existing outputs are never overwritten, since both scripts refuse or skip existing outputs).

(Old Milestone 2, dropped.) Milestone 2 is accepted when `posthoc_choices.json` exists, its values are in the Decision Log with a date, and `--apply-test` has printed single-image and two-view test metrics. Those test metrics are recorded however they turn out.

Milestone 3 is accepted when cached and JPEG inputs give tensors that differ by 0.0, a cached evaluation reproduces F1 0.7254, and the timing run's minutes per epoch are recorded. The target is at most half the earlier time per epoch at 1536 by 864. Missing that target is recorded and doesn't block, because correctness is what matters.

Each experiment milestone is accepted when its run finishes with an empty error log and five checkpoints, its OOF file exists, and an ADOPT or REJECT verdict with numbers is in the Decision Log.

The plan as a whole is accepted when Milestone 5 has recorded the final single-image and two-view test F1 with bootstrap intervals, the OOF metrics that chose the configuration, and a plain verdict against 0.80. Success means single-image test F1 of at least 0.80. Two-view F1 of at least 0.80 with single-image F1 below it is reported as "target met for two-view reading only". Not reaching 0.80 is a legitimate, recorded outcome, as long as every lever was measured honestly.

Non-regression: `git status` shows no changes to `app.py`, `inference.py`, `gradcam.py`, `templates/`, `static/` or `eval_results/selected_models.json`. Every earlier `checkpoints_*` directory keeps its modification time. `py ResNet.py --help`, `py EfficientNet.py --help` and `py evaluate.py --help` list the new options. Running `evaluate.py` on the current ResNet ensemble without `--cache-dir` still gives F1 0.7254.

## Idempotence and Recovery

`oof_predict.py`, `make_cache.py` and `make_patches.py` skip outputs that already exist, so they can be rerun after an interruption. `PatchPretrain.py` already skips folds whose backbone is saved. Every training run writes to a new directory named by `--tag`, so a failed run can be deleted and restarted without touching earlier results. Before deleting anything, list it and check that its creation date is from this plan.

Memory: the Windows commit-limit crash (`WinError 1455`) happened with 7 worker processes and many desktop apps open. With the cache, use `--num-workers 4` or fewer and close heavy desktop applications before starting long runs. If a run hangs (a log not updated for more than 20 minutes while the process uses no CPU), stop the whole process tree with `taskkill /T /F /PID <pid>` and restart that run.

Rollback is simple, because all changes are additive options with unchanged defaults: reverting the tracked script edits restores today's behaviour. The cache and patch directories can be deleted at any time to reclaim disk. Check free disk space before Milestone 3. Expect a few GB per cache.

## Artifacts and Notes

Planning-time dataset scan (2026-11-20):

    train rows 2864 unique images 2458 images w/ >1 row 243 rows on such images 649 images w/ conflicting labels 13
      pathology counts: {'MALIGNANT': 1181, 'BENIGN': 1105, 'BENIGN_WITHOUT_CALLBACK': 578}
      views: {'MLO': 1518, 'CC': 1346}
      breasts 1358 with both CC+MLO 1062
    test rows 704 unique images 645 images w/ >1 row 50 rows on such images 109 images w/ conflicting labels 4
      breasts 369 with both CC+MLO 272

Held-out history (single-best / ensemble F1), for orientation: ResNet 512x288 0.661 / 0.660; 1024x576 0.690 / -; 1536x864 (amp) 0.656 / -; 2048x1152 0.680 / -; 1536x864 patch-pretrained 0.728 / 0.725. EfficientNet-B0 1536x864 patch-pretrained 0.704 / 0.703.

## Interfaces and Dependencies

No new third-party packages. The plan uses torch, torchvision (`models.efficientnet_b3`, `EfficientNet_B3_Weights.IMAGENET1K_V1`), scikit-learn (`roc_auc_score`, `f1_score`, `StratifiedGroupKFold`), scipy (`scipy.ndimage.label`), pandas, numpy and Pillow.

New file `oof_predict.py`: command line as described in Milestone 1. It reuses `evaluate.load_model` and `evaluate._collect_probs_and_labels` and writes CSVs with columns `row,patient_id,side,view,kind,abnormality_id,image_uid,label,fold,prob`.

New file `posthoc.py`: `posthoc.py OOF_CSV [OOF_CSV ...]` (choose and write `eval_results/oof/posthoc_choices.json` with keys `models`, `blend_weights`, `fusion_rule`, `threshold_single`, `threshold_fused`), `posthoc.py BASE_OOF NEW_OOF --compare` (ADOPT or REJECT) and `posthoc.py --apply-test CHOICES_JSON` (test metrics and a 2,000-resample bootstrap 95 percent interval for F1).

New file `make_cache.py`: `--image-hw H W`, `--breast-crop`. Writes `data/cache_<H>x<W>[_crop]/<uid>/<stem>.png`.

In `DataSetAugmentation.py`: `MammogramRawDataset(csv_types, include_cropped_patches=False, cache_dir=None, breast_crop=False)`, where `breast_crop` only names which cache is expected and the crop itself happens in `make_cache.py`; and `breast_bbox(gray: PIL.Image) -> tuple[int, int, int, int]` returning (left, top, right, bottom) in full-resolution pixels.

New options, all with defaults that keep today's behaviour: `ResNet.py` `--cache-dir`, `--tag`, `--seed`; `EfficientNet.py` `--cache-dir`, `--tag`, `--seed`, `--arch`; `PatchPretrain.py` `--patch-dir`, `--out-dir`, `--epochs`, `--arch`; `make_patches.py` `--breast-crop`; `evaluate.py` `--cache-dir`, `--arch` (and a matching `arch="b0"` keyword on `load_model`).


Revision note (2026-11-22): after Milestone 1 the owner asked to re-evaluate the approach. A diagnostic on the Milestone 1 files showed that threshold and blend tuning on OOF data does not carry over to the test set, and that the test set is harder mainly because of benign lesions that needed a callback. The old Milestone 2 (OOF tuning) was dropped, and a revised Milestone 2 (stronger patch pretraining with a two-stage gate) was written, with reasons in the Decision Log. Milestones 3 to 5 (cache, experiments, final assembly) remain as written but pending, and EfficientNet-B3 is to be replaced by a different architecture family in a later revision.
