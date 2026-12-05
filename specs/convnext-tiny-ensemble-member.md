# Add a ConvNeXt-Tiny model as a second, different ensemble member

This ExecPlan is a living document. The sections `Progress`, `Surprises & Discoveries`, `Decision Log`, and `Outcomes & Retrospective` must be kept up to date as work proceeds. It follows `~/.agents/PLANS.md` (on this machine, outside the repository); that file is not checked into this repository.


## Approval

Status: Approved
Approved by: owner (chat message "Approved"; recorded by the agent on the owner's instruction)
Date: 2026-11-23
Approved scope: the whole plan as written below: one new file `ConvNeXt.py` (the model class only); one new file `compare_oof.py` (a read-only report on probability files); small additive edits to `ResNet.py` (an `--arch` option, default unchanged), `PatchPretrain.py` (a `convnext` choice), `evaluate.py` (a `convnext` choice in `load_model` and the command line) and `oof_predict.py` (a `convnext` choice); new output directories `checkpoints_patch_convnext_1536x864/` and `checkpoints_convnext_sam_grouped_1536x864_patchinit_5fold/`, plus their log files, training-log workbook and probability files in `eval_results/oof/`; a one-time download of the ImageNet ConvNeXt-Tiny weights (about 110 MB) into the PyTorch cache. Compute: about 2 h of patch pretraining and one 5-fold whole-image run (estimated 16 to 25 h), each behind a gate. No change to `app.py`, `inference.py`, `gradcam.py`, the templates or `eval_results/selected_models.json`; what the web app serves changes only in a later plan.


## Purpose / Big Picture

This project classifies a mammogram lesion as benign or malignant. Today the best result comes from ResNet-50, a convolutional neural network, trained five times on different parts of the training data, with the five copies' answers averaged. On the held-out test set it reaches F1 0.7254, while the target is 0.80. (F1 combines two numbers: precision, the share of "malignant" calls that are right, and recall, the share of cancers that are caught.) The project also has an EfficientNet-B0 model, but averaging it with ResNet does not help: on the test set the two models' scores correlate at 0.957, meaning they make almost the same mistakes, and the average was slightly worse than ResNet alone.

An average of two models only helps when they make different mistakes. ConvNeXt-Tiny is a newer design (2022) built from different parts than ResNet: large 7×7 filters applied one channel at a time, layer normalization instead of batch normalization, and a different stem. It costs about the same to run as ResNet-50 (28 million parameters, against 25 million), so it fits on this machine's 8 GB GPU at the same image size. The larger ConvNeXt variants were ruled out; see the Decision Log.

After this plan, someone can train ConvNeXt-Tiny with the same recipe and data splits as the current ResNet, score it the same way, and see one printed verdict, ADOPT or REJECT, saying whether averaging it with ResNet beats ResNet alone. The verdict is decided on training-data predictions only, then checked once on the test set. The plan is built so that cheap checks run before each expensive step: a memory and speed check (minutes), then patch pretraining with a gate (about 2 h), and only then the long run.


## Progress

- [x] (2026-11-23) Milestone 1 code. New `ConvNeXt.py` (`ConvNeXtWithAttnPool`). `ResNet.py`: `--arch {resnet50,convnext_tiny}`, `build_model` branch, `convnext` output prefix. `convnext` choice added to `PatchPretrain.py` (with `BACKBONE_PREFIX` "layer"), `evaluate.py` (`load_model` and `--model`) and `oof_predict.py` (`--model`, `fold<k>_best.pth`). All files compile. The ImageNet weights `convnext_tiny-983f1562.pth` were downloaded to the PyTorch cache.
- [x] (2026-11-23) Milestone 1 check (scratchpad `convnext_check.py`, which calls ResNet.py's own `train_epoch` and `get_optimizer` on random 1536x864 batches with `layer3` and `layer4` trainable). Only `fc` and `attn_pool` train at start; all 180 non-head keys start with `layer`. ResNet-50 at batch 8: peak 2.94 GB, 0.61 s per training batch. ConvNeXt-Tiny at batch 8: peak 5.09 GB, 0.68 s per training batch, 0.130 s per validation batch. GPU time per epoch is 1.13 times ResNet's, so the projected 5-fold time is 14.2 h (ResNet: 12.6 h). GATE PASS at batch 8, accum 1. The desktop already uses about 2.1 GB of the GPU, so the total is about 7.2 of 8 GB.
- [x] (2026-11-23) Non-regression. `py ResNet.py --help` lists the earlier options plus `--arch`. With no `--arch`, `ResNet.build_model()` returns `ResNetWithAttnPool`. The 5-fold ResNet test result is unchanged: acc 0.7741, prec 0.6931, rec 0.7609, F1 0.7254.
- [x] (2026-11-23) `compare_oof.py` written early, while the patch run goes; it is in Milestone 4's scope and only reads files. Self-check: ResNet against itself gives AUC 0.9021, hard-benign 0.8640, F1 0.7792 and REJECT. It prints no correlation line here, because duplicate files are listed once. Passing an OOF file with `--split test` stops with a row-count error, as intended.
- [x] (2026-11-23, 16:21 to 17:31) Milestone 2. The patch run finished with an empty error log and five backbones in `checkpoints_patch_convnext_1536x864/`. Lesion F1 at each fold's saved epoch (lowest val loss; epoch in brackets): 0.7416 (5), 0.6880 (2), 0.7572 (4), 0.6944 (5), 0.7528 (4), mean 0.7268. ResNet under the same rule: 0.7159. GATE PASS (required at least 0.6959).
- [x] (2026-11-23 17:31 to 2026-11-24 05:32, 12.0 h) Milestone 3. The run finished with exit code 0, an empty error log and five `fold<k>_best.pth` files in `checkpoints_convnext_sam_grouped_1536x864_patchinit_5fold/`; 199 epochs in total. Per-fold best val F1 with TTA: 0.7746, 0.7640, 0.8140, 0.6541, 0.7983 (mean 0.7610 ± 0.0562). ResNet's mean is 0.7774. Fold 4 is weak and stopped early (best epoch 13).
- [x] (2026-11-24) Milestone 4. `oof_predict.py` wrote `eval_results/oof/convnext_sam_grouped_1536x864_patchinit_5fold_{oof,test}.csv`. OOF: AUC 0.8927, F1 0.7627; per-fold AUC 0.9018, 0.9007, 0.9276, 0.8260, 0.9021. OOF verdict ADOPT (see Decision Log), recorded before the test set was scored. Then one held-out check (see Outcomes).
- [x] Milestone 2: patch pretraining for ConvNeXt-Tiny and the patch gate (PASS, mean lesion F1 0.7268).
- [x] Milestone 3: whole-image 5-fold ConvNeXt-Tiny run.
- [x] Milestone 4: out-of-fold and test probabilities, `compare_oof.py`, verdict and one held-out check.
- [x] (2026-11-24) Outcomes & Retrospective written.


## Surprises & Discoveries

- Observation: ConvNeXt learns the patch task slightly better than ResNet-50, and reaches its best epoch earlier (epochs 2 to 5, against 5 to 8).
  Evidence: mean lesion F1 at the saved epoch is 0.7268 for ConvNeXt against 0.7159 for ResNet. Val losses at the saved epoch are 0.50, 0.58, 0.50, 0.59 and 0.61 (ResNet: 0.53, 0.58, 0.51, 0.59, 0.63).
- Observation: the adoption rule would have said ADOPT for the existing EfficientNet-B0 blend, which then lost on the test set. So an ADOPT verdict for ConvNeXt is necessary but not sufficient evidence; the held-out check carries real weight when it is read.
  Evidence: `compare_oof.py` with base ResNet and blend ResNet plus EfficientNet. OOF: AUC 0.9021 to 0.9081 (+0.0059), hard-benign 0.8640 to 0.8701, correlation 0.925, ADOPT. Test: AUC 0.8561 to 0.8507 (-0.0054), hard-benign 0.8171 to 0.8084, F1 0.7254 to 0.7126, correlation 0.957. The models agree more on the test set than on OOF data. The rule is left as approved; changing it would be a material change.
- Observation: ConvNeXt-Tiny is only slightly slower than ResNet-50 here (1.13 times the GPU time per epoch), although it needs 1.7 times the peak memory.
  Evidence: from the Milestone 1 check. ResNet-50 batch 8: peak 2.94 GB, 0.61 s per step. ConvNeXt-Tiny batch 8: peak 5.09 GB, 0.68 s per step.


## Decision Log

- Decision: use ConvNeXt-Tiny, not ConvNeXt-Small, -Base or -Large.
  Rationale: Large has 198 million parameters and about 34 GFLOPs per 224×224 image (GFLOPs: billions of arithmetic operations per image), against 28 million and 4.5 GFLOPs for Tiny. Our images are 1536×864, 26 times the pixels of 224×224. Large's weights, gradients and optimizer state alone take about 3 GB before any image is processed, so even one image per step would likely not fit the 8 GB GPU (of which about 1.8 GB is already used by the desktop), and a 5-fold run would take on the order of 100 h. There are also only about 2,800 training lesions; the earlier patch experiment showed that memorising this small set is already the main problem, and a larger model memorises faster. The goal is a model whose mistakes differ from ResNet's, and Tiny gives that at ResNet's cost. If Tiny is adopted, Small (50 million parameters, about twice the cost) is the realistic next step.
  Date/Author: 2026-11-23, agent (owner asked "would convnext large be better than tiny?").

- Decision: reuse ResNet.py's whole training recipe unchanged (same loss, SAM optimizer, learning rates, unfreeze schedule, early stopping, image size, augmentation and folds) by giving the ConvNeXt model the same attribute names (`layer0` to `layer4`, `attn_pool`, `fc`) and selecting it with a new `--arch` option.
  Rationale: this changes one thing at a time, the architecture, so any difference in results is due to it. It also avoids copying 600 lines of training code. ResNet's training functions look up layers by these attribute names, so a model that uses the same names works without changing them. Tuning ConvNeXt's own learning rates could add a little, but would cost several extra long runs; it is left out.
  Date/Author: 2026-11-23, agent.

- Decision: patch-pretrain ConvNeXt before the whole-image run, the same way the current ResNet was trained.
  Rationale: the ResNet being compared against was started from patch-pretrained weights, so a fair comparison starts ConvNeXt the same way. The patch stage also serves as a cheap check (about 2 h) that ConvNeXt learns this task at all before 16 to 25 h are spent.
  Date/Author: 2026-11-23, agent.

- Decision: the patch gate is mean lesion F1 of at least 0.6959 over the 5 folds, that is, no more than 0.02 below ResNet's 0.7159 under the same rule.
  Rationale: the patch script already prints lesion F1 (benign against malignant, on lesion patches only) at the epoch it saves, and ResNet's values from `patch_pretrain_resnet_1536x864.log` are 0.7133, 0.6834, 0.7792, 0.6982 and 0.7056 (mean 0.7159). A second ensemble member may be slightly weaker if its mistakes differ, but a clearly weaker one pulls the average down. Using the existing measurement avoids re-adding code to `PatchPretrain.py`. The margin of 0.02 is about the size of the epoch-to-epoch noise seen in that log.
  Date/Author: 2026-11-23, agent.

- Decision: adopt ConvNeXt only if the equal-weight average of ResNet and ConvNeXt raises out-of-fold ROC-AUC by at least 0.005 over ResNet alone and does not lower the hard-benign AUC. The test set is scored once afterwards and does not change the verdict.
  Rationale: out-of-fold predictions cover 2,864 training rows, five times more than the 704 test rows, and choosing on the test set would overstate the result. Equal weights are used because tuning weights on these predictions did not carry over to the test set in earlier work. AUC is used rather than F1 because it does not depend on a threshold; F1 at 0.5 is reported alongside. The hard-benign AUC is used because benign lesions that needed a callback are where the current models fail, and they make up 76 percent of the test set's benign rows against 66 percent in training.
  Date/Author: 2026-11-23, agent.


- Decision (2026-11-24): ADOPT ConvNeXt-Tiny as an ensemble member with ResNet-50, by the approved out-of-fold rule. This was recorded before the test set was scored.
  Rationale: `compare_oof.py --split oof` with base ResNet and blend ResNet plus ConvNeXt (equal weights). AUC 0.9021 to 0.9091 (+0.0070, rule requires at least +0.005). Hard-benign AUC 0.8640 to 0.8745 (+0.0106, rule requires no drop). F1 at 0.5 0.7792 to 0.7803. ConvNeXt alone: AUC 0.8927, hard-benign 0.8591, F1 0.7627. Correlation with ResNet 0.886, lower than EfficientNet's 0.925, so its mistakes differ more.
  Date/Author: 2026-11-24, agent (by the rule approved by the owner on 2026-11-23).

## Outcomes & Retrospective

(2026-11-24) The plan is complete. ConvNeXt-Tiny trains with the existing recipe (`py ResNet.py --arch convnext_tiny ...`) and is adopted as an ensemble member by the approved out-of-fold rule.

The held-out test check (704 rows, 5-fold averages, flip TTA, bfloat16, threshold 0.5) was run once:

    ResNet-50 alone      auc 0.8561  hard-benign 0.8171  acc 0.7741  prec 0.6931  rec 0.7609  f1 0.7254
    ConvNeXt-Tiny alone  auc 0.8691  hard-benign 0.8341  acc 0.8082  prec 0.7640  rec 0.7391  f1 0.7514
    ResNet + ConvNeXt    auc 0.8700  hard-benign 0.8349  acc 0.7841  prec 0.7168  rec 0.7428  f1 0.7295
    (context) + EffNet   auc 0.8633  hard-benign 0.8251                                          f1 0.7222

Unlike EfficientNet, the gain carries over to the test set. Blend AUC rises by 0.0139 and hard-benign AUC by 0.0177. The correlation with ResNet is 0.932 on test, against EfficientNet's 0.957. That confirms ConvNeXt makes different mistakes. Adding EfficientNet as a third member makes the test result worse again; on test it should stay out.

Gaps. F1 0.80 is not reached. The blend's F1 (0.7295) is barely above ResNet's (0.7254), although its AUC is clearly higher. ConvNeXt alone has the best test F1 (0.7514) and accuracy (0.8082), mostly through higher precision (fewer false alarms). That is not a decision this plan may take: by OOF data ConvNeXt alone is weaker than ResNet (AUC 0.8927 against 0.9021), and preferring it on test numbers would be choosing on the test set. With 704 rows, F1 differences of about 0.02 are within sampling noise. The blend's higher AUC but flat F1 suggests that 0.5 is a poor threshold for the averaged score, but earlier work found that thresholds tuned on OOF data did not carry over to the test set. ConvNeXt's fold 4 (OOF AUC 0.826) is its weakest; ResNet's fold 4 is also its weakest.

Lessons. A different architecture family was what made averaging work; the same-family-style EfficientNet did not. The patch gate was a useful cheap check, and ConvNeXt passed it above ResNet. The run took 12.0 h against 14.2 h projected. Nothing about the web app has changed; serving ConvNeXt or the blend needs a separate plan, and should include the second-view (two-view) fusion and a threshold decision.


## Context and Orientation

The repository is at `A:\Projects\BreastCancerDetectionCNN` (Windows; Python is run as `py`, version 3.13; the GPU is an RTX 3070 Ti with 8 GB; PyTorch 2.10 and torchvision 0.25 are installed). Nothing in this plan needs a new package.

The data is CBIS-DDSM, a public set of scanned film mammograms. Its description files are `data/raw/csv/mass_case_description_train_set.csv`, `calc_case_description_train_set.csv`, `mass_case_description_test_set.csv` and `calc_case_description_test_set.csv`. Each row is one abnormality (a mass or a calcification). Its `pathology` column is MALIGNANT, BENIGN or BENIGN_WITHOUT_CALLBACK; the last two both count as benign (label 0) and MALIGNANT is label 1. BENIGN means a benign lesion that looked suspicious enough to need a follow-up; this plan calls malignant-against-BENIGN the "hard-benign" comparison. There are 2,864 training rows and 704 test rows (428 benign, 276 malignant). `DataSetAugmentation.py` defines `MammogramRawDataset`, which reads these rows in file order (mass first, then calcification) and gives each row's image, label and patient id.

Cross-validation: training rows are split into 5 parts ("folds") with `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, using labels for balance and patient ids as groups so no patient is in two folds. Each fold model trains on four parts and is checked on the fifth (its "validation" part). An out-of-fold (OOF) prediction for a training row is the score from the one fold model that did not train on it, so every training row gets an honest score. Every training script in the repository rebuilds exactly this split.

ROC-AUC (here just "AUC") is the probability that the model scores a randomly chosen malignant row higher than a randomly chosen benign row: 0.5 is guessing, 1.0 is perfect. It does not depend on any threshold.

`ResNet.py` trains ResNet-50 with 5-fold cross-validation. Its `CFG` class holds the settings. Its `ResNetWithAttnPool` class wraps torchvision's ResNet-50 (ImageNet weights) as attributes `layer0` (stem) to `layer4` (the four stages), then `attn_pool` (an `AttentionPool`: learned per-channel weights, then averaging over the image) and `fc` (a small classifier: Linear 2048→512, BatchNorm, GELU, Dropout 0.55, Linear 512→128, BatchNorm, GELU, Dropout 0.35, Linear 128→2). At start only `attn_pool` and `fc` train; `CFG.UNFREEZE_SCHEDULE = {5: ["layer4"], 10: ["layer3"]}` makes those stages trainable at epochs 5 and 10; `layer0` to `layer2` stay frozen. `get_optimizer` builds parameter groups by matching parameter names against `fc`, `attn_pool` and the stage names in the schedule. The optimizer is SAM (sharpness-aware minimization: each step takes two forward and backward passes, which tends to give models that generalise better) around AdamW. `build_model()` returns `ResNetWithAttnPool().to(CFG.DEVICE)` and is called by `train_fold`. `load_patch_backbone` loads `fold<k>_backbone.pth` from a `--patch-init` directory and checks that every missing key outside the head is absent, by testing names that start with `layer`. Checkpoints are written to `checkpoints_resnet_sam_<marker>_5fold/fold<k>_best.pth`, where marker is `grouped_1536x864_patchinit` for the current best run, and the per-epoch log goes to `training_logs/resnet_sam_<marker>_5fold_training_log.xlsx`. `CFG.MODEL_NAME = "resnet50"` exists but nothing reads it. The current best run used:

    py ResNet.py --image-hw 1536 864 --batch-size 8 --amp --patch-init checkpoints_patch_resnet_1536x864

`--amp` runs the forward passes in bfloat16 (a 16-bit number format that halves memory); models trained this way must be scored with `--amp` too. That run took 12.6 h for 257 epochs in total over 5 folds (about 176 s per epoch).

`PatchPretrain.py` is the patch pretraining stage. `make_patches.py` already cut 288×288 squares ("patches") around every training lesion and from normal tissue, at the 1536×864 image scale, into `data/patches_1536x864/` (index file `index.csv`). For each fold, `PatchPretrain.py` trains the whole-image model's network with a 3-class head (normal, benign, malignant) on that fold's training patients' patches for 12 epochs, keeps the epoch with the lowest validation loss, and saves only the backbone weights (names starting with `BACKBONE_PREFIX[model]`) to `checkpoints_patch_<model>_1536x864/fold<k>_backbone.pth`. It prints, per epoch, `Lesion F1` (benign against malignant F1 on lesion patches only) and, per fold, a `saved ...` line. Its `build_model(name)` builds the model and replaces the head with a 3-class `nn.Linear`.

`evaluate.py` provides `load_model(model_name, checkpoint_path, device)` (choices `resnet` and `efficientnet`) and `_collect_probs_and_labels`, which averages softmax probabilities over models and optionally over TTA (test-time augmentation: the image plus its horizontal and vertical flips). `oof_predict.py` writes per-row malignant probabilities, either OOF (`--split oof`) or on the test set averaged over the five fold models (`--split test`), to `eval_results/oof/<run directory without "checkpoints_">_<split>.csv` with columns `row,patient_id,side,view,kind,abnormality_id,image_uid,label,fold,prob`. Its `checkpoint_path` picks `fold<k>_best.pth` for ResNet-style runs. Existing reference files are `eval_results/oof/resnet_sam_grouped_1536x864_patchinit_5fold_oof.csv` (OOF AUC 0.9021, hard-benign AUC 0.8640, F1 at 0.5 0.7792) and `..._test.csv` (test AUC 0.8561, F1 0.7254), and the matching EfficientNet files (OOF AUC 0.8987, test AUC 0.8393, F1 0.7029).

torchvision's `convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)` has `features`, a list of 8 parts: index 0 is the stem (a 4×4 convolution with stride 4 plus layer normalization), indexes 1, 3, 5 and 7 are the four stages (3, 3, 9 and 3 blocks; 96, 192, 384 and 768 channels), and indexes 2, 4 and 6 are downsampling layers between stages. Its `classifier` is LayerNorm2d(768), Flatten, Linear(768, 1000). The weights file `convnext_tiny-983f1562.pth` is not yet in `~/.cache/torch/hub/checkpoints/` and will be downloaded from download.pytorch.org on first use. torchvision builds this model with stochastic depth 0.1 (in training mode, each block is randomly skipped with a small probability, a form of regularisation); this plan keeps that default.


## Plan of Work

Milestone 1, model code and checks. Create `ConvNeXt.py` with one class, `ConvNeXtWithAttnPool(nn.Module)`. Its constructor loads `models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)` and sets `self.layer0 = features[0]`, `self.layer1 = features[1]`, `self.layer2 = nn.Sequential(features[2], features[3])`, `self.layer3 = nn.Sequential(features[4], features[5])`, `self.layer4 = nn.Sequential(features[6], features[7], classifier[0])` (the pretrained final LayerNorm2d goes with the last stage, so `layer4` outputs normalized 768-channel features). Each downsampling layer goes with the stage after it, so the unfreeze schedule unfreezes a stage together with its entry. Then `self.attn_pool = AttentionPool(768)` and `self.fc` exactly as in `ResNetWithAttnPool` but with the first Linear taking 768 inputs. It freezes every parameter except `attn_pool` and `fc`, exactly as ResNet does, and `forward` runs `layer0` to `layer4`, `attn_pool`, `fc`. `AttentionPool` is imported from `ResNet` inside `ConvNeXt.py`. To avoid a circular import, `ResNet.py` imports `ConvNeXt` only inside `build_model`.

In `ResNet.py`, add `--arch` with choices `resnet50` (default) and `convnext_tiny`, which sets `CFG.MODEL_NAME`. `build_model()` returns `ConvNeXtWithAttnPool().to(CFG.DEVICE)` when `CFG.MODEL_NAME == "convnext_tiny"`, and otherwise exactly what it returns today. The output names use `convnext` in place of `resnet` when the arch is `convnext_tiny`. The checkpoint directory becomes `checkpoints_convnext_sam_<marker>_5fold` and the log name `convnext_sam_<marker>_5fold`, so nothing can overwrite a ResNet run. Nothing else in `ResNet.py` changes. The final summary banner still says "ResNet-50 v2"; it is cosmetic and is left alone.

In `PatchPretrain.py`, add `convnext` to the `--model` choices, a `build_model` branch that builds `ConvNeXtWithAttnPool()`, sets `model.fc = nn.Linear(768, 3)` and makes every parameter trainable (as the ResNet branch does), and `BACKBONE_PREFIX["convnext"] = "layer"`. In `evaluate.py`, add `convnext` to `load_model` (building `ConvNeXtWithAttnPool`) and to the `--model` choices. In `oof_predict.py`, add `convnext` to the `--model` choices and make `checkpoint_path` use `fold<k>_best.pth` for it, as for ResNet.

Then run a check in the scratchpad (not in the repository). Build the model; confirm that its state dict keys outside the head all start with `layer`, and that only `attn_pool` and `fc` are trainable at start. Then make `layer3` and `layer4` trainable, which is the heaviest setting, reached at epoch 10. Time 20 SAM training steps (two forward and backward passes each) in bfloat16 on random 1536×864 images at batch size 8 and record peak GPU memory. If batch 8 runs out of memory, repeat at batch 4 (the run then uses `--batch-size 4 --accum-steps 2`, which keeps 8 images per update), then at batch 2 with `--accum-steps 4`. Project the 5-fold time from the measured step time, 287 training steps per epoch (2,291 training rows / 8), the validation pass, and ResNet's 257 total epochs. The gate passes if some batch setting fits and the projected time is at most 30 h. If it fails, stop and report; do not add gradient checkpointing or other memory tricks without a new approval.

Non-regression: with no `--arch`, `py ResNet.py --help` must list the same options as before plus `--arch`, and `ResNet.build_model()` must return a `ResNetWithAttnPool`. `py evaluate.py --model resnet ...` on the existing best checkpoints must still print test F1 0.7254.

Milestone 2, patch pretraining and gate. Run `PatchPretrain.py --model convnext --image-hw 1536 864`, which writes `checkpoints_patch_convnext_1536x864/fold1_backbone.pth` to `fold5_backbone.pth`. Read the lesion F1 at each fold's saved epoch from the per-epoch lines and average the five. The gate passes if the mean is at least 0.6959 (ResNet: 0.7159). If it fails, stop, record the numbers and report; the long run is not started.

Milestone 3, whole-image run. Run `ResNet.py --arch convnext_tiny --image-hw 1536 864 --batch-size <from M1> [--accum-steps <from M1>] --amp --patch-init checkpoints_patch_convnext_1536x864`. Output goes to `checkpoints_convnext_sam_grouped_1536x864_patchinit_5fold/`. The run is done when its error log is empty and five `fold<k>_best.pth` files exist. It can be watched through the log's per-epoch lines.

Milestone 4, scoring and verdict. Run `oof_predict.py --model convnext` for `--split oof` and `--split test` with `--amp --tta`, exactly as the ResNet files were made. Create `compare_oof.py`. It takes `--split oof|test`, `--base FILE` and `--blend FILE [FILE ...]`. It checks that all files have the same number of rows, the same `row` and `label` columns and the expected row count for the split (2,864 or 704). It reads each row's pathology from the training or test CSVs, in `MammogramRawDataset` order (mass, then calcification, rows with an empty pathology dropped). It averages the `prob` columns of the blend files with equal weight. For the base and the blend it prints AUC, hard-benign AUC and F1, precision and recall at 0.5, and for every pair of input files it prints the Pearson correlation of their probabilities. On `--split oof` it prints `ADOPT` if the blend's AUC is at least the base's plus 0.005 and its hard-benign AUC is not lower, otherwise `REJECT`. On `--split test` it prints no verdict, only the line "held-out check; does not change the decision". Then run it once on OOF (base ResNet, blend ResNet plus ConvNeXt), record the verdict in the Decision Log, then run it once on test with the same files and record the result whatever it is. For context only, also print ConvNeXt alone (as a one-file blend) and the three-model average of ResNet, EfficientNet and ConvNeXt; these do not change the verdict.


## Concrete Steps

All commands run in `A:\Projects\BreastCancerDetectionCNN` from PowerShell or Git Bash. Long runs are started in the background with output going to log files, as earlier runs were.

Milestone 1 check (script in the scratchpad; the expected output has this shape, with real numbers filled in):

    py <scratchpad>\convnext_check.py
    head-only trainable: True; non-head keys start with 'layer': True
    batch 8: peak 6.9 GB, 3.1 s per SAM step -> projected 5-fold 21 h   (example)
    GATE PASS (batch 8, accum 1)

Non-regression:

    py ResNet.py --help        (lists --arch {resnet50,convnext_tiny} plus the earlier options)
    py evaluate.py --model resnet --checkpoint checkpoints_resnet_sam_grouped_1536x864_patchinit_5fold/fold1_best.pth ... fold5_best.pth --image-hw 1536 864 --amp --tta --out <scratchpad>\resnet_check.json
    -> ... f1=0.7254

Milestone 2:

    py PatchPretrain.py --model convnext --image-hw 1536 864 > patch_pretrain_convnext_1536x864.log 2> patch_pretrain_convnext_1536x864.err.log

Milestone 3 (batch settings from Milestone 1):

    py ResNet.py --arch convnext_tiny --image-hw 1536 864 --batch-size 8 --amp --patch-init checkpoints_patch_convnext_1536x864 > convnext_sam_grouped_1536x864_patchinit_5fold.log 2> convnext_sam_grouped_1536x864_patchinit_5fold.err.log

Milestone 4:

    py oof_predict.py --model convnext --run-dir checkpoints_convnext_sam_grouped_1536x864_patchinit_5fold --image-hw 1536 864 --amp --tta --split oof
    py oof_predict.py --model convnext --run-dir checkpoints_convnext_sam_grouped_1536x864_patchinit_5fold --image-hw 1536 864 --amp --tta --split test
    py compare_oof.py --split oof --base eval_results/oof/resnet_sam_grouped_1536x864_patchinit_5fold_oof.csv --blend eval_results/oof/resnet_sam_grouped_1536x864_patchinit_5fold_oof.csv eval_results/oof/convnext_sam_grouped_1536x864_patchinit_5fold_oof.csv
    py compare_oof.py --split test --base eval_results/oof/resnet_sam_grouped_1536x864_patchinit_5fold_test.csv --blend eval_results/oof/resnet_sam_grouped_1536x864_patchinit_5fold_test.csv eval_results/oof/convnext_sam_grouped_1536x864_patchinit_5fold_test.csv

Before any comparison is trusted, `compare_oof.py --split oof --base R --blend R` (ResNet against itself) must print AUC 0.9021, hard-benign AUC 0.8640 and REJECT. A file passed twice is listed once, so no correlation line is printed.


## Validation and Acceptance

Milestone 1 is accepted when the check prints the trainable-parameter and key-name confirmations, a peak memory figure and step time for a batch setting that fits, a projected time of at most 30 h, and GATE PASS; and when the non-regression commands give the outputs above (ResNet test F1 0.7254 unchanged). A GATE FAIL is a valid, recorded outcome that ends the plan.

Milestone 2 is accepted when the patch log has five `saved` lines and an empty error log, and the mean lesion F1 and the gate verdict are recorded in Progress. A failed gate is a valid, recorded outcome that ends the plan.

Milestone 3 is accepted when the run's error log is empty, five checkpoints exist and the per-fold best F1 lines are recorded in Progress.

Milestone 4 is accepted when the self-comparison check passes, the OOF verdict (ADOPT or REJECT, with AUC, hard-benign AUC, F1 at 0.5 and correlation) is in the Decision Log with a date, and the single test-set result (AUC, accuracy, precision, recall and F1 at 0.5, for ResNet alone, ConvNeXt alone and the blend) is recorded in Outcomes. REJECT is a valid outcome. The plan's end state is a working ConvNeXt option and a measured answer to "does a ConvNeXt-Tiny member help?", not necessarily F1 0.80. Changing what the web app serves needs a separate plan.


## Idempotence and Recovery

`PatchPretrain.py` skips folds whose backbone file already exists, so a crashed patch run is resumed by running the same command again. `ResNet.py` has no resume: if the whole-image run crashes, delete the half-written `checkpoints_convnext_sam_grouped_1536x864_patchinit_5fold/` (only this new directory) and restart it. `oof_predict.py` refuses to overwrite existing outputs without `--force`. `compare_oof.py` only reads files. No existing checkpoint, log or probability file is written to by any step: every new output has `convnext` in its name. To undo the plan completely, restore `ResNet.py`, `PatchPretrain.py`, `evaluate.py` and `oof_predict.py` with `git checkout -- <file>` (`oof_predict.py` is untracked; remove its `convnext` lines by hand instead), and delete `ConvNeXt.py`, `compare_oof.py` and the new `convnext` directories, logs and files.


## Artifacts and Notes

Reference numbers this plan compares against (all at 1536×864, bfloat16, flip TTA, 5-fold average on test):

    ResNet-50   OOF auc 0.9021  hard-benign 0.8640  f1@0.5 0.7792 | test auc 0.8561 acc 0.7741 prec 0.6931 rec 0.7609 f1 0.7254
    EffNet-B0   OOF auc 0.8987                       f1@0.5 0.7774 | test auc 0.8393 f1 0.7029
    ResNet patch-stage lesion F1 at saved epoch: 0.7133 0.6834 0.7792 0.6982 0.7056 (mean 0.7159)


## Interfaces and Dependencies

No new packages; torchvision 0.25 already provides `convnext_tiny` and `ConvNeXt_Tiny_Weights`.

In `ConvNeXt.py`:

    class ConvNeXtWithAttnPool(nn.Module):
        # attributes layer0..layer4, attn_pool (AttentionPool(768)), fc (same head as ResNetWithAttnPool, 768 inputs)
        def forward(self, x) -> Tensor  # (B, 2) logits

In `ResNet.py`: new option `--arch {resnet50,convnext_tiny}` (default `resnet50`); `build_model()` keeps its signature.

In `PatchPretrain.py`, `evaluate.py` (`load_model` and `--model`) and `oof_predict.py` (`--model`): a new choice `convnext`.

New file `compare_oof.py`:

    py compare_oof.py --split {oof,test} --base FILE --blend FILE [FILE ...]
    prints per-file and blend AUC, hard-benign AUC, F1/precision/recall at 0.5, pairwise Pearson correlation; on oof, ADOPT or REJECT
