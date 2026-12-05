# Serve the patch-pretrained 1536 by 864 models in the web app, in 16-bit

This ExecPlan is a living document. The sections `Progress`, `Surprises & Discoveries`, `Decision Log`, and `Outcomes & Retrospective` must be kept up to date as work proceeds.

This repository does not check in a copy of PLANS.md. The authoring and execution rules for this document live at `~/.agents/PLANS.md` on the machine of whoever is running this plan. This document must be maintained in accordance with that file. It builds on the checked-in ExecPlan `specs/resnet-1536x864-and-patch-pretraining.md`, which trained the models this plan serves; everything needed from it is restated below.

## Approval

Status: Approved

Approved by: Repository owner, chat instruction on 2026-10-26: "approved"

Date: 2026-10-26

Approved scope: edit `eval_results/selected_models.json` (both entries), `inference.py` (opt-in 16-bit inference per model) and `gradcam.py` (heatmaps in the same precision as the prediction). No change to `app.py`, the templates, the training scripts or `evaluate.py`.

## Purpose / Big Picture

The project classifies mammograms as benign or malignant with two networks, a ResNet-50 and an EfficientNet-B0, served together by a Flask web app (`py app.py`, then open http://127.0.0.1:5000). The page shows each model's verdict with a confidence, a Grad-CAM heatmap per model (a coloured overlay showing which image regions drove that model's output), and a blended "Combined answer".

Today the app serves older, weaker models: a ResNet-50 trained at 512 by 288 pixels (held-out accuracy 0.713, F1 0.660) and an EfficientNet-B0 from August trained at 224 by 224 (held-out accuracy 0.618, served with a decision threshold of 0.302). The project's best models are the "patch-pretrained" 1536 by 864 runs: ResNet-50 held-out accuracy 0.774, F1 0.725; EfficientNet-B0 accuracy 0.751, F1 0.703. After this plan, a user uploading a mammogram gets verdicts and heatmaps from those best models.

A side effect the user will see: with both models at threshold 0.5, a model can no longer say "Malignant" with a confidence below 50 percent. That happens today because the old EfficientNet calls anything above 0.302 malignant while the page shows the raw probability as confidence (seen on 2026-10-26: "EfficientNet-B0 Malignant, Confidence 40.8%").

## Progress

- [x] (2026-10-26) Milestone 1: backed up `eval_results/selected_models.json` to the scratchpad; added the `amp` flag to `inference.py` and `gradcam.py`. With the old selection the four test images gave exactly the verdicts and confidences in Artifacts and Notes (PASS). Switched both entries. With the new selection: 1-131 ResNet Benign 58.8%, EfficientNet Benign 61.3%, Combined Benign 60.0%; 1-009 ResNet Malignant 58.5%, EfficientNet Benign 55.7%, Combined Malignant 51.5%; 1-250 Malignant 87.8% / 87.6% / 87.7%; 1-145 Malignant 95.0% / 97.8% / 96.4%. Peak GPU memory 1,837 MB (old selection: 873 MB).
- [x] (2026-10-26) Milestone 2: serving path over all 704 held-out images (430 s): ResNet acc 0.7741, prec 0.6931, rec 0.7609, F1 0.7254; EfficientNet acc 0.7514, prec 0.6613, rec 0.7500, F1 0.7029. Both equal the recorded `evaluate.py --amp` numbers to four decimals (PASS). Combined answer: acc 0.7571, prec 0.6646, rec 0.7681, F1 0.7126.
- [x] (2026-10-26) Milestone 3: app restarted (ready in about 14 s). Four uploads HTTP 200 with two heatmaps each, 1.12 to 1.64 s; five timed repeats 1.09 to 1.12 s (median 1.10 s, under the 2 s target). Empty form and `.txt` show "Please upload a .jpg, .jpeg, or .png image."; fake `.jpg` shows "Could not read that file as an image."; no heatmap errors in the server log. All verdict confidences are at least 50 percent. Heatmaps for 1-250 (malignant) show both models focused on the same small spot in the lower breast, with no weight on the background (PASS).
- [x] Write Outcomes & Retrospective.

## Surprises & Discoveries

- Observation: the Combined answer (accuracy-weighted average of the two models) scores below ResNet alone on the held-out set: F1 0.7126 against 0.7254, accuracy 0.7571 against 0.7741.
  Evidence: Milestone 2 output. Changing the blend is out of this plan's scope; recorded for the team.

- Observation: the new heatmaps are much more focused than the old ones. The old 512 by 288 / 224 by 224 models spread weight over the nipple and black background; the new models mark one compact region inside the breast, and the two models agree on it.
  Evidence: `heat3_0.jpg` / `heat3_1.jpg` before and after, image 1-250.

## Decision Log

- Decision: serve the two patch-pretrained 1536 by 864 five-fold ensembles: `checkpoints_resnet_sam_grouped_1536x864_patchinit_5fold/fold{1..5}_best.pth` and `checkpoints_efficientnet_sam_grouped_1536x864_patchinit_5fold/best_model_fold_{1..5}.pth`.
  Rationale: the project picks models by validation data, never by test results. These two runs have the highest mean validation F1 of every run for each architecture (0.777 each). They also have the best held-out results, so the choice is not in tension with the test set. A five-fold ensemble (the average of the five models trained on different cross-validation splits) is used, as the app already does for ResNet.
  Date/Author: 2026-10-26, agent.

- Decision: run these models in 16-bit (bfloat16) inside the app, controlled by a new optional `"amp": true` field per entry in `selected_models.json`. Entries without the field keep running in 32-bit exactly as today.
  Rationale: these models were trained with 16-bit mixed precision (the `--amp` option of `ResNet.py` and `EfficientNet.py`). The training plan measured that a model ranks images best in the precision it was trained in: for example ResNet 1536 by 864 validation AUC 0.891 in 16-bit against 0.855 in 32-bit. All their recorded held-out numbers were measured with `evaluate.py --amp`. A per-entry flag mirrors how `image_hw` is already handled, keeps the old checkpoints servable, and makes a rollback a one-file change.
  Date/Author: 2026-10-26, agent.

- Decision: Grad-CAM heatmaps run in the same precision as the prediction they explain, with the activations and gradients converted to 32-bit before the heatmap arithmetic.
  Rationale: the heatmap is meant to explain the verdict shown; computing it in a different precision would explain a slightly different model. bfloat16 has few significant digits, so averaging and normalising in 32-bit avoids visible banding.
  Date/Author: 2026-10-26, agent.

- Decision: both entries use threshold 0.5, and `"accuracy"` is each ensemble's recorded held-out accuracy (ResNet 0.7741, EfficientNet 0.7514).
  Rationale: 0.5 is the threshold every held-out number was measured at. The app uses `"accuracy"` as each model's weight in the Combined answer and shows it on the page as "Test-set accuracy", so it must be the measured value for the served model. No new threshold is tuned, because tuning on the test set would be dishonest and tuning on validation data is out of scope.
  Date/Author: 2026-10-26, agent.

- Decision: the 2-second latency target from the project plan is measured and reported, but missing it does not block the switch.
  Rationale: 1536 by 864 is 9 times the pixels of 512 by 288, and the app runs ten models (five per architecture) three times each for test-time augmentation plus ten Grad-CAM passes, so time per upload will rise. Accuracy is the semester's primary criterion; if the time is too high the team can decide on a follow-up (for example fewer flips or a single fold for heatmaps). That follow-up is not in this plan.
  Date/Author: 2026-10-26, agent.

## Outcomes & Retrospective

The web app now serves the patch-pretrained 1536 by 864 ensembles in 16-bit, and its predictions reproduce the recorded held-out results exactly (ResNet accuracy 0.774, F1 0.725; EfficientNet accuracy 0.751, F1 0.703). Upload-to-result time with both heatmaps is about 1.1 s, under the 2 s target. Both thresholds are now 0.5, so the page no longer shows a "Malignant" verdict below 50 percent confidence. Remaining: the Combined answer is weaker than ResNet alone (see Surprises); deciding how to blend is a team decision for a follow-up plan. Rollback is restoring the committed `eval_results/selected_models.json`.

## Context and Orientation

All paths are relative to the repository root `A:\Projects\BreastCancerDetectionCNN`. Python is run with `py` (Python 3.13, PyTorch 2.10 with CUDA on an 8 GB RTX 3070 Ti, which supports bfloat16).

`eval_results/selected_models.json` tells the app what to serve. It has two entries, `resnet` and `efficientnet`. Each has `checkpoint` (one path or a list of paths; a list is an ensemble whose softmax probabilities are averaged), `accuracy` (used as the model's blending weight and shown on the page), `threshold` (the malignant probability above which the verdict is "Malignant") and optionally `image_hw` (height and width the image is resized to; absent means 224 by 224). It is tracked by git; the committed version is the one currently served.

`inference.py` reads that file. `load_selected_models(device)` returns a dict mapping each name to a 4-tuple `(loaded_models, accuracy, threshold, image_hw)`. `_predict_single(model_or_models, image_tensor, device, threshold)` runs each model on the image and its horizontal and vertical flips (test-time augmentation, "TTA"), averages, and returns `(label, malignant_prob, confidence)`. `predict(image, models)` calls it for both architectures and blends the two probabilities weighted by accuracy into the Combined answer.

`gradcam.py` (added on 2026-10-25 by a teammate) wraps `predict`. `predict_with_heatmaps(image, models)` calls `predict`, then for each architecture unpacks `loaded_models, _weight, _threshold, image_hw = models[name]` and calls `heatmap_overlay`, which calls `compute_cam_ensemble`, which calls `compute_cam(model, image_tensor, class_idx)` once per fold model. `compute_cam` hooks the last convolutional block, runs a forward pass with gradients enabled, and takes the gradient of the chosen class score with respect to that block's output. `app.py` calls `load_selected_models` once at start-up and `predict_with_heatmaps` per upload.

`evaluate.py` measures held-out metrics. Its `build_test_dataset(size)` returns a loader over the 704 held-out images (428 benign, 276 malignant) and its forward passes run inside `torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp)`. "Autocast" is PyTorch's switch that runs most operations of a block of code in a lower precision while weights stay 32-bit. The recorded results for the two models served by this plan are in `eval_results/resnetsamgrouped1536x864patchinit_5fold_ensemble_test_metrics.json` (accuracy 0.7741, F1 0.7254) and `eval_results/samgrouped1536x864patchinit_efficientnet_5fold_ensemble_test_metrics.json` (accuracy 0.7514, F1 0.7029), both with TTA, threshold 0.5 and `"amp": true`.

## Plan of Work

In `inference.py`, `load_selected_models` reads `amp = bool(entry.get("amp", False))` and stores it as a fifth tuple element: `(loaded, accuracy, threshold, image_hw, amp)`. `_predict_single` gains a parameter `amp=False` and wraps its existing `torch.no_grad()` block with `torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp)`, the same construct `evaluate.py` uses; the softmax result is converted with `.float()` before averaging. `predict` unpacks the five-element tuples and passes each model's `amp` to `_predict_single`.

In `gradcam.py`, `compute_cam` gains a parameter `amp=False`; its forward pass and gradient call run inside the same autocast block, and `act` and `grad` are converted with `.float()` before computing the weights and the map. `compute_cam_ensemble` and `heatmap_overlay` gain the same `amp=False` parameter and pass it down. `predict_with_heatmaps` unpacks the five-element tuple and passes `amp`. The docstring line that says EfficientNet stays at 224 by 224 is updated to say each entry's `image_hw` and `amp` come from `selected_models.json`. The standalone `__main__` check is left unchanged (it calls `compute_cam` without `amp`, which keeps working).

In `eval_results/selected_models.json`, both entries are replaced as given in Concrete Steps.

## Concrete Steps

Working directory for every command: `A:\Projects\BreastCancerDetectionCNN`. Stop the running app first (close its terminal or end its background task).

Milestone 1. Copy `eval_results/selected_models.json` to the session scratchpad as a backup. Make the `inference.py` and `gradcam.py` edits above. Before changing the JSON, run a scratchpad script that loads the current (old) selection with `load_selected_models` and calls `predict_with_heatmaps` on the four test images used on 2026-10-26; the four verdicts and confidences must equal the ones recorded in Artifacts and Notes (old entries have no `amp`, so behaviour must be unchanged). Then write the new file:

    {
      "resnet": {"checkpoint": ["checkpoints_resnet_sam_grouped_1536x864_patchinit_5fold/fold1_best.pth", ... fold5_best.pth], "accuracy": 0.7741, "threshold": 0.5, "image_hw": [1536, 864], "amp": true},
      "efficientnet": {"checkpoint": ["checkpoints_efficientnet_sam_grouped_1536x864_patchinit_5fold/best_model_fold_1.pth", ... best_model_fold_5.pth], "accuracy": 0.7514, "threshold": 0.5, "image_hw": [1536, 864], "amp": true}
    }

(The five paths are written out in full in the real file.)

Milestone 2. Run a scratchpad script (with an `if __name__ == "__main__":` guard, because Windows data-loader workers re-run the script otherwise) that loads the new selection with `load_selected_models`, iterates over `MammogramRawDataset(["mass_test", "calc_test"])` from `DataSetAugmentation.py`, opens each image as RGB, calls `inference.predict`, and prints each architecture's accuracy, precision, recall and F1 at its threshold. Expected: ResNet accuracy about 0.774 and F1 about 0.725; EfficientNet about 0.751 and 0.703.

Milestone 3. Start the app with `py app.py` in the background and wait for HTTP 200 from `http://127.0.0.1:5000/`. With `curl -F "mammogram=@<path>"` post the same four test images, an empty form, a `.txt` file and a text file named `.jpg`. Extract the two heatmaps of each response from their `data:image/jpeg;base64,` sources and view them. Time five uploads after the first.

## Validation and Acceptance

Milestone 1 is accepted when the old-selection check reproduces the recorded verdicts and confidences exactly, and `git diff --stat` shows only `inference.py`, `gradcam.py` and `eval_results/selected_models.json` changed (plus this spec).

Milestone 2 is accepted when each architecture's accuracy and F1 from the serving code are within 0.005 of the recorded `evaluate.py --amp` numbers (0.7741 / 0.7254 ResNet, 0.7514 / 0.7029 EfficientNet). Small differences are possible because `evaluate.py` runs images in batches and bfloat16 results can depend slightly on batch composition; anything larger means the serving path differs from evaluation and must be investigated before the app is used.

Milestone 3 is accepted when every image upload returns HTTP 200 with both verdicts, a Combined answer and two heatmaps; no `[gradcam] ... heatmap failed` line appears in the server output; every "Malignant" or "Benign" verdict shows a confidence of at least 50 percent; the heatmaps sit over the breast in the same orientation as the image; the empty form and `.txt` cases show "Please upload a .jpg, .jpeg, or .png image."; the fake `.jpg` shows "Could not read that file as an image."; and the median of the five timed uploads is recorded (target under 2 seconds, not blocking, see Decision Log).

## Idempotence and Recovery

All checks are read-only and can be rerun. To roll back, copy the scratchpad backup over `eval_results/selected_models.json` (or `git checkout -- eval_results/selected_models.json`, since the served version is committed) and restart the app; the code changes are harmless with the old file because entries without `amp` behave exactly as before. If the GPU runs out of memory at start-up with ten 1536 by 864 models, stop and record it in Surprises & Discoveries before changing anything else.

## Artifacts and Notes

Old-selection results on 2026-10-26 (app as committed in a7179a0), for the Milestone 1 no-change check:

    data/raw/jpeg/1.3.6.1.4.1.9590.100.1.2.425213484410239833714365459492776435560/1-131.jpg (benign): ResNet Benign 50.6%, EfficientNet Malignant 45.5%, Combined Benign 52.4%
    data/raw/jpeg/1.3.6.1.4.1.9590.100.1.2.294952853511537098119387895571621083826/1-009.jpg (benign): ResNet Malignant 72.4%, EfficientNet Malignant 40.8%, Combined Malignant 57.7%
    data/raw/jpeg/1.3.6.1.4.1.9590.100.1.2.123937719512916030240534490940177572702/1-250.jpg (malignant): ResNet Malignant 82.6%, EfficientNet Malignant 71.3%, Combined Malignant 77.4%
    data/raw/jpeg/1.3.6.1.4.1.9590.100.1.2.132656983910181108503657484122092972733/1-145.jpg (malignant): ResNet Malignant 86.0%, EfficientNet Malignant 70.5%, Combined Malignant 78.8%

Upload times with the old models, including heatmaps: 0.69 to 0.89 seconds after a 12-second first request.

## Interfaces and Dependencies

No new libraries. At the end of this plan:

In `inference.py`, `load_selected_models(device)` returns `{name: (loaded_models, accuracy: float, threshold: float, image_hw: tuple | None, amp: bool)}` and `_predict_single(model_or_models, image_tensor, device, threshold, amp=False)` exists. `predict(image, models)` keeps its signature and return shape.

In `gradcam.py`, `compute_cam(model, image_tensor, class_idx, amp=False)`, `compute_cam_ensemble(model_or_models, image_tensor, class_idx, amp=False)` and `heatmap_overlay(model_or_models, image_tensor, original_image, class_idx, amp=False)` exist. `predict_with_heatmaps(image, models)` keeps its signature and return shape.
