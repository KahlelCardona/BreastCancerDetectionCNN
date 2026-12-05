# Reorganize the repository into a `bcd` code package and an `outputs/` folder

This ExecPlan is a living document. The sections `Progress`, `Surprises & Discoveries`, `Decision Log`, and `Outcomes & Retrospective` must be kept up to date as work proceeds.

This document must be maintained in accordance with `~/.agents/PLANS.md` (the PLANS.md file lives in the user's home directory, not in this repository).


## Approval

Status: Approved
Approved by: repository owner (replied "approve" in the Claude Code session; recorded by Claude at the owner's instruction)
Date: 2026-12-05
Approved scope: Milestones 0-3 as written in this plan, with the package at `bcd/` (not `src/bcd/`). The owner commits the current uncommitted work before Milestone 1 begins.


## Purpose / Big Picture

Today the top level of `A:\Projects\BreastCancerDetectionCNN` holds 17 Python scripts, about 25 `checkpoints_*` folders, about 13 `plots_*` folders, and about 45 `*.log` / `*.err.log` files side by side. Finding the code you want, or the results of a given run, means scrolling through all of it. After this change the top level contains only `app.py`, `README.md`, `requirements.txt`, `.gitignore`, and six folders: `bcd/` (all code, grouped by purpose), `outputs/` (everything training and evaluation produce), `data/`, `docs/`, `specs/`, and `.git/`.

Nothing about what the program computes changes. Every training, evaluation, and web-app command still works; only the way you invoke the scripts changes, from `py ResNet.py ...` to `py -m bcd.models.resnet ...`, always run from the repository root. You can see it working by starting the web app and getting the same malignant probabilities for a test mammogram as before the move, and by re-scoring the test set with a saved model and getting identical probabilities.

The user explicitly chose this scope ("Folders + package") over a lower-risk "folders only" option and a higher-risk "full refactor" option that would also have rewritten code inside files. The user also approved deleting a specific list of stale files (see Plan of Work, Milestone 2).


## Progress

- [x] (2026-12-05) Plan approved by the owner.
- [x] (2026-12-05) Milestone 0: owner committed prior work (commit d780c3f "convnext"); baselines captured (web POST 200, 37688-byte page; ResNet patch-init test re-score n=704 auc=0.8546 f1=0.7150).
- [x] (2026-12-05) Milestone 1: 16 modules + templates/ + static/ moved with git mv into bcd/; 30 import lines rewritten; Flask folders set; all modules import; all 7 CLIs print --help.
- [x] (2026-12-05) Milestone 2: 25 checkpoint dirs, 13 plot dirs, training_logs/, eval_results/ and 25 non-empty logs moved into outputs/; 20 empty .err.log files, the .pid, app.log, __pycache__ and the Word lock file deleted; path strings and mkdir(parents=True) updated; selected_models.json repointed (10/10 paths exist).
- [x] (2026-12-05) Milestone 3: WEB SAME and OOF SAME (byte-identical); default OOF filename unchanged; README structure and run sections rewritten; leftover-reference grep clean.
- [ ] Remaining for the owner: review and commit (`git add -A` so git records the output-folder moves as renames).


## Surprises & Discoveries

- Observation: Several output folders are created with `Path.mkdir(exist_ok=True)`, which fails when the parent folder does not exist. Once output paths gain an `outputs/...` parent, these calls must use `parents=True`.
  Evidence: `DataSetAugmentation.py:23,25`, `ResNet.py:35,573`, `EfficientNet.py:247,248`, `PatchPretrain.py:110`, `evaluate.py:146`, `training_log.py:12`.

- Observation: Importing `DataSetAugmentation.py` creates the `checkpoints/` and `plots/` folders as a side effect (class-body code in `Config`). This behavior is preserved, just pointed at the new paths.

- Observation: All saved model files are plain weight dictionaries (`torch.save(model.state_dict(), ...)`, and `PatchPretrain.py` saves a dict of tensors), so renaming or moving the Python modules does not affect loading any `.pth` file.

- Observation: The step order in the first move script swept `app.log` into `outputs/logs/` before the delete step ran. It was then deleted from there, as approved. Final state matches the plan.
  Evidence: `head -2 outputs/logs/app.log` showed the Flask banner; removed, leaving 25 logs.

- Observation: Git's "LF will be replaced by CRLF" warnings are noise from `core.autocrlf=true`. Files were LF in HEAD and still are; sed did not change line endings.

- Observation: Output folders moved with plain `mv` show in `git status` as deletions plus untracked `outputs/` until staged; `git add -A` lets git detect them as renames.

- Observation: `validate.py` is not imported anywhere. It checks whether an uploaded image looks like a mammogram, so it is placed with the web-app code.


## Decision Log

- Decision: Name the package `bcd` ("breast cancer detection") and put it at the repository root, not under `src/bcd`.
  Rationale: The preview shown to the user said `src/bcd/`. A `src/` layout requires either `pip install -e .` (a new `pyproject.toml`) or setting `PYTHONPATH` before every command. With `bcd/` at the root, `py -m bcd.models.resnet` works from the repository root with no install step, which keeps the change smaller. If the user prefers `src/bcd`, this is the one item to change at approval time.
  Date/Author: 2026-12-05 / Claude

- Decision: Keep `ResNet.py` and `EfficientNet.py` as single files (each holds both the network definition and its training loop) and place them in `bcd/models/`.
  Rationale: The user chose not to have code inside files rewritten. Splitting model from training loop is the "full refactor" option.

- Decision: Paths stay relative to the current working directory (the repository root), as they are today, rather than computed from `__file__`.
  Rationale: Preserves current behavior and keeps each path edit a one-line string change. Commands must be run from the repository root, which is already true today.

- Decision: Rename output folders by dropping their `checkpoints_` / `plots_` prefix and nesting them: `checkpoints_<run>` becomes `outputs/checkpoints/<run>` and `plots_<run>` becomes `outputs/plots/<run>`. The two prefix-less folders `checkpoints/` and `plots/` (the defaults in `DataSetAugmentation.Config`) become `outputs/checkpoints/default/` and `outputs/plots/default/`.
  Rationale: Run names stay recognizable and the OOF (out-of-fold) result filenames, which are derived from the run folder name minus `checkpoints_`, come out identical.

- Decision: Do not edit the old ExecPlans in `specs/` or the `"checkpoints"` fields inside old `eval_results/*_test_metrics.json` files, even though they mention old paths.
  Rationale: They are historical records of past runs. Only `selected_models.json` is edited, because the web app reads it to find checkpoints.

- Decision: Rename modules to lowercase snake_case as they move (for example `DataSetAugmentation.py` to `bcd/data/dataset.py`).
  Rationale: Standard Python naming for package modules, and the names now say what each file is. The full mapping is in Plan of Work.


## Outcomes & Retrospective

(2026-12-05) Completed as planned. The top level now holds only `app.py`, `README.md`, `requirements.txt`, `.gitignore`, `bcd/`, `outputs/`, `data/`, `docs/`, `specs/`. Behavior is unchanged: the web app returns a byte-identical page (verdicts, confidences and heatmaps) for the baseline image, and re-scoring the 704-image test set with the moved ResNet checkpoints produced a byte-identical CSV. Training was not re-run; its changes are path strings and `mkdir(parents=True)`, covered by the import and `--help` checks. Lesson: in move scripts, delete before sweeping by glob.


## Context and Orientation

This repository trains image classifiers that label a mammogram crop as benign or malignant, using the CBIS-DDSM dataset (CSV metadata in `data/raw/csv/`, JPEG images in `data/raw/jpeg/<uid>/`). Three network types are trained: ResNet-50, EfficientNet, and ConvNeXt-Tiny. Each training run uses k-fold cross-validation (the training data is split into k parts, called folds; k models are trained, each holding out one fold for validation), and saves one checkpoint (a `.pth` file of model weights) per fold.

The current top-level Python files and what they do:

`DataSetAugmentation.py` defines the dataset loader `MammogramRawDataset`, image transforms, and a shared `Config`. `ResNet.py` defines `ResNetWithAttnPool` and its training loop and CLI. `ConvNeXt.py` defines `ConvNeXtWithAttnPool`, which reuses `AttentionPool` from `ResNet.py` and is trained via `ResNet.py --arch convnext_tiny`. `EfficientNet.py` defines `create_efficientnet` and its own training loop and CLI. `losses.py`, `optimizers.py` (the SAM optimizer), and `training_log.py` (writes per-run Excel logs) support training. `make_patches.py` cuts small lesion patches out of the images into `data/patches_<H>x<W>/`, and `PatchPretrain.py` pretrains network backbones on those patches. `evaluate.py` scores checkpoints on the test set; `oof_predict.py` writes per-image probabilities to CSV; `compare_oof.py` compares those CSVs; `CompareModels.py` is a Tkinter desktop viewer for training plots. `app.py` is a Flask web app (a small Python web server) that serves `templates/index.html` and `static/`, and uses `inference.py` (loads the models listed in `eval_results/selected_models.json`) and `gradcam.py` (draws heatmaps showing which image regions drove the prediction). `validate.py` is unused.

All scripts import each other by bare module name (for example `from DataSetAugmentation import Config`) and all file paths are relative strings such as `Path("checkpoints_resnet")`, so everything must be run from the repository root. The Python interpreter on this machine is invoked as `py` (Python 3.13, PyTorch 2.10 with CUDA available); `python` is not on PATH.

At the time of writing, `git status` shows uncommitted modifications to `PatchPretrain.py`, `ResNet.py`, `evaluate.py`, `gradcam.py`, `inference.py`, `eval_results/selected_models.json`, and untracked files including `ConvNeXt.py`, `oof_predict.py`, `compare_oof.py`. Model weights (`*.pth`) and `data/patches_*/` are ignored by git (`.gitignore`).


## Plan of Work

### Milestone 0: safety net and baselines

Before anything moves, the user commits (or stashes) the current uncommitted work so the reorganization is a separate, reviewable, revertible change. The agent does not commit (PLANS.md forbids modifying the commit graph). Then, with the old layout, capture two baselines into the session scratchpad directory (outside the repository): the web-app result for one fixed test image, and a full test-set re-scoring by the ResNet patch-init ensemble. Commands are in Concrete Steps. At the end of this milestone, two baseline files exist and nothing in the repository has changed.

### Milestone 1: move the code into the `bcd` package

Create these folders, each with an empty `__init__.py` (an `__init__.py` file marks a folder as a Python package so `import bcd.models.resnet` works): `bcd/`, `bcd/data/`, `bcd/models/`, `bcd/training/`, `bcd/evaluation/`, `bcd/webapp/`. Move files with `git mv` where tracked (so git records them as renames) and plain `mv` where untracked:

    DataSetAugmentation.py -> bcd/data/dataset.py
    make_patches.py        -> bcd/data/make_patches.py
    ResNet.py              -> bcd/models/resnet.py
    EfficientNet.py        -> bcd/models/efficientnet.py
    ConvNeXt.py            -> bcd/models/convnext.py
    losses.py              -> bcd/training/losses.py
    optimizers.py          -> bcd/training/optimizers.py
    training_log.py        -> bcd/training/training_log.py
    PatchPretrain.py       -> bcd/training/patch_pretrain.py
    evaluate.py            -> bcd/evaluation/evaluate.py
    oof_predict.py         -> bcd/evaluation/oof_predict.py
    compare_oof.py         -> bcd/evaluation/compare_oof.py
    CompareModels.py       -> bcd/evaluation/compare_models.py
    inference.py           -> bcd/webapp/inference.py
    gradcam.py             -> bcd/webapp/gradcam.py
    validate.py            -> bcd/webapp/validate.py
    templates/             -> bcd/webapp/templates/
    static/                -> bcd/webapp/static/

`app.py` stays at the root as the single obvious entry point for the web app.

Then rewrite every local import to its absolute package path, including the imports inside functions (these "lazy" imports exist to avoid a circular import between `resnet.py` and `convnext.py`, and must stay inside their functions). The mapping is mechanical: `DataSetAugmentation` becomes `bcd.data.dataset`, `ResNet` becomes `bcd.models.resnet`, `EfficientNet` becomes `bcd.models.efficientnet`, `ConvNeXt` becomes `bcd.models.convnext`, `losses`/`optimizers` become `bcd.training.losses`/`bcd.training.optimizers`, `evaluate` becomes `bcd.evaluation.evaluate`, and `inference`/`gradcam` become `bcd.webapp.inference`/`bcd.webapp.gradcam`. The plain `import training_log` lines in `resnet.py` and `efficientnet.py` become `from bcd.training import training_log`, so the existing `training_log.LOG_DIR` and `training_log.append_row`-style calls keep working unchanged. Affected lines (old file:line): `ConvNeXt.py:10`, `EfficientNet.py:18-22`, `PatchPretrain.py:26,56,60,64`, `ResNet.py:15,19,20,246`, `app.py:3,6`, `evaluate.py:12,27,30,33`, `gradcam.py:164,165,190,191,192`, `inference.py:8,9`, `make_patches.py:21`, `oof_predict.py:23,24`.

In `app.py`, change `Flask(__name__)` to `Flask(__name__, template_folder="bcd/webapp/templates", static_folder="bcd/webapp/static")`. Flask resolves these relative to the folder containing `app.py`, and the template's `url_for('static', ...)` links keep working because the URL path stays `/static`.

Update usage text that names the old files so `--help` and docstrings are not misleading: `ConvNeXt.py:5` ("Train with: py -m bcd.models.resnet --arch convnext_tiny ..."), `compare_oof.py:3`, `gradcam.py:26,185,195`. Mentions such as "mirrors ResNet.py" in comments are updated to the new module name only where they would otherwise point at a file that no longer exists.

At the end of Milestone 1 every module imports cleanly and every CLI prints its help, but output paths still point at the old top-level folders.

### Milestone 2: move outputs into `outputs/` and update paths

Create `outputs/` with subfolders `checkpoints/`, `plots/`, `logs/`. Move `checkpoints_<run>/` to `outputs/checkpoints/<run>/` for every such folder, `checkpoints/` to `outputs/checkpoints/default/`, `plots_<run>/` to `outputs/plots/<run>/`, `plots/` to `outputs/plots/default/`, `training_logs/` to `outputs/training_logs/`, `eval_results/` to `outputs/eval_results/`, and every non-empty top-level `*.log` and `*.err.log` file to `outputs/logs/` (the only two non-empty `.err.log` files are `efficientnet_sam_grouped_1024x576_5fold.err.log` and `resnet_retrain_aug.err.log`).

Delete, as approved by the user: every 0-byte `*.err.log` at the top level, `resnet_retrain_aug.pid`, `app.log`, `__pycache__/`, and `docs/~$lestone5_Progress_Evaluation_Fall2026.docx` (a Word lock file left behind by an editor; it is not a document).

Update the hardcoded paths (old file:line, now in the new file):

    dataset.py:22-25         Path("checkpoints") -> Path("outputs/checkpoints/default"); Path("plots") -> Path("outputs/plots/default"); both mkdir calls get parents=True
    resnet.py:34-35          Path("checkpoints_resnet") -> Path("outputs/checkpoints/resnet"); mkdir parents=True
    resnet.py:573            mkdir parents=True
    resnet.py:660            f"checkpoints_{prefix}_sam_{marker}_5fold" -> f"outputs/checkpoints/{prefix}_sam_{marker}_5fold"
    resnet.py:610-613        help text: new checkpoint and training-log paths
    efficientnet.py:34-35    Path("checkpoints_efficientnet_sam_grouped_5fold") -> Path("outputs/checkpoints/efficientnet_sam_grouped_5fold"); same for plots
    efficientnet.py:247-248  mkdir parents=True
    efficientnet.py:487-488  f"checkpoints_efficientnet_sam_..." -> f"outputs/checkpoints/efficientnet_sam_..."; same for plots
    efficientnet.py:438-443  help text: new paths
    patch_pretrain.py:109    f"checkpoints_patch_{args.model}_{H}x{W}" -> f"outputs/checkpoints/patch_{args.model}_{H}x{W}"
    patch_pretrain.py:110    mkdir parents=True
    training_log.py:5,12     Path("training_logs") -> Path("outputs/training_logs"); mkdir parents=True
    evaluate.py:144,146      Path("eval_results") -> Path("outputs/eval_results"); mkdir parents=True
    oof_predict.py:77        Path("eval_results/oof") / f"{run_dir.name.removeprefix('checkpoints_')}_..." -> Path("outputs/eval_results/oof") / f"{run_dir.name}_..."
    oof_predict.py:10        docstring: new default output path
    inference.py:11          Path("eval_results/selected_models.json") -> Path("outputs/eval_results/selected_models.json")
    compare_models.py:12-13  Path("plots_efficientnet") -> Path("outputs/plots/efficientnet"); Path("plots_resnet") -> Path("outputs/plots/resnet")

In `outputs/eval_results/selected_models.json`, replace each `"checkpoints_` prefix with `"outputs/checkpoints/` (ten paths, five per model). Data paths (`data/raw`, `data/patches_*`) do not change. `.gitignore` needs no change: its `*.pth`, `__pycache__/`, and `data/patches_*/` rules still match.

### Milestone 3: verify, then update the README

Run the validation in the next sections and compare against the Milestone 0 baselines. Then replace the "Project Structure" section of `README.md` with the new tree, and replace its run instructions (which mention a nonexistent `train_model.py`) with the real `py -m ...` commands for training, evaluation, and the web app. Finally, search for leftover references to old module names and old output paths outside `specs/`, `docs/`, and old metrics JSONs.


## Concrete Steps

All commands run from `A:\Projects\BreastCancerDetectionCNN` in Git Bash. `$SCRATCH` means the session scratchpad directory.

Milestone 0 baselines (old layout):

    py -c "from app import app; import re; c=app.test_client(); r=c.post('/', data={'mammogram': (open('data/raw/jpeg/1.3.6.1.4.1.9590.100.1.2.100018879311824535125115145152454291132/1-263.jpg','rb'),'x.jpg')}, content_type='multipart/form-data'); print(r.status_code); print(re.findall(r'\d+\.\d+%', r.get_data(as_text=True)))" > $SCRATCH/web_before.txt

    py oof_predict.py --model resnet --run-dir checkpoints_resnet_sam_grouped_1536x864_patchinit_5fold --image-hw 1536 864 --amp --split test --out $SCRATCH/resnet_test_before.csv

Expected: the first prints `200` and a list of percentages; the second prints test metrics and writes a CSV with one row per test image.

Milestone 1 checks (after code move):

    py -c "import bcd.data.dataset, bcd.data.make_patches, bcd.models.resnet, bcd.models.efficientnet, bcd.models.convnext, bcd.training.losses, bcd.training.optimizers, bcd.training.training_log, bcd.training.patch_pretrain, bcd.evaluation.evaluate, bcd.evaluation.oof_predict, bcd.evaluation.compare_oof, bcd.evaluation.compare_models, bcd.webapp.inference, bcd.webapp.gradcam, bcd.webapp.validate; print('imports ok')"
    for m in bcd.models.resnet bcd.models.efficientnet bcd.training.patch_pretrain bcd.data.make_patches bcd.evaluation.evaluate bcd.evaluation.oof_predict bcd.evaluation.compare_oof; do py -m $m --help > /dev/null && echo "$m ok"; done

Expected: `imports ok`, then one `... ok` line per module. (`compare_models` opens a window under `__main__`, so it is only import-checked. If a module has no argparse and runs immediately, note it in Surprises and check it by import only.)

Milestone 3 checks (after output move):

    (same web command as above) > $SCRATCH/web_after.txt && diff $SCRATCH/web_before.txt $SCRATCH/web_after.txt && echo WEB SAME
    py -m bcd.evaluation.oof_predict --model resnet --run-dir outputs/checkpoints/resnet_sam_grouped_1536x864_patchinit_5fold --image-hw 1536 864 --amp --split test --out $SCRATCH/resnet_test_after.csv
    diff $SCRATCH/resnet_test_before.csv $SCRATCH/resnet_test_after.csv && echo OOF SAME
    git grep -nE "checkpoints_|plots_|eval_results/|training_logs|DataSetAugmentation|from (ResNet|EfficientNet|ConvNeXt|evaluate|inference|gradcam|losses|optimizers) import|python [A-Za-z_]+\.py|py [A-Za-z_]+\.py" -- ':!specs' ':!docs' ':!outputs/eval_results/*_metrics.json'
    ls

Expected: `WEB SAME`, `OOF SAME`, the grep prints only intentional mentions (for example `run_dir.name` comments or the README's description of the new layout, reviewed by hand), and `ls` shows only `README.md app.py bcd data docs outputs requirements.txt specs` (plus `.gitignore`, `.git`).


## Validation and Acceptance

The change is accepted when all of the following hold. The web app, started with `py app.py` and opened at http://127.0.0.1:5000, loads with its stylesheet applied, and uploading the baseline image shows the same ResNet and EfficientNet probabilities and heatmaps as before (checked automatically by the `WEB SAME` diff). Re-scoring the test set with the moved ResNet checkpoints produces a byte-identical CSV to the baseline (`OOF SAME`), which proves the dataset code, model code, checkpoint paths, and evaluation code all still behave the same. Every module imports and every CLI prints `--help`. The repository's top level matches the layout in Purpose / Big Picture. Training is not re-run (a run takes hours); its changed lines are only path strings and `mkdir(parents=True)`, and its imports are covered by the import and `--help` checks.


## Idempotence and Recovery

Before Milestone 1 the user should run `git add -A && git commit -m "WIP before reorganization"` (or `git stash -u`), so that every move can be undone with `git checkout .` plus removing new folders, and so the reorganization diff shows only moves and path edits. Model weights and `data/patches_*` are not tracked by git, so for those the recovery path is moving the folders back by hand using the mapping in Plan of Work; the moves are plain renames on the same drive, so no data is copied or rewritten. Each move command checks that its source exists, so re-running the steps after a partial run skips what is already moved. The only irreversible step is deleting the approved stale files, all of which are empty, a process ID file, a three-request Flask log, compiled caches, or an editor lock file.


## Artifacts and Notes

Baseline and after-change outputs are kept in the scratchpad (`web_before.txt`, `web_after.txt`, `resnet_test_before.csv`, `resnet_test_after.csv`) and their diff results are pasted here during implementation.

    POST 200 len 37688 | css 200 8257
    WEB SAME (full HTML incl. heatmaps, byte-identical)
    [resnet test] n=704 auc=0.8546 acc=0.7656 prec=0.6832 rec=0.7500 f1=0.7150
    OOF SAME (704 rows, byte-identical)
    outputs/eval_results/oof/resnet_sam_grouped_1536x864_patchinit_5fold_test.csv exists; skipping (use --force to overwrite)


## Interfaces and Dependencies

No new libraries and no changes to `requirements.txt`. No function, class, or command-line flag is added, removed, or renamed; only module locations change. The public names other code depends on stay the same at their new paths: `bcd.data.dataset.MammogramRawDataset`, `TransformDataset`, `Config`, `get_val_transforms`, `get_light_train_transforms`; `bcd.models.resnet.ResNetWithAttnPool`, `AttentionPool`; `bcd.models.efficientnet.create_efficientnet`; `bcd.models.convnext.ConvNeXtWithAttnPool`; `bcd.evaluation.evaluate.load_model`, `evaluate_model`, `find_best_threshold`; `bcd.webapp.inference.load_selected_models`, `predict`; `bcd.webapp.gradcam.predict_with_heatmaps`.
