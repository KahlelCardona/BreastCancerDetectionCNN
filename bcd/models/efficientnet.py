import argparse
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
import torchvision.models as models
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import WeightedRandomSampler

from bcd.data.dataset import MammogramRawDataset, TransformDataset, Config, get_light_train_transforms, get_val_transforms
from bcd.training.losses import mixup_data, build_hybrid_criterion
from bcd.evaluation.evaluate import evaluate_model, find_best_threshold
from bcd.training.optimizers import SAM
from bcd.training import training_log

class EfficientNetConfig:
    MODEL_NAME = "efficientnet"    # efficientnet_b0
    BATCH_SIZE = 16
    NUM_EPOCHS = 35
    BASE_LR = 1e-4                 # for unfrozen backbone blocks
    CLASSIFIER_LR = 1e-3           # higher LR for the classifier head
    NEW_UNFREEZE_LR = 1e-4         # blocks just unfrozen at the latest schedule epoch
    OLD_UNFREEZE_LR = 2e-5         # blocks unfrozen at an earlier schedule epoch
    WEIGHT_DECAY = 1e-5
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CHECKPOINT_DIR = Path("outputs/checkpoints/efficientnet_sam_grouped_5fold")
    PLOT_DIR = Path("outputs/plots/efficientnet_sam_grouped_5fold")
    IMAGE_HW = (224, 224)          # (height, width) the images are resized to
    NUM_WORKERS = 8
    DATA_DIR = Path("data/raw")
    JPEG_DIR = DATA_DIR / "jpeg"
    CSV_DIR = DATA_DIR / "csv"

    # Regularisation (mirrors resnet.py's CFG, same dataset/problem)
    GRAD_CLIP_NORM      = 1.5
    LABEL_SMOOTHING     = 0.08
    FOCAL_GAMMA         = 1.5
    FOCAL_WEIGHT        = 0.4
    MIXUP_ALPHA         = 0.0
    EARLY_STOP_PATIENCE = 10
    MIN_EPOCH_FOR_BEST  = 6        # 0-indexed epoch loop: skip checkpointing before this epoch

    # Cosine annealing with warm restarts, rebuilt on each unfreeze event
    T_0      = 8
    T_MULT   = 1
    ETA_MIN  = 1e-7

    TTA_ENABLED = True

    # SAM (Sharpness-Aware Minimisation) optimizer - two forward/backward passes per step
    USE_SAM = True
    SAM_RHO = 0.07                 # SAM neighbourhood size

    UNFREEZE_SCHEDULE = {4: [8, 7], 10: [6], 16: [5]}

    # Memory savers for high resolutions (off by default)
    USE_AMP     = False            # bfloat16 autocast for forward passes
    ACCUM_STEPS = 1                # micro-batches per optimizer update

# -------------------- Model creation --------------------
def create_efficientnet():
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    # Freeze all layers initially
    for param in model.parameters():
        param.requires_grad = False
    # Replace classifier
    num_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(num_features, 2)
    )
    # Unfreeze the new classifier
    for param in model.classifier.parameters():
        param.requires_grad = True
    return model.to(EfficientNetConfig.DEVICE)


# -------------------- Training and validation --------------------
def train_one_epoch(model, loader, criterion, optimizer, mixup_alpha):
    model.train()
    running_loss = 0.0

    def forward_pass(images, labels, soft_labels):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=EfficientNetConfig.USE_AMP):
            outputs = model(images)
        outputs = outputs.float()
        if mixup_alpha > 0:
            log_probs = nn.functional.log_softmax(outputs, dim=1)
            return -(soft_labels * log_probs).sum(dim=1).mean()
        return criterion(outputs, labels)

    def accumulate(buffer):
        # Sum gradients over the buffered micro-batches, each loss scaled so the
        # total is the average over the effective batch; returns unscaled losses.
        losses = []
        for images, labels, soft_labels in buffer:
            loss = forward_pass(images, labels, soft_labels)
            (loss / len(buffer)).backward()
            losses.append(loss)
        return losses

    def update(buffer):
        if EfficientNetConfig.USE_SAM:
            losses = accumulate(buffer)
            nn.utils.clip_grad_norm_(model.parameters(), EfficientNetConfig.GRAD_CLIP_NORM)
            optimizer.first_step(zero_grad=True)

            accumulate(buffer)
            nn.utils.clip_grad_norm_(model.parameters(), EfficientNetConfig.GRAD_CLIP_NORM)
            optimizer.second_step(zero_grad=True)
        else:
            optimizer.zero_grad()
            losses = accumulate(buffer)
            nn.utils.clip_grad_norm_(model.parameters(), EfficientNetConfig.GRAD_CLIP_NORM)
            optimizer.step()
        return sum(l.item() * b[0].size(0) for l, b in zip(losses, buffer))

    buffer = []
    for images, labels in loader:
        images, labels = images.to(EfficientNetConfig.DEVICE), labels.to(EfficientNetConfig.DEVICE)

        soft_labels = None
        if mixup_alpha > 0:
            images, soft_labels = mixup_data(images, labels, mixup_alpha)

        buffer.append((images, labels, soft_labels))
        if len(buffer) == EfficientNetConfig.ACCUM_STEPS:
            running_loss += update(buffer)
            buffer = []

    if buffer:
        running_loss += update(buffer)

    epoch_loss = running_loss / len(loader.dataset)
    return epoch_loss

def validate(model, loader):
    model.eval()
    running_loss = 0.0
    all_preds, all_labels = [], []
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(EfficientNetConfig.DEVICE), labels.to(EfficientNetConfig.DEVICE)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=EfficientNetConfig.USE_AMP):
                outputs = model(images)
            outputs = outputs.float()
            loss = criterion(outputs, labels)
            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)
    epoch_prec = precision_score(all_labels, all_preds, zero_division=0)
    epoch_rec = recall_score(all_labels, all_preds, zero_division=0)
    epoch_f1 = f1_score(all_labels, all_preds, zero_division=0)
    return epoch_loss, epoch_acc, epoch_prec, epoch_rec, epoch_f1


# -------------------- Optimizer / scheduler with differentiated LR by unfreeze recency --------------------
def get_optimizer(model, current_epoch):
    fired  = [e for e in EfficientNetConfig.UNFREEZE_SCHEDULE if e <= current_epoch]
    latest = max(fired) if fired else 0

    param_groups = [
        {'params': model.classifier.parameters(), 'lr': EfficientNetConfig.CLASSIFIER_LR,
         'weight_decay': EfficientNetConfig.WEIGHT_DECAY}
    ]

    if latest > 0:
        unlock_epoch = {}
        for ep, blocks in EfficientNetConfig.UNFREEZE_SCHEDULE.items():
            for blk in blocks:
                unlock_epoch[f"features.{blk}."] = ep

        new_params, old_params = [], []
        for name, param in model.named_parameters():
            if not param.requires_grad or 'classifier' in name:
                continue
            matched = None
            for prefix, ep in unlock_epoch.items():
                if name.startswith(prefix):
                    matched = ep
                    break
            if matched is None:
                continue
            if matched == latest:
                new_params.append(param)
            else:
                old_params.append(param)

        if new_params:
            param_groups.append({'params': new_params, 'lr': EfficientNetConfig.NEW_UNFREEZE_LR,
                                  'weight_decay': EfficientNetConfig.WEIGHT_DECAY})
        if old_params:
            param_groups.append({'params': old_params, 'lr': EfficientNetConfig.OLD_UNFREEZE_LR,
                                  'weight_decay': EfficientNetConfig.WEIGHT_DECAY})

    if EfficientNetConfig.USE_SAM:
        return SAM(param_groups, optim.AdamW, rho=EfficientNetConfig.SAM_RHO,
                   lr=EfficientNetConfig.CLASSIFIER_LR,
                   weight_decay=EfficientNetConfig.WEIGHT_DECAY)
    return optim.AdamW(param_groups)


def get_scheduler(optimizer, epoch_offset=0):
    base_opt = optimizer.base_optimizer if EfficientNetConfig.USE_SAM else optimizer
    return optim.lr_scheduler.CosineAnnealingWarmRestarts(
        base_opt,
        T_0=EfficientNetConfig.T_0,
        T_mult=EfficientNetConfig.T_MULT,
        eta_min=EfficientNetConfig.ETA_MIN,
        last_epoch=epoch_offset - 1,
    )


# -------------------- K-Fold Cross-Validation for EfficientNet --------------------
def load_patch_backbone(model, patch_init_dir, fold):
    """Start from this fold's patch-pretrained backbone (patch_pretrain.py)."""
    state = torch.load(Path(patch_init_dir) / f"fold{fold+1}_backbone.pth",
                       map_location=EfficientNetConfig.DEVICE)
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing_backbone = [k for k in missing if k.startswith("features.")]
    if unexpected or missing_backbone:
        raise RuntimeError(f"Patch backbone mismatch: unexpected={unexpected[:5]} "
                           f"missing backbone keys={missing_backbone[:5]}")
    print(f"  Loaded patch-pretrained backbone ({len(state)} tensors)")


def train_efficientnet_kfold(n_folds=5, checkpoint_dir=None, plot_dir=None, log_name="efficientnet",
                             patch_init_dir=None):
    checkpoint_dir = checkpoint_dir or EfficientNetConfig.CHECKPOINT_DIR
    plot_dir = plot_dir or EfficientNetConfig.PLOT_DIR

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        print("cuDNN benchmark enabled.")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)
    print(f"Using device: {EfficientNetConfig.DEVICE}")

    raw_dataset = MammogramRawDataset(["mass_train", "calc_train"])
    labels = [label for _, label in raw_dataset.samples]
    skf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=42)

    log_wb = training_log.create_workbook(log_name)
    log_path = training_log.LOG_DIR / f"{log_name}_training_log.xlsx"

    all_val_losses, all_val_accs, all_val_f1s = [], [], []
    fold_thresholds = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(labels)), labels, groups=raw_dataset.patient_ids)):
        print(f"\n========== Fold {fold+1}/{n_folds} ==========")

        train_raw = Subset(raw_dataset, train_idx)
        val_raw   = Subset(raw_dataset, val_idx)
        train_dataset = TransformDataset(train_raw, transform=get_light_train_transforms(EfficientNetConfig.IMAGE_HW))
        val_dataset   = TransformDataset(val_raw,   transform=get_val_transforms(EfficientNetConfig.IMAGE_HW))

        train_loader = DataLoader(train_dataset, batch_size=EfficientNetConfig.BATCH_SIZE,
                                  shuffle=True, num_workers=EfficientNetConfig.NUM_WORKERS,
                                  drop_last=EfficientNetConfig.ACCUM_STEPS > 1)
        val_loader = DataLoader(val_dataset, batch_size=EfficientNetConfig.BATCH_SIZE,
                                shuffle=False, num_workers=EfficientNetConfig.NUM_WORKERS)

        # Model with initial freezing (only classifier trainable)
        model = create_efficientnet()
        if patch_init_dir:
            load_patch_backbone(model, patch_init_dir, fold)
        # Ensure backbone is frozen (already done in create_efficientnet, but double-check)
        for name, param in model.named_parameters():
            if 'classifier' not in name:
                param.requires_grad = False

        # Class-weighted hybrid CE + Focal loss (mirrors resnet.py)
        train_labels = np.array(labels)[train_idx]
        class_weights = compute_class_weight('balanced', classes=np.array([0,1]), y=train_labels)
        class_weights = torch.tensor(class_weights, dtype=torch.float).to(EfficientNetConfig.DEVICE)
        criterion = build_hybrid_criterion(class_weights, EfficientNetConfig.LABEL_SMOOTHING,
                                            EfficientNetConfig.FOCAL_GAMMA, EfficientNetConfig.FOCAL_WEIGHT)

        optimizer = get_optimizer(model, 0)
        scheduler = get_scheduler(optimizer, epoch_offset=0)

        best_val_loss = float('inf')
        best_val_f1   = 0.0
        patience      = 0
        fold_val_losses, fold_val_accs, fold_val_f1s = [], [], []

        for epoch in range(EfficientNetConfig.NUM_EPOCHS):
            # Gradual unfreezing of EfficientNet blocks
            if epoch in EfficientNetConfig.UNFREEZE_SCHEDULE:
                blocks = EfficientNetConfig.UNFREEZE_SCHEDULE[epoch]
                print(f"  Unfreezing EfficientNet blocks: {blocks}")
                for blk in blocks:
                    for param in model.features[blk].parameters():
                        param.requires_grad = True
                optimizer = get_optimizer(model, epoch)
                scheduler = get_scheduler(optimizer, epoch_offset=0)
                patience  = 0

            train_loss = train_one_epoch(model, train_loader, criterion, optimizer,
                                         EfficientNetConfig.MIXUP_ALPHA)
            val_loss, val_acc, val_prec, val_rec, val_f1 = validate(model, val_loader)
            scheduler.step()

            fold_val_losses.append(val_loss)
            fold_val_accs.append(val_acc)
            fold_val_f1s.append(val_f1)

            print(f"  Epoch {epoch+1}: Train Loss {train_loss:.4f} | "
                  f"Val Loss {val_loss:.4f} Acc {val_acc:.4f} Prec {val_prec:.4f} Rec {val_rec:.4f} F1 {val_f1:.4f}")

            training_log.log_epoch(log_wb, log_path, fold + 1, epoch + 1,
                                    train_loss, val_loss, val_acc, val_prec, val_rec, val_f1)

            # 0-indexed epoch loop: MIN_EPOCH_FOR_BEST=6 means "epoch 6" in the 1-indexed
            # print above, i.e. epoch >= 5 here.
            if val_loss < best_val_loss and epoch >= EfficientNetConfig.MIN_EPOCH_FOR_BEST - 1:
                best_val_loss = val_loss
                best_val_f1   = val_f1
                patience      = 0
                torch.save(model.state_dict(), checkpoint_dir / f"best_model_fold_{fold+1}.pth")
                print("  --> saved best model")
            else:
                patience += 1

            if patience >= EfficientNetConfig.EARLY_STOP_PATIENCE:
                print(f"  Early stop at epoch {epoch+1} (best F1 {best_val_f1:.4f})")
                break

        # Early stopping can end a fold before NUM_EPOCHS; pad with the last value so every
        # fold's per-epoch history is the same length for the cross-fold mean/std plots below.
        while len(fold_val_losses) < EfficientNetConfig.NUM_EPOCHS:
            fold_val_losses.append(fold_val_losses[-1])
            fold_val_accs.append(fold_val_accs[-1])
            fold_val_f1s.append(fold_val_f1s[-1])

        all_val_losses.append(fold_val_losses)
        all_val_accs.append(fold_val_accs)
        all_val_f1s.append(fold_val_f1s)

        # ---- Re-evaluate best checkpoint with TTA (reuses evaluate.py's evaluate_model) ----
        model.load_state_dict(torch.load(
            checkpoint_dir / f"best_model_fold_{fold+1}.pth",
            map_location=EfficientNetConfig.DEVICE,
        ))
        tta_metrics = evaluate_model(model, val_loader, EfficientNetConfig.DEVICE, use_tta=True,
                                     amp=EfficientNetConfig.USE_AMP)
        best_threshold, best_threshold_f1 = find_best_threshold(
            model, val_loader, EfficientNetConfig.DEVICE, use_tta=True, amp=EfficientNetConfig.USE_AMP
        )
        fold_thresholds.append(best_threshold)
        print(f"  Fold {fold+1} best-val F1  (no TTA): {best_val_f1:.4f}")
        print(f"  Fold {fold+1} best-val F1 (with TTA): {tta_metrics['f1']:.4f}")
        print(f"  Fold {fold+1} best threshold: {best_threshold:.2f} "
              f"(val F1 {best_threshold_f1:.4f} vs default-0.5 F1 {tta_metrics['f1']:.4f})\n")
        training_log.log_fold_summary(log_wb, log_path, fold + 1, best_val_f1, tta_metrics['f1'], best_threshold)

        # Plot per-fold metrics
        epochs_range = range(1, EfficientNetConfig.NUM_EPOCHS+1)
        plt.figure()
        plt.plot(epochs_range, fold_val_losses, label='Val Loss')
        plt.plot(epochs_range, fold_val_accs, label='Val Acc')
        plt.plot(epochs_range, fold_val_f1s, label='Val F1')
        plt.xlabel('Epoch')
        plt.title(f'Fold {fold+1} EfficientNet Metrics')
        plt.legend()
        plt.savefig(plot_dir / f"fold_{fold+1}_metrics.png")
        plt.close()

    # Aggregate across folds
    val_losses_array = np.array(all_val_losses)
    val_accs_array   = np.array(all_val_accs)
    val_f1s_array    = np.array(all_val_f1s)

    mean_val_loss = np.mean(val_losses_array, axis=0)
    mean_val_acc  = np.mean(val_accs_array, axis=0)
    mean_val_f1   = np.mean(val_f1s_array, axis=0)
    std_val_loss  = np.std(val_losses_array, axis=0)

    epochs = range(1, EfficientNetConfig.NUM_EPOCHS+1)
    plt.figure()
    plt.plot(epochs, mean_val_loss, label='Mean Val Loss')
    plt.fill_between(epochs, mean_val_loss - std_val_loss, mean_val_loss + std_val_loss, alpha=0.3)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Mean Validation Loss Across Folds (EfficientNet)')
    plt.legend()
    plt.savefig(plot_dir / "mean_val_loss.png")
    plt.close()

    plt.figure()
    plt.plot(epochs, mean_val_acc, label='Mean Val Accuracy')
    plt.fill_between(epochs, mean_val_acc - np.std(val_accs_array, axis=0),
                     mean_val_acc + np.std(val_accs_array, axis=0), alpha=0.3)
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Mean Validation Accuracy Across Folds (EfficientNet)')
    plt.legend()
    plt.savefig(plot_dir / "mean_val_acc.png")
    plt.close()

    plt.figure()
    plt.plot(epochs, mean_val_f1, label='Mean Val F1')
    plt.fill_between(epochs, mean_val_f1 - np.std(val_f1s_array, axis=0),
                     mean_val_f1 + np.std(val_f1s_array, axis=0), alpha=0.3)
    plt.xlabel('Epoch')
    plt.ylabel('F1 Score')
    plt.title('Mean Validation F1 Across Folds (EfficientNet)')
    plt.legend()
    plt.savefig(plot_dir / "mean_val_f1.png")
    plt.close()

    print("\n========== Final Cross-Validation Results (EfficientNet) ==========")
    print(f"Mean Val Loss (last epoch): {mean_val_loss[-1]:.4f} ± {std_val_loss[-1]:.4f}")
    print(f"Mean Val Accuracy: {mean_val_acc[-1]:.4f} ± {np.std(val_accs_array[:,-1]):.4f}")
    print(f"Mean Val F1 Score: {mean_val_f1[-1]:.4f} ± {np.std(val_f1s_array[:,-1]):.4f}")
    print(f"Per-fold thresholds: {[f'{t:.2f}' for t in fold_thresholds]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train EfficientNet-B0 with k-fold cross-validation."
    )
    parser.add_argument(
        "--folds", type=int, default=None,
        help="Number of patient-grouped cross-validation folds. Omit to run 5 folds. "
             "Writes to outputs/checkpoints/efficientnet_sam_grouped_<N>fold/, "
             "outputs/plots/efficientnet_sam_grouped_<N>fold/ and "
             "outputs/training_logs/efficientnet_sam_grouped_<N>fold_training_log.xlsx. With a "
             "non-default --image-hw, 'grouped' becomes 'grouped_<H>x<W>'. No form "
             "overwrites the pre-existing directories or the live app's "
             "outputs/checkpoints/efficientnet/."
    )
    parser.add_argument(
        "--image-hw", type=int, nargs=2, default=[224, 224], metavar=("H", "W"),
        help="Height and width images are resized to (default: 224 224)."
    )
    parser.add_argument(
        "--batch-size", type=int, default=16,
        help="Training and validation (micro-)batch size (default: 16)."
    )
    parser.add_argument(
        "--accum-steps", type=int, default=1,
        help="Micro-batches whose gradients are summed per optimizer update; "
             "effective batch = batch-size x accum-steps (default: 1)."
    )
    parser.add_argument(
        "--amp", action="store_true",
        help="Run forward passes in bfloat16 mixed precision."
    )
    parser.add_argument(
        "--num-workers", type=int, default=EfficientNetConfig.NUM_WORKERS,
        help=f"DataLoader worker processes (default: {EfficientNetConfig.NUM_WORKERS})."
    )
    parser.add_argument(
        "--patch-init", default=None, metavar="DIR",
        help="Start each fold from DIR/fold<k>_backbone.pth (patch_pretrain.py); "
             "adds '_patchinit' to the output names."
    )
    args = parser.parse_args()
    EfficientNetConfig.IMAGE_HW = tuple(args.image_hw)
    EfficientNetConfig.BATCH_SIZE = args.batch_size
    EfficientNetConfig.ACCUM_STEPS = args.accum_steps
    EfficientNetConfig.USE_AMP = args.amp
    EfficientNetConfig.NUM_WORKERS = args.num_workers
    print(f"Config: image_hw={EfficientNetConfig.IMAGE_HW} micro_batch={EfficientNetConfig.BATCH_SIZE} "
          f"accum_steps={EfficientNetConfig.ACCUM_STEPS} "
          f"effective_batch={EfficientNetConfig.BATCH_SIZE * EfficientNetConfig.ACCUM_STEPS} "
          f"amp={EfficientNetConfig.USE_AMP} workers={EfficientNetConfig.NUM_WORKERS}")
    folds = args.folds if args.folds is not None else 5
    marker = "grouped" if EfficientNetConfig.IMAGE_HW == (224, 224) else         f"grouped_{args.image_hw[0]}x{args.image_hw[1]}"
    if args.patch_init:
        marker += "_patchinit"
    train_efficientnet_kfold(
        n_folds=folds,
        checkpoint_dir=Path(f"outputs/checkpoints/efficientnet_sam_{marker}_{folds}fold"),
        plot_dir=Path(f"outputs/plots/efficientnet_sam_{marker}_{folds}fold"),
        log_name=f"efficientnet_sam_{marker}_{folds}fold",
        patch_init_dir=args.patch_init,
    )
