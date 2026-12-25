#!/usr/bin/env python3
"""
eval_reduit.py — Évaluation du modèle DLCAF (aligné sur train_reduit.py)

Fix inclus :
- Utilisation de clip_model.text_model(...).pooler_output -> text_projection
  et clip_model.vision_model(...).pooler_output -> visual_projection
  (identique au forward d'entraînement de models.py)
- Compatible transformers récents (get_text_features/get_image_features
  retournent un BaseModelOutputWithPooling, PAS un Tensor).
"""

import os
import sys
import csv
import json
import argparse 
from pathlib import Path
from datetime import datetime


import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# -----------------------------------------------------------------------------
# 1) Imports modèle + prompts
# -----------------------------------------------------------------------------
try:
    from models import GlobalModel, BaselineModel
    print("[OK] Imported GlobalModel,BaselineModel from models.py")
except ImportError as e:
    print(f"[ERROR] Impossible d'importer GlobalModel depuis models.py : {e}")
    sys.exit(1)

try:
    from train_reduit import DISEASE_DESCRIPTIONS, get_descriptions
    print("[OK] Prompts importés depuis train_reduit.py (DISEASE_DESCRIPTIONS)")
except ImportError:
    print("[WARN] Fallback prompts génériques.")
    DISEASE_DESCRIPTIONS = {}
    def get_descriptions(name):
        return [f"a photo of a {name} tomato leaf"]


# -----------------------------------------------------------------------------
# 2) Config
# -----------------------------------------------------------------------------
CONFIG = {
    "backbone":               "openai/clip-vit-base-patch16",
    "unfreeze_last_n_blocks": 1,
    "dropout_rate":           0.1,
    "batch_size":             32,
    "num_workers":            2,   # <-- réduit pour Colab (warning 4 workers)
    "device":                 "cuda" if torch.cuda.is_available() else "cpu",
}

ROOT_DIR    = Path(__file__).resolve().parent

EVAL_DIR    = ROOT_DIR / "Eval"
OUTPUT_ROOT = ROOT_DIR / "ckpts" / "eval_results"


# -----------------------------------------------------------------------------
# 3) Dataset
# -----------------------------------------------------------------------------
class EvalDataset(Dataset):
    def __init__(self, dataset_dir, transform=None):
        self.dataset_dir = Path(dataset_dir)
        self.transform = transform
        self.samples = []
        self.classes = sorted([d.name for d in self.dataset_dir.iterdir() if d.is_dir()])
        if not self.classes:
            raise RuntimeError(f"Aucune classe dans {self.dataset_dir}")
        for cls in self.classes:
            cls_dir = self.dataset_dir / cls
            for f in sorted(os.listdir(cls_dir)):
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.samples.append({"image_path": cls_dir / f, "class_name": cls})
        print(f"[INFO] {self.dataset_dir.name} : {len(self.samples)} images, "
              f"{len(self.classes)} classes : {self.classes}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        img = Image.open(s["image_path"]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, s["class_name"], str(s["image_path"])


def collate_fn(batch):
    imgs   = torch.stack([b[0] for b in batch])
    labels = [b[1] for b in batch]
    paths  = [b[2] for b in batch]
    return imgs, labels, paths


# -----------------------------------------------------------------------------
# 4) Encodage textuel (CORRIGÉ)
# -----------------------------------------------------------------------------
@torch.no_grad()
def encode_class_text_features(model, classes, device):
    """
    Encode les prompts de chaque classe via les sous-modules CLIP
    (text_model -> pooler_output -> text_projection), comme dans
    models.GlobalModel.forward().
    """
    text_features, valid_classes = [], []

    for cls in classes:
        prompts = get_descriptions(cls)
        tokens  = model.tokenizer(
            prompts, padding=True, truncation=True, max_length=77,
            return_tensors="pt",
        ).to(device)

        text_out    = model.clip_model.text_model(**tokens)
        text_pooled = text_out.pooler_output                          # [P, 512]
        feats       = model.clip_model.text_projection(text_pooled)   # [P, 512]

        feats = F.normalize(feats, p=2, dim=-1)
        proto = F.normalize(feats.mean(dim=0, keepdim=True), p=2, dim=-1)

        text_features.append(proto)
        valid_classes.append(cls)

    text_tensor = torch.cat(text_features, dim=0)
    return text_tensor, valid_classes


# -----------------------------------------------------------------------------
# 5) Évaluation d'un dataset (boucle CORRIGÉE)
# -----------------------------------------------------------------------------
@torch.no_grad()
def evaluate_dataset(model, dataset_dir, transform, device, out_dir,
                     is_baseline=False, class_mapping=None):
    ds = EvalDataset(dataset_dir, transform=transform)
    dl = DataLoader(
        ds, batch_size=CONFIG["batch_size"], shuffle=False,
        num_workers=CONFIG["num_workers"], collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"),
    )

    # ⭐ Préparation des classes : filtrer sur celles présentes dans l'eval
    if is_baseline:
        if not class_mapping:
            raise RuntimeError(
                "[ERROR] class_mapping est vide en mode baseline. "
                "Le checkpoint ne contient pas la clé 'classes'."
            )

        # Mapping {nom_classe -> index dans le classifieur du modèle}
        eval_to_model = {c: idx for idx, c in class_mapping.items()
                         if c in ds.classes}
        kept_classes = [c for c in ds.classes if c in eval_to_model]

        unknown = [c for c in ds.classes if c not in eval_to_model]
        if unknown:
            print(f"[WARN] Classes Eval absentes du training (ignorées) : {unknown}")

        kept_indices = torch.tensor(
            [eval_to_model[c] for c in kept_classes], device=device
        )
        print(f"[INFO] Filtrage des logits sur {len(kept_classes)} classes : "
              f"{kept_classes}")
    else:
        # DLCAF : les prototypes texte sont déjà limités à ds.classes
        text_tensor, valid_classes = encode_class_text_features(model, ds.classes, device)
        print(f"[INFO] Prototypes texte calculés pour {len(valid_classes)} classes : "
              f"{valid_classes}")

    all_preds, all_gts, all_paths, all_conf = [], [], [], []

    for imgs, labels, paths in tqdm(dl, desc=f"Eval {dataset_dir.name}"):
        imgs = imgs.to(device, non_blocking=True)

        if is_baseline:
            # --- LOGIQUE BASELINE ---
            out = model({'full_images': imgs})
            logits = out['logits']             # [B, 8] — toutes les classes du training
            logits = logits[:, kept_indices]   # ⭐ [B, len(kept_classes)] — filtré
            probs  = F.softmax(logits, dim=1)
            conf, pred_idx = probs.max(dim=1)

            # ⭐ pred_idx est maintenant un index dans kept_classes
            batch_preds = [kept_classes[int(i)] for i in pred_idx.cpu().numpy()]
            all_preds.extend(batch_preds)
        else:
            # --- LOGIQUE DLCAF ---
            vision_out = model.clip_model.vision_model(pixel_values=imgs)
            pooled     = vision_out.pooler_output
            img_feats  = model.clip_model.visual_projection(pooled)
            img_feats  = F.normalize(img_feats, p=2, dim=-1)

            logits = img_feats @ text_tensor.T   # [B, len(ds.classes)]
            probs  = F.softmax(logits, dim=1)
            conf, pred_idx = probs.max(dim=1)

            all_preds.extend([valid_classes[int(i)] for i in pred_idx.cpu().numpy()])

        all_gts.extend(labels)
        all_paths.extend(paths)
        all_conf.extend(conf.cpu().numpy().tolist())

    # labels_order = uniquement les classes réellement vues (plus de 8x8 !)
    labels_order = sorted(set(all_gts) | set(all_preds))
    acc    = accuracy_score(all_gts, all_preds)
    f1_w   = f1_score(all_gts, all_preds, average="weighted", zero_division=0)
    prec_w = precision_score(all_gts, all_preds, average="weighted", zero_division=0)
    rec_w  = recall_score(all_gts, all_preds, average="weighted", zero_division=0)
    cm     = confusion_matrix(all_gts, all_preds, labels=labels_order)
    report = classification_report(all_gts, all_preds, labels=labels_order, zero_division=0)

    print(f"\n===== {dataset_dir.name} =====")
    print(f"  Accuracy    : {acc:.4f}")
    print(f"  F1 weighted : {f1_w:.4f}")
    print(f"  Precision   : {prec_w:.4f}")
    print(f"  Recall      : {rec_w:.4f}")
    print("\n  Classification report :\n" + report)
    print(f"  Labels order : {labels_order}")
    print(cm)

    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "classification_report.txt", "w") as f:
        f.write(f"Dataset: {dataset_dir.name}\nNum images  : {len(all_gts)}\n")
        f.write(f"Accuracy    : {acc:.4f}\nF1 weighted : {f1_w:.4f}\n")
        f.write(f"Precision   : {prec_w:.4f}\nRecall      : {rec_w:.4f}\n\n")
        f.write("Classification report:\n" + report)
        f.write(f"\n\nConfusion matrix (rows=true, cols=pred):\nLabels: {labels_order}\n")
        for row in cm:
            f.write("  " + " ".join(f"{int(v):6d}" for v in row) + "\n")

    summary = {
        "dataset":            dataset_dir.name,
        "mode":               "baseline" if is_baseline else "dlcaf",  # ⭐ traçabilité
        "num_images":         int(len(all_gts)),
        "classes":            labels_order,
        "accuracy":           float(acc),
        "f1_weighted":        float(f1_w),
        "precision_weighted": float(prec_w),
        "recall_weighted":    float(rec_w),
        "confusion_matrix":   cm.tolist(),
        "label_order":        labels_order,
        "timestamp":          datetime.now().isoformat(),
    }
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    with open(out_dir / "predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_path", "ground_truth", "prediction", "confidence", "correct"])
        for p, g, pr, c in zip(all_paths, all_gts, all_preds, all_conf):
            w.writerow([p, g, pr, f"{c:.4f}", int(g == pr)])

    fig, ax = plt.subplots(figsize=(max(6, len(labels_order)), max(5, len(labels_order))))
    im = ax.imshow(cm, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(labels_order)))
    ax.set_yticks(range(len(labels_order)))
    ax.set_xticklabels(labels_order, rotation=45, ha="right")
    ax.set_yticklabels(labels_order)
    ax.set_xlabel("Prediction"); ax.set_ylabel("Ground truth")
    ax.set_title(f"Confusion matrix — {dataset_dir.name}\nacc={acc:.4f} | F1w={f1_w:.4f}")
    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=9)
    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    return summary


# -----------------------------------------------------------------------------
# 6) Main
# -----------------------------------------------------------------------------
def main():
    # --- 1) PARSING DES ARGUMENTS ---
    parser = argparse.ArgumentParser(description="Évaluation du modèle DLCAF ou Baseline")
    parser.add_argument("--baseline", action="store_true",
                        help="Évaluer le modèle Baseline (images uniquement)")
    parser.add_argument("dataset", nargs="?", default=None,
                        help="Sous-dossier dans Eval/ (optionnel, ex: Dataset1)")
    args = parser.parse_args()

    is_baseline = args.baseline
    dataset_name = args.dataset   # <-- on utilise args.dataset, PAS sys.argv[1]

    # --- 2) DEVICE ---
    device = torch.device(CONFIG["device"])
    print(f"\n🖥️  Device : {device}")
    if device.type == "cuda":
        print(f"    GPU : {torch.cuda.get_device_name()}")

    # --- 3) CHOIX DU CHECKPOINT ---
    if is_baseline:
        ckpt_path = ROOT_DIR / "ckpts" / "best_baseline_model.pt"
        print("\n🚀 MODE SÉLECTIONNÉ : BASELINE (Images uniquement)")
    else:
        ckpt_path = ROOT_DIR / "ckpts" / "best_model.pt"
        print("\n🚀 MODE SÉLECTIONNÉ : DLCAF (Images + Textes)")

    if not ckpt_path.exists():
        print(f"[ERROR] Checkpoint introuvable : {ckpt_path}")
        sys.exit(1)

    # --- 4) INSTANCIATION DU MODÈLE ---
    print(f"\n🤖 Chargement de {CONFIG['backbone']} …")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    class_mapping = None   # <-- défini dans les deux cas (évite NameError)

    if is_baseline:
        train_classes = ckpt.get("classes", [])
        if not train_classes:
            print("[WARN] Pas de classes dans le checkpoint → fallback sur Eval/")
            temp_ds = EvalDataset(EVAL_DIR, transform=None) if EVAL_DIR.exists() else None
            train_classes = temp_ds.classes if temp_ds else []
        class_mapping = {i: c for i, c in enumerate(train_classes)}
        print(f"[INFO] {len(train_classes)} classes du baseline : {train_classes}")

        model = BaselineModel(
            CONFIG["backbone"],
            num_classes=len(train_classes),
            dropout_rate=CONFIG["dropout_rate"],
            unfreeze_last_n_blocks=CONFIG["unfreeze_last_n_blocks"],
        )
    else:
        model = GlobalModel(
            CONFIG["backbone"],
            dropout_rate=CONFIG["dropout_rate"],
            unfreeze_last_n_blocks=CONFIG["unfreeze_last_n_blocks"],
        )

    # --- 5) CHARGEMENT DES POIDS + MISE EN EVAL (commun aux 2 modes) ---
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    print(f"↻ Checkpoint chargé : {ckpt_path}")
    if "epoch" in ckpt:
        print(f"  epoch={ckpt['epoch']} | loss={ckpt.get('loss', float('nan')):.4f}")

    # --- 6) TRANSFORM (commun aux 2 modes) ---
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.48145466, 0.4578275, 0.40821073],
            std =[0.26862954, 0.26130258, 0.27577711],
        ),
    ])

    # --- 7) SÉLECTION DES DATASETS ---
    if not EVAL_DIR.exists():
        print(f"[ERROR] Dossier Eval introuvable : {EVAL_DIR}")
        sys.exit(1)

    if dataset_name is not None:
        candidate = EVAL_DIR / dataset_name
        if not candidate.exists():
            print(f"[ERROR] Dataset introuvable : {candidate}")
            sys.exit(1)
        subfolders = [candidate]
    else:
        subfolders = sorted([d for d in EVAL_DIR.iterdir() if d.is_dir()])

    print(f"\n📂 Datasets à évaluer : {[d.name for d in subfolders]}")

    # --- 8) ÉVALUATION ---
    suffix = "baseline" if is_baseline else "dlcaf"
    results = []
    for sub in subfolders:
        out_dir = OUTPUT_ROOT / f"{sub.name}_{suffix}"
        results.append(evaluate_dataset(
            model, sub, transform, device, out_dir,
            is_baseline=is_baseline,
            class_mapping=class_mapping,
        ))

    # --- 9) SAUVEGARDE DU RÉSUMÉ ---
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_ROOT / f"summary_all_{suffix}.json", "w") as f:
        json.dump({
            "checkpoint":       str(ckpt_path),
            "checkpoint_epoch": ckpt.get("epoch"),
            "checkpoint_loss":  ckpt.get("loss"),
            "mode":             suffix,
            "results":          results,
            "finished_at":      datetime.now().isoformat(),
        }, f, indent=2, ensure_ascii=False)

    # --- 10) AFFICHAGE FINAL ---
    print("\n" + "=" * 62)
    print(f"{'Dataset':<28} | {'Acc':<8} | {'F1 (w)':<8}")
    print("-" * 62)
    for r in results:
        print(f"{r['dataset']:<28} | {r['accuracy']:.4f}   | {r['f1_weighted']:.4f}")
    print("=" * 62)
    print(f"\n✅ Résultats sauvegardés dans : {OUTPUT_ROOT}/")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n⚠️  Interrompu par l'utilisateur.")