#!/usr/bin/env python3
"""
train_reduit.py — Entraînement DLCAF (hyperparamètres de l'article)

Architecture : CLIP ViT-B/16 + T11 (dernier bloc dégelé) + MLP
Perte        : GDDA (τg=0.05) + λ · LSCL (τl=0.07, λ=0.5)

Usage : python train_reduit.py
Sortie : ckpts/best_model.pt, ckpts/training_history.{csv,png}
"""

import os
import sys
import json
import argparse 
import time
import random
from datetime import datetime
from pathlib import Path


import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# -----------------------------------------------------------------------------
# 1) Import des classes modèle (models.py du dépôt)
# -----------------------------------------------------------------------------
try:
    from models import GlobalModel, GlobalLoss,BaselineModel, BaselineLoss
    print("[OK] Imported models from models.py")
except ImportError as e:
    print(f"[ERROR] Impossible d'importer depuis models.py : {e}")
    sys.exit(1)

# -----------------------------------------------------------------------------
# 2) Hyperparamètres (tableau de l'article)
# -----------------------------------------------------------------------------
# Mode par défaut
MODE = "dlcaf"
CONFIG = {
    "backbone":                  "openai/clip-vit-base-patch16",
    "unfreeze_last_n_blocks":    1,       # T11 + MLP
    "learning_rate":             1e-5,    # valeur article
    "weight_decay":              0.01,
    "batch_size":                8,
    "num_epochs":                20,
    "early_stopping_patience":   10,
    "lscl_weight":               0.5,     # λ
    "temperature_mil":           0.05,    # τg
    "temperature_lscl":          0.07,    # τl
    "dropout_rate":              0.1,
    "label_smoothing":           0.1,
    "num_workers":               4,
    "num_crops":                 5,       # 5 augmentations fixes par image
    "min_delta":                 1e-4,
    "seed":                      42,
}

ROOT_DIR        = Path(__file__).resolve().parent
FULL_IMAGES_DIR = ROOT_DIR / "Dataset" / "FullImages"
BBOX_IMAGES_DIR = ROOT_DIR / "Dataset" / "CroppedImages"   # optionnel
CKPT_DIR        = ROOT_DIR / "ckpts"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------------------------
# 3) Descriptions textuelles pour les 8 classes (adaptées à ton arborescence)
# -----------------------------------------------------------------------------
DISEASE_DESCRIPTIONS = {
    "Bacterial Spot": [
        "a photo of a tomato leaf with small dark bacterial spots",
        "a photo of a diseased tomato leaf with tiny black lesions",
        "a photo of a leaf showing scattered small dark spots from bacterial infection",
        "a photo of a tomato leaf with numerous small, round bacterial spots",
        "a photo of a leaf with dark specks caused by bacterial spot disease",
    ],
    "Early Blight": [
        "a photo of a tomato leaf with brown spots and target-like rings",
        "a photo of a leaf showing dark circular spots with concentric patterns",
        "a photo of a diseased tomato leaf with brown, bull's-eye shaped lesions",
        "a photo of a tomato leaf with dark, concentric patches and ring-like spots",
        "a photo of a tomato leaf infected with early blight disease",
    ],
    "Healthy": [
        "a photo of a healthy green tomato leaf",
        "a photo of a normal tomato leaf without any disease symptoms",
        "a photo of a fresh, vibrant green tomato leaf",
        "a photo of an undamaged tomato leaf in good condition",
        "a photo of a clean, healthy leaf from a tomato plant",
    ],
    "Late Blight": [
        "a photo of a tomato leaf with large, water-soaked dark spots",
        "a photo of a diseased tomato leaf with brown, blotchy patches",
        "a photo of a leaf with dark, spreading areas from late blight",
        "a photo of a tomato leaf showing signs of late blight disease",
        "a photo of a wilted tomato leaf with brown-black spots",
    ],
    "Leaf Mold": [
        "a photo of a tomato leaf with gray fuzzy mold growth",
        "a photo of a diseased tomato leaf covered in mold patches",
        "a photo of a leaf with soft, moldy areas and fungal growth",
        "a photo of a tomato leaf showing mold infection with fuzzy texture",
        "a photo of a tomato leaf with white or gray mold covering",
    ],
    "Mosaic Virus": [
        "a photo of a tomato leaf with light and dark green mosaic patterns",
        "a photo of a diseased tomato leaf showing mottled color variations",
        "a photo of a leaf with uneven green coloring and mosaic-like patterns",
        "a photo of a tomato leaf infected with mosaic virus showing patchy colors",
        "a photo of a tomato leaf with viral mosaic disease patterns",
    ],
    "Septoria Leaf Spot": [
        "a photo of a tomato leaf with small, round spots and dark borders",
        "a photo of a diseased tomato leaf showing Septoria leaf spot lesions",
        "a photo of a leaf with circular spots having gray centers and dark edges",
        "a photo of a tomato leaf with small, dark-rimmed lesions",
        "a photo of a leaf displaying characteristic Septoria leaf spot disease",
    ],
    "Yellow Leaf Curl": [
        "a photo of a tomato leaf with yellow patches and discoloration",
        "a photo of a diseased tomato leaf showing yellowing areas",
        "a photo of a leaf with yellow spots and viral infection symptoms",
        "a photo of a tomato leaf infected with yellow leaf curl virus",
        "a photo of a tomato leaf turning yellow due to viral disease",
    ],
}


def get_descriptions(class_name: str):
    """Retourne les descriptions d'une classe, avec fallback générique."""
    if class_name in DISEASE_DESCRIPTIONS:
        return DISEASE_DESCRIPTIONS[class_name]
    normalized = class_name.lower().replace(" ", "_").replace("-", "_")
    for k, v in DISEASE_DESCRIPTIONS.items():
        if k.lower().replace(" ", "_").replace("-", "_") == normalized:
            return v
    print(f"[WARN] Pas de descriptions pour '{class_name}', utilisation générique.")
    return [f"a photo of a {class_name} tomato leaf"]


# -----------------------------------------------------------------------------
# 4) Générateur de crops LSCL (fallback si CroppedImages absent)
# -----------------------------------------------------------------------------
class SimpleBBoxProcessor:
    """Produit exactement N crops par image (bbox réels si dispo, sinon augmentation)."""

    def __init__(self, target_augmentations: int = 5):
        self.target = target_augmentations

    def process_bbox_list(self, bbox_images, full_image):
        if len(bbox_images) >= self.target:
            idxs = random.sample(range(len(bbox_images)), self.target)
            return [bbox_images[i] for i in idxs]
        if len(bbox_images) > 0:
            missing = self.target - len(bbox_images)
            return list(bbox_images) + self._make_lscl_crops(full_image, missing)
        return self._make_lscl_crops(full_image, self.target)

    def _make_lscl_crops(self, image, n):
        return [self._lscl_crop(image) for _ in range(n)]

    def _lscl_crop(self, image):
        w, h = image.size
        area_ratio   = random.uniform(0.08, 1.0)
        aspect_ratio = random.uniform(3/4, 4/3)
        crop_area = area_ratio * w * h
        cw = min(int(round((crop_area * aspect_ratio) ** 0.5)), w)
        ch = min(int(round((crop_area / aspect_ratio) ** 0.5)), h)
        left = random.randint(0, max(0, w - cw))
        top  = random.randint(0, max(0, h - ch))
        return image.crop((left, top, left + cw, top + ch))


# -----------------------------------------------------------------------------
# 5) Dataset DLCAF
# -----------------------------------------------------------------------------
class DLCAFDataset(Dataset):
    def __init__(self, full_dir, bbox_dir, transform, train=True, num_crops=5):
        self.full_dir  = Path(full_dir)
        self.bbox_dir  = Path(bbox_dir) if bbox_dir else None
        self.transform = transform
        self.train     = train
        self.num_crops = num_crops
        self.processor = SimpleBBoxProcessor(num_crops)

        if not self.full_dir.exists():
            raise FileNotFoundError(f"Dossier introuvable : {self.full_dir}")

        self.classes    = sorted([d.name for d in self.full_dir.iterdir() if d.is_dir()])
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        print(f"[INFO] {len(self.classes)} classes : {self.classes}")

        # Construction des échantillons
        self.samples = []
        for cls in self.classes:
            cls_dir = self.full_dir / cls
            for fname in sorted(os.listdir(cls_dir)):
                if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                self.samples.append({
                    "full_path":  cls_dir / fname,
                    "bbox_paths": self._find_bboxes(cls, Path(fname).stem),
                    "class_name": cls,
                    "class_idx":  self.class_to_idx[cls],
                    "descriptions": get_descriptions(cls),
                })

        # Nombre d'items : train => image × descriptions ; val/eval => image
        if train and MODE == "dlcaf":
            self.total_items = sum(len(s["descriptions"]) for s in self.samples)
        else:
            self.total_items = len(self.samples) # Baseline: 1 image = 1 item

        # Stats
        n_bbox = sum(1 for s in self.samples if s["bbox_paths"])
        print(f"[INFO] {len(self.samples)} images uniques  |  "
              f"{n_bbox} avec bbox réels  |  {len(self.samples) - n_bbox} en mode augmentation LSCL")
        print(f"[INFO] Items par époque : {self.total_items}")

    def _find_bboxes(self, class_name, stem):
        if self.bbox_dir is None or not (self.bbox_dir / class_name).exists():
            return []
        out = []
        for f in os.listdir(self.bbox_dir / class_name):
            fl = f.lower()
            if fl.startswith(stem.lower()) and "_bb" in fl and fl.endswith((".jpg", ".jpeg", ".png")):
                out.append(self.bbox_dir / class_name / f)
        return sorted(out)

    def __len__(self):
        return self.total_items

    def _resolve_index(self, idx):
        if not self.train:
            return self.samples[idx], self.samples[idx]["descriptions"][0]
        cur = idx
        for s in self.samples:
            nd = len(s["descriptions"])
            if cur < nd:
                return s, s["descriptions"][cur]
            cur -= nd
        raise IndexError(idx)

    def __getitem__(self, idx):
        sample, description = self._resolve_index(idx)

        full_img = Image.open(sample["full_path"]).convert("RGB")

        bbox_pils = []
        for p in sample["bbox_paths"]:
            try:
                bbox_pils.append(Image.open(p).convert("RGB"))
            except Exception:
                pass
        crops = self.processor.process_bbox_list(bbox_pils, full_img)

        full_t = self.transform(full_img)
        crops_t = torch.stack([self.transform(c) for c in crops])

        return {
            "full_image":   full_t,
            "bbox_images":  crops_t,
            "description":  description,
            "class_idx":    sample["class_idx"],
            "class_name":   sample["class_name"],
            "image_path":   str(sample["full_path"]),
        }


def collate_fn(batch):
    return {
        "full_images":  torch.stack([b["full_image"]  for b in batch]),
        "bbox_images":  torch.stack([b["bbox_images"] for b in batch]),   # [B, 5, 3, 224, 224]
        "descriptions": [b["description"] for b in batch],
        "class_indices": torch.tensor([b["class_idx"] for b in batch]),
        "class_names":  [b["class_name"] for b in batch],
        "image_paths":  [b["image_path"] for b in batch],
    }


# -----------------------------------------------------------------------------
# 6) Boucle d'entraînement + early stopping
# -----------------------------------------------------------------------------
def train_model(model, train_loader, loss_fn, optimizer, scheduler, device,
                num_epochs, patience, min_delta, save_path,mode,
                start_epoch=1, history=None, best_loss=None,
                last_ckpt_path=None):
    """Boucle d'entraînement avec reprise possible."""

    if last_ckpt_path is None:
        last_ckpt_path = Path(save_path).parent / "last_checkpoint.pt"

    # --- Reprise : reconstruire l'état interne ---
    if history is None:
        history = {"epoch": [], "total_loss": [], "gdda_loss": [],
                   "lscl_loss": [], "lr": [], "best_epoch": 0,
                   "early_stopped": False}
    else:
        # on relance → on ne veut pas que early_stopped=True coupe tout de suite
        history["early_stopped"] = False

    if best_loss is None:
        best_loss = min(history["total_loss"]) if history["total_loss"] else float("inf")

    no_improve = 0
    if history["epoch"] and history["best_epoch"] > 0:
        no_improve = max(0, max(history["epoch"]) - history["best_epoch"])

    def _save(path, epoch, loss):
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "loss": loss,
            "history": history,
            "config": CONFIG,
            "classes": getattr(train_loader.dataset, "classes", None),
        }, path)

    t0 = time.time()

    for epoch in range(start_epoch, num_epochs + 1):
        model.train()
        run = {"total": 0.0, "gdda": 0.0, "lscl": 0.0}
        n = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{num_epochs} [{mode.upper()}]")
        for batch in pbar:
            batch = {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                     for k, v in batch.items()}

            optimizer.zero_grad()
            out = model(batch)

             # ⚠️ CHOIX DE LA PERTE SELON LE MODE
            if mode == "baseline":
                loss_dict = loss_fn(out["logits"], batch["class_indices"])
            else:
              loss_dict = loss_fn(
                  out["global_image_features"],
                  out["semantic_features_list"],
                  out["text_features"],
                  batch["class_indices"],
              )

            loss = loss_dict["total_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            run["total"] += loss.item()
            run["gdda"]  += loss_dict["gdda_loss"].item()
            run["lscl"]  += loss_dict["lscl_loss"].item()
            n += 1
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        scheduler.step()
        avg = {k: v / max(n, 1) for k, v in run.items()}
        lr_now = optimizer.param_groups[0]["lr"]

        history["epoch"].append(epoch)
        history["total_loss"].append(avg["total"])
        history["gdda_loss"].append(avg["gdda"])
        history["lscl_loss"].append(avg["lscl"])
        history["lr"].append(lr_now)

        improved = (best_loss - avg["total"]) > min_delta
        if improved:
            best_loss = avg["total"]
            no_improve = 0
            history["best_epoch"] = epoch
            _save(save_path, epoch, best_loss)   # meilleur modèle (pour l'inférence)
            print(f"  ✅ epoch {epoch} — NEW BEST total={avg['total']:.4f} "
                  f"(gdda={avg['gdda']:.4f}, lscl={avg['lscl']:.4f}, lr={lr_now:.2e})")
        else:
            no_improve += 1
            print(f"  ·  epoch {epoch} — total={avg['total']:.4f} "
                  f"(pas d'amélioration {no_improve}/{patience})")

        # ⭐ Sauvegarde du DERNIER checkpoint à CHAQUE epoch (pour la reprise)
        _save(last_ckpt_path, epoch, best_loss)

        if no_improve >= patience:
            print(f"\n🛑 Early stopping (patience={patience}, best epoch={history['best_epoch']})")
            history["early_stopped"] = True
            break

    print(f"\n🏁 Terminé en {(time.time() - t0) / 60:.1f} min — meilleure loss : {best_loss:.4f}")
    return history
# -----------------------------------------------------------------------------
# 7) Main
# -----------------------------------------------------------------------------
def main():
    global MODE
      # --- PARSING DES ARGUMENTS ---
    parser = argparse.ArgumentParser(description="Entraînement DLCAF (Image+Texte) ou Baseline (Image seule)")
    parser.add_argument("--baseline", action="store_true", help="Lancer l'entraînement en mode Baseline (sans texte)")
    args = parser.parse_args()

    if args.baseline:
        MODE = "baseline"
        print("\n🚀 MODE SÉLECTIONNÉ : BASELINE (Images uniquement)")
    else:
        MODE = "dlcaf"
        print("\n🚀 MODE SÉLECTIONNÉ : DLCAF (Images + Textes)")

    # Seeds
    random.seed(CONFIG["seed"])
    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n🖥️  Device : {device}")
    if torch.cuda.is_available():
        print(f"    GPU : {torch.cuda.get_device_name()}")

    print("\n===== DLCAF — Configuration (article) =====")
    for k, v in CONFIG.items():
        print(f"  {k:26s} : {v}")
    print("===========================================\n")

    # Transforms (CLIP)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.48145466, 0.4578275, 0.40821073],
            std =[0.26862954, 0.26130258, 0.27577711],
        ),
    ])

    # Dataset
    bbox_dir = BBOX_IMAGES_DIR if BBOX_IMAGES_DIR.exists() else None
    if bbox_dir is None:
        print(f"[WARN] {BBOX_IMAGES_DIR} introuvable → LSCL utilisera des augmentations.")
    
     # En mode baseline, on met train=False pour éviter
     # de dupliquer l'image pour chaque description
    train_ds = DLCAFDataset(FULL_IMAGES_DIR, bbox_dir, transform,
                            train=(MODE == "dlcaf"), num_crops=CONFIG["num_crops"])

    train_loader = DataLoader(
        train_ds,
        batch_size=CONFIG["batch_size"],
        shuffle=True,
        num_workers=CONFIG["num_workers"],
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )

    # Modèle et Perte 
    if MODE == "baseline":
        print(f"\n🤖 [BASELINE] Chargement de {CONFIG['backbone']} …")
        model = BaselineModel(
            CONFIG["backbone"],
            num_classes=len(train_ds.classes),
            dropout_rate=CONFIG["dropout_rate"],
            unfreeze_last_n_blocks=CONFIG["unfreeze_last_n_blocks"],
        ).to(device)
        loss_fn = BaselineLoss(label_smoothing=CONFIG["label_smoothing"])

        save_path = CKPT_DIR / "best_baseline_model.pt"
        last_ckpt_path = CKPT_DIR / "last_baseline_checkpoint.pt"
    else:
      print(f"\n🤖 [DLCAF] Chargement de {CONFIG['backbone']} …")
      model = GlobalModel(
          CONFIG["backbone"],
          dropout_rate=CONFIG["dropout_rate"],
          unfreeze_last_n_blocks=CONFIG["unfreeze_last_n_blocks"],
      ).to(device)
      # Perte
      loss_fn = GlobalLoss(
          lscl_weight=CONFIG["lscl_weight"],
          temperature_mil=CONFIG["temperature_mil"],
          temperature_lscl=CONFIG["temperature_lscl"],
          label_smoothing=CONFIG["label_smoothing"],
      )
      save_path = CKPT_DIR / "best_model.pt"
      last_ckpt_path = CKPT_DIR / "last_checkpoint.pt"
      
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"[INFO] Paramètres entraînables : {n_train:,} / {n_total:,} "
          f"({100 * n_train / n_total:.2f}%)")


    # Optimiseur + scheduler
    optimizer = torch.optim.AdamW(
        trainable,
        lr=CONFIG["learning_rate"],
        weight_decay=CONFIG["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=CONFIG["num_epochs"]
    )

   

    # --- Reprise éventuelle ---
    start_epoch = 1
    history     = None
    loaded_loss = None

    resume_file = last_ckpt_path if last_ckpt_path.exists() else save_path
    if resume_file.exists():
        ckpt = torch.load(resume_file, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        history     = ckpt.get("history")
        start_epoch = ckpt["epoch"] + 1
        loaded_loss = ckpt.get("loss")
        print(f"\n↻ [RESUME] depuis {resume_file.name} — "
              f"reprise à l'epoch {start_epoch} "
              f"(best_loss chargée = {loaded_loss:.4f})")
        if start_epoch > CONFIG["num_epochs"]:
            print(f"⚠️  Déjà terminé ({ckpt['epoch']} >= {CONFIG['num_epochs']}). "
                  f"Augmentez CONFIG['num_epochs'] pour continuer.")

    # --- Entraînement ---
    history = train_model(
        model, train_loader, loss_fn, optimizer, scheduler, device,
        num_epochs=CONFIG["num_epochs"],
        patience=CONFIG["early_stopping_patience"],
        min_delta=CONFIG["min_delta"],
        save_path=save_path,
        mode=MODE, 
        start_epoch=start_epoch,
        history=history,
        best_loss=loaded_loss,
        last_ckpt_path=last_ckpt_path,
    )

    # Sauvegarde de l'historique
    import csv
    hist_csv = CKPT_DIR / "training_history_{MODE}.csv"
    with open(hist_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "total_loss", "gdda_loss", "lscl_loss", "lr"])
        for i in range(len(history["epoch"])):
            writer.writerow([history["epoch"][i],
                             history["total_loss"][i],
                             history["gdda_loss"][i],
                             history["lscl_loss"][i],
                             history["lr"][i]])

    # Courbes
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history["epoch"], history["total_loss"], label="total")
    axes[0].plot(history["epoch"], history["gdda_loss"],  label="gdda")
    axes[0].plot(history["epoch"], history["lscl_loss"],  label="lscl")
    axes[0].axvline(history["best_epoch"], color="red", ls="--", label="best")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss")
    axes[0].set_title("Pertes"); axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(history["epoch"], history["lr"], color="purple")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("lr")
    axes[1].set_title("Learning rate (cosine)")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(CKPT_DIR / "training_history_{MODE}.png", dpi=150)
    plt.close(fig)

    # Résumé final
    with open(CKPT_DIR / "training_summary_{MODE}.json", "w") as f:
        json.dump({
            "config": CONFIG,
            "best_epoch": history["best_epoch"],
            "best_loss": min(history["total_loss"]),
            "epochs_done": len(history["epoch"]),
            "early_stopped": history["early_stopped"],
            "classes": train_ds.classes,
            "finished_at": datetime.now().isoformat(),
        }, f, indent=2)

    print(f"\n✅ Sauvegardes :")
    print(f"   - {save_path}")
    print(f"   - {hist_csv}")
    print(f"   - {CKPT_DIR / 'training_history_{MODE}.png'}")
    print(f"   - {CKPT_DIR / 'training_summary_{MODE}.json'}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n⚠️  Interrompu par l'utilisateur.")