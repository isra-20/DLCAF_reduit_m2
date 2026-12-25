#!/usr/bin/env python3
"""
prepare_data.py
Construit la structure DLCAF-LLM à partir de PlantDoc (Object Detection),
CroppedPD et AD (Abu Dhabi).

Arborescence produite :
  Dataset/FullImages/<Classe>/*.jpg   (entraînement)
  Eval/Dataset1/<Classe>/*.jpg        (test AD)
"""

import os
import shutil
import pandas as pd
from pathlib import Path
import random

# ============================ CONFIGURATION ============================

BASE_DIR = Path(".")                     # racine du projet (dlcaf_reduit/)
RAW_DIR = BASE_DIR / "raw_data"
TRAIN_OUT = BASE_DIR / "Dataset" / "FullImages"
EVAL_OUT = BASE_DIR / "Eval" / "Dataset1"

# Sources brutes 
PLANTDOC_OD_DIR = RAW_DIR / "PlantDoc-Object-Detection-Dataset"
CROPPEDPD_DIR = RAW_DIR / "PlantDoc-Dataset"
AD_DIR = RAW_DIR / "AD"                  # dossier contenant les classes AD

# Mapping des noms PlantDoc/CroppedPD vers les 8 classes cibles
CLASS_MAP = {
    # CroppedPD / PlantDoc (noms avec espaces et majuscules)
    "Tomato leaf": "Healthy",
    "Tomato leaf bacterial spot": "Bacterial Spot",
    "Tomato Early blight leaf": "Early Blight",
    "Tomato leaf late blight": "Late Blight",
    "Tomato mold leaf": "Leaf Mold",
    "Tomato leaf mosaic virus": "Mosaic Virus",
    "Tomato Septoria leaf spot": "Septoria Leaf Spot",
    "Tomato leaf yellow virus": "Yellow Leaf Curl",
}

TARGET_CLASSES = sorted(set(CLASS_MAP.values()))
print("Classes cibles (entraînement) :", TARGET_CLASSES)

# Classes AD attendues (4 classes)
AD_CLASSES = ["Healthy", "Bacterial Spot", "Early Blight", "Mosaic Virus"]


# ============================ FONCTIONS UTILITAIRES ============================

def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)
    return path


def copy_image(src: Path, dst_dir: Path, prefix: str = ""):
    """Copie une image vers dst_dir en évitant les collisions de noms."""
    ensure_dir(dst_dir)
    dst_name = f"{prefix}{src.name}"
    dst = dst_dir / dst_name
    if not dst.exists():
        shutil.copy2(src, dst)
        return True
    return False


# ============================ 1. CROPPEDPD ============================

def process_croppedpd():
    """
    Parcourt train/ et test/ de CroppedPD.
    Les images sont déjà organisées par classe dans des sous-dossiers.
    """
    print("\n--- CroppedPD ---")
    for split in ["train", "test"]:
        split_dir = CROPPEDPD_DIR / split
        if not split_dir.exists():
            print(f"  ⚠️  {split_dir} introuvable, ignoré.")
            continue

        for class_dir in split_dir.iterdir():
            if not class_dir.is_dir():
                continue
            class_name = class_dir.name
            target = CLASS_MAP.get(class_name)
            if target is None:
                continue  # classe non-tomate ou non mappée

            out_dir = TRAIN_OUT / target
            count = 0
            
            for img in class_dir.glob("*.*"):
                if img.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                    if copy_image(img, out_dir, prefix=f"croppedpd_{split}_"):
                        count += 1
            print(f"  {class_name:35s} -> {str(target):20s} : {count} images ({split})")


# ============================ 2. PLANTDOC OBJECT DETECTION ============================

def process_plantdoc_od():
    """
    Utilise train_labels.csv et test_labels.csv pour identifier
    les images de tomate et les copier dans les dossiers cibles.
    """
    print("\n--- PlantDoc Object Detection ---")
    csv_files = [
        ("train_labels.csv", PLANTDOC_OD_DIR / "TRAIN"),
        ("test_labels.csv",  PLANTDOC_OD_DIR / "TEST"),
    ]
    for csv_name, img_root in csv_files:
        csv_path = PLANTDOC_OD_DIR / csv_name
        if not csv_path.exists():
            print(f"  ⚠️  {csv_path} introuvable, ignoré.")
            continue

        df = pd.read_csv(csv_path)

        # Diagnostic : affiche les classes réellement présentes dans le CSV
        unique_classes = df["class"].astype(str).str.strip().unique()
        unmapped = [c for c in unique_classes if c not in CLASS_MAP]
        print(f"  Classes uniques dans {csv_name} : {len(unique_classes)}")
        if unmapped:
            print(f"    ⚠️  {len(unmapped)} classe(s) non mappée(s) : {unmapped[:5]}...")

        count = 0
        
        for _, row in df.iterrows():
            fname = row["filename"]
            raw_class = str(row["class"]).strip()
            target = CLASS_MAP.get(raw_class)
            if target is None:
                continue

            src = img_root / fname
            if not src.exists():
                src = img_root / "img" / fname
            if src.exists():
                if copy_image(src, TRAIN_OUT / target, prefix="plantdoc_"):
                    count += 1
        print(f"  {csv_name} traité : {count} nouvelles images copiées.")


# ============================ 3. AD (ABU DHABI) ============================

def process_ad():
    """
    Copie les images AD dans Eval/Dataset1/<Classe>/.
    Suppose que AD_DIR contient un sous-dossier par classe.
    Si l'archive Figshare a une autre structure, adaptez.
    """
    print("\n--- AD (Abu Dhabi) ---")
    if not AD_DIR.exists():
        print(f"  ⚠️  {AD_DIR} introuvable. Placez-y les images AD.")
        return

    # Cas 1 : AD_DIR/Healthy/*.jpg, AD_DIR/Bacterial Spot/*.jpg, etc.
   
    found = False
    for class_name in AD_CLASSES:
        # Cherche un dossier dont le nom correspond (insensible à la casse)
        candidates = [p for p in AD_DIR.rglob("*") if p.is_dir() and p.name.lower() == class_name.lower()]
        for class_dir in candidates:
            out_dir = EVAL_OUT / class_name
            count = 0
            for img in class_dir.glob("*.*"):
                if img.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                    if copy_image(img, out_dir, prefix="ad_"):
                        count += 1
            if count > 0:
                print(f"  {class_dir} -> {class_name} : {count} images")
                found = True
        if not found:
            print(f"  ⚠️  Aucun dossier pour la classe {class_name} trouvé dans {AD_DIR}")


# ============================ 4. RÉSUMÉ ============================

def print_summary():
    print("\n" + "=" * 60)
    print("RÉSUMÉ DE LA STRUCTURE PRODUITE")
    print("=" * 60)

    print("\n📁 Dataset/FullImages/ (entraînement)")
    total_train = 0
    for cls in TARGET_CLASSES:
        d = TRAIN_OUT / cls
        if d.exists():
            n = len([f for f in d.iterdir() if f.suffix.lower() in [".jpg", ".jpeg", ".png"]])
            total_train += n
            print(f"  {cls:25s} : {n:5d} images")
    print(f"  {'TOTAL':25s} : {total_train:5d} images")

    print("\n📁 Eval/Dataset1/ (test AD)")
    total_eval = 0
    for cls in AD_CLASSES:
        d = EVAL_OUT / cls
        if d.exists():
            n = len([f for f in d.iterdir() if f.suffix.lower() in [".jpg", ".jpeg", ".png"]])
            total_eval += n
            print(f"  {cls:25s} : {n:5d} images")
    print(f"  {'TOTAL':25s} : {total_eval:5d} images")

    print("\n✅ Terminé.")


# ============================ MAIN ============================

if __name__ == "__main__":
    ensure_dir(TRAIN_OUT)
    ensure_dir(EVAL_OUT)

    process_croppedpd()
    process_plantdoc_od()
    process_ad()
    print_summary()