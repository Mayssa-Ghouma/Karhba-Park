"""
Genere data/raw/OCR_Dataset_Models/enhanced_dataset/{light,full,aggressive}/
a partir des images d'entrainement Zindi, avec les MEMES noms de fichiers que le CSV.
Necessaire avant : python src/ocr/train_multi_enhancement_crnn.py

Lancer depuis la racine du projet :  python make_enhanced_dataset.py
(long : debruitage + agrandissement x4/x6 de chaque image)
"""
import sys
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "src" / "preprocessing"))
from image_enhancing import process_all_plates_all_methods

DATASET = BASE_DIR / "data" / "raw" / "OCR_Dataset_Models"
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def find_image_dir(root):
    """Dossier (hors enhanced_dataset) qui contient le plus d'images : c'est le dossier d'entrainement."""
    best, best_n = None, 0
    for d in [root, *[p for p in root.rglob("*") if p.is_dir()]]:
        if "enhanced_dataset" in d.parts:
            continue
        n = sum(1 for f in d.iterdir() if f.is_file() and f.suffix.lower() in EXTS)
        if n > best_n:
            best, best_n = d, n
    return best, best_n


SRC, n_src = find_image_dir(DATASET)
OUT = DATASET / "enhanced_dataset"

if SRC is None:
    sys.exit(f"Aucune image trouvee sous {DATASET}")
print(f"Images source : {SRC} ({n_src} images)")

process_all_plates_all_methods(SRC, OUT)

# xxx_full.jpg -> xxx.jpg (noms identiques au CSV)
for m in ["light", "full", "aggressive"]:
    for f in list((OUT / m).glob(f"*_{m}.jpg")):
        f.rename(f.with_name(f.name[: -len(f"_{m}.jpg")] + ".jpg"))

shutil.rmtree(OUT / "original", ignore_errors=True)   # inutile pour l'entrainement
print("Termine :", OUT)
