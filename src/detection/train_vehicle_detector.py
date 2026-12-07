"""
Entrainement LOCAL du detecteur de vehicules (Cascade R-CNN, Detectron2).
Equivalent du notebook VehiculeDetection.ipynb, sans Google Colab ni Google Drive.

Dataset attendu (export Roboflow au format YOLO / YOLOv8) :
    data/raw/UA-DETRAC-10K/
        train/images  train/labels
        valid/images  valid/labels
        data.yaml

Lancer depuis la racine du projet :
    python src/detection/train_vehicle_detector.py

Sortie : models/detection/cascade_best.pth
"""
import os
import sys
import json
import shutil
from pathlib import Path

import cv2
import torch
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parents[2]
DETECTRON2_PATH = BASE_DIR / "detectron2"
if DETECTRON2_PATH.exists():
    sys.path.insert(0, str(DETECTRON2_PATH))

from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.data import MetadataCatalog, DatasetCatalog, build_detection_test_loader
from detectron2.data.datasets import register_coco_instances
from detectron2.engine import DefaultTrainer
from detectron2.engine.hooks import HookBase
from detectron2.evaluation import COCOEvaluator, inference_on_dataset

# ----------------------------- CONFIG -----------------------------
DATASET_PATH = BASE_DIR / "data" / "raw" / "UA-DETRAC-10K"
OUTPUT_DIR = BASE_DIR / "output_cascade_rcnn"
FINAL_MODEL = BASE_DIR / "models" / "detection" / "cascade_best.pth"

# ATTENTION : l'ordre doit correspondre a "names" dans data.yaml du dataset
CLASS_NAMES = ["truck", "car", "van", "bus"]

MAX_ITER = 15000          # reduire (ex. 3000) pour un test rapide
IMS_PER_BATCH = 2         # 4 dans le notebook ; baisser a 1-2 si "CUDA out of memory"
EVAL_PERIOD = 1000        # evaluation (AP50) + sauvegarde du meilleur modele
CHECKPOINT_PERIOD = 1000
# ------------------------------------------------------------------


def yolo_to_coco(img_dir, label_dir, output_json, class_names):
    """Convertit des annotations YOLO en COCO (format attendu par Detectron2)."""
    images, annotations = [], []
    categories = [{"id": i, "name": n, "supercategory": "vehicle"} for i, n in enumerate(class_names)]
    img_files = sorted(f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    ann_id = 0
    for img_id, img_file in enumerate(tqdm(img_files, desc="Conversion YOLO->COCO")):
        img = cv2.imread(os.path.join(img_dir, img_file))
        if img is None:
            continue
        h, w = img.shape[:2]
        images.append({"id": img_id, "file_name": img_file, "height": h, "width": w})
        label_path = os.path.join(label_dir, os.path.splitext(img_file)[0] + ".txt")
        if not os.path.exists(label_path):
            continue
        with open(label_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                c, xc, yc, bw, bh = map(float, parts)
                x1 = max(0, (xc - bw / 2) * w)
                y1 = max(0, (yc - bh / 2) * h)
                bw_px = min(bw * w, w - x1)
                bh_px = min(bh * h, h - y1)
                if bw_px > 0 and bh_px > 0:
                    annotations.append({"id": ann_id, "image_id": img_id, "category_id": int(c),
                                        "bbox": [x1, y1, bw_px, bh_px], "area": bw_px * bh_px, "iscrowd": 0})
                    ann_id += 1
    coco = {"info": {"description": "UA-DETRAC"}, "licenses": [], "images": images,
            "annotations": annotations, "categories": categories}
    with open(output_json, "w") as f:
        json.dump(coco, f)
    print(f"OK {len(images)} images, {len(annotations)} annotations -> {output_json}")


def setup_cfg():
    cfg = get_cfg()
    # Meme architecture que celle chargee dans app.py (Cascade R-CNN R50-FPN)
    local_cfg = DETECTRON2_PATH / "configs" / "Misc" / "cascade_mask_rcnn_R_50_FPN_3x.yaml"
    if local_cfg.exists():
        cfg.merge_from_file(str(local_cfg))
        cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("Misc/cascade_mask_rcnn_R_50_FPN_3x.yaml")
    else:
        fallback = DETECTRON2_PATH / "configs" / "COCO-Detection" / "faster_rcnn_R_50_FPN_3x.yaml"
        cfg.merge_from_file(str(fallback))
        cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml")
        cfg.MODEL.ROI_HEADS.NAME = "CascadeROIHeads"

    cfg.DATASETS.TRAIN = ("detrac_train",)
    cfg.DATASETS.TEST = ("detrac_val",)
    cfg.DATALOADER.NUM_WORKERS = 0            # Windows : 0 evite les erreurs de multiprocessing

    cfg.MODEL.ROI_HEADS.NUM_CLASSES = len(CLASS_NAMES)
    cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 512
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
    cfg.MODEL.ROI_BOX_HEAD.CLS_AGNOSTIC_BBOX_REG = True
    cfg.MODEL.MASK_ON = False

    cfg.SOLVER.IMS_PER_BATCH = IMS_PER_BATCH
    cfg.SOLVER.BASE_LR = 0.002
    cfg.SOLVER.MAX_ITER = MAX_ITER
    cfg.SOLVER.STEPS = (int(MAX_ITER * 2 / 3), int(MAX_ITER * 13 / 15))
    cfg.SOLVER.GAMMA = 0.1
    cfg.SOLVER.WARMUP_ITERS = min(1000, MAX_ITER // 10)
    cfg.SOLVER.WARMUP_FACTOR = 1.0 / 1000
    cfg.SOLVER.CHECKPOINT_PERIOD = CHECKPOINT_PERIOD

    cfg.INPUT.MIN_SIZE_TRAIN = (480, 512, 544, 576, 608, 640, 672, 704, 736, 768, 800)
    cfg.INPUT.MAX_SIZE_TRAIN = 1333
    cfg.INPUT.MIN_SIZE_TEST = 800
    cfg.INPUT.MAX_SIZE_TEST = 1333

    cfg.OUTPUT_DIR = str(OUTPUT_DIR)
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    return cfg


class BestModelHook(HookBase):
    """Evalue (AP50) periodiquement et sauvegarde OUTPUT_DIR/model_best.pth."""

    def __init__(self, cfg, period):
        self.cfg, self.period, self.best = cfg, period, 0.0

    def after_step(self):
        it = self.trainer.iter + 1
        if it % self.period != 0 and it != self.trainer.max_iter:
            return
        evaluator = COCOEvaluator("detrac_val", output_dir=os.path.join(self.cfg.OUTPUT_DIR, f"eval_{it}"))
        loader = build_detection_test_loader(self.cfg, "detrac_val")
        results = inference_on_dataset(self.trainer.model, loader, evaluator)
        ap50 = results.get("bbox", {}).get("AP50", 0.0)
        print(f"\n[iter {it}] AP50 = {ap50:.2f} (meilleur = {self.best:.2f})")
        if ap50 > self.best:
            self.best = ap50
            self.trainer.checkpointer.save("model_best")
            print("  -> nouveau meilleur modele : model_best.pth")


class Trainer(DefaultTrainer):
    def build_hooks(self):
        hooks = super().build_hooks()
        hooks.insert(-1, BestModelHook(self.cfg, EVAL_PERIOD))
        return hooks


def main():
    if not (DATASET_PATH / "train" / "images").exists():
        sys.exit(f"Dataset introuvable : {DATASET_PATH}\nVoir les instructions de telechargement (Roboflow, format YOLO).")

    train_json = DATASET_PATH / "train_coco.json"
    val_json = DATASET_PATH / "val_coco.json"
    if not train_json.exists():
        yolo_to_coco(DATASET_PATH / "train" / "images", DATASET_PATH / "train" / "labels", train_json, CLASS_NAMES)
    if not val_json.exists():
        yolo_to_coco(DATASET_PATH / "valid" / "images", DATASET_PATH / "valid" / "labels", val_json, CLASS_NAMES)

    for name in ("detrac_train", "detrac_val"):
        if name in DatasetCatalog.list():
            DatasetCatalog.remove(name)
    register_coco_instances("detrac_train", {}, str(train_json), str(DATASET_PATH / "train" / "images"))
    register_coco_instances("detrac_val", {}, str(val_json), str(DATASET_PATH / "valid" / "images"))
    MetadataCatalog.get("detrac_train").thing_classes = CLASS_NAMES
    MetadataCatalog.get("detrac_val").thing_classes = CLASS_NAMES

    cfg = setup_cfg()
    print(f"Device: {cfg.MODEL.DEVICE} | iterations: {cfg.SOLVER.MAX_ITER} | batch: {cfg.SOLVER.IMS_PER_BATCH}")

    trainer = Trainer(cfg)
    trainer.resume_or_load(resume=False)
    trainer.train()

    best = OUTPUT_DIR / "model_best.pth"
    src = best if best.exists() else OUTPUT_DIR / "model_final.pth"
    FINAL_MODEL.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, FINAL_MODEL)
    print(f"\nModele copie vers : {FINAL_MODEL}")


if __name__ == "__main__":
    main()
