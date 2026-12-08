"""
Karhba Park - Contrôle d'accès d'un parking résidentiel par reconnaissance de matricule
Photo OU vidéo -> [véhicule] -> [matricule] -> [lecture OCR] -> [décision : la barrière s'ouvre ou reste fermée]

- Onglet « Résidents » : chaque habitant enregistre la matricule de sa voiture (stockée dans data/parking/).
- Onglet « Barrière » : la matricule lue est comparée aux résidents ; seule une matricule IDENTIQUE ouvre la barrière.
- Onglet « Historique » : journal de tous les passages (autorisés, refusés, à vérifier).
"""
import base64
import datetime as dt
import json
import uuid
import html as _h
import os
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torchvision
from torchvision import transforms
from torchvision.transforms import functional as F

st.set_page_config(page_title="Karhba Park", page_icon="🅿️", layout="wide", initial_sidebar_state="collapsed")

BASE_DIR = Path(__file__).parent.absolute()
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "src" / "preprocessing"))
from image_enhancing import PlateEnhancer  # noqa: E402

DETECTRON2_PATH = BASE_DIR / "detectron2"
if DETECTRON2_PATH.exists():
    sys.path.insert(0, str(DETECTRON2_PATH))

MODEL_PATHS = {
    "vehicle": BASE_DIR / "models" / "detection" / "cascade_best.pth",
    "plate": BASE_DIR / "models" / "detection" / "fasterrcnn_tunisia_plates.pth",
    "original": BASE_DIR / "models" / "ocr" / "best_crnn_model.pth",
    "light": BASE_DIR / "models" / "ocr" / "light" / "best_crnn_light.pth",
    "full": BASE_DIR / "models" / "ocr" / "full" / "best_crnn_full.pth",
    "aggressive": BASE_DIR / "models" / "ocr" / "aggressive" / "best_crnn_aggressive.pth",
}
METHODS = ["original", "light", "full", "aggressive"]
ENHANCE_NAME = {"original": "none", "light": "light", "full": "full", "aggressive": "aggressive"}
PRIORITY = ["light", "original", "aggressive", "full"]          # departage des egalites
VALID_PLATE = re.compile(r"^(\d{1,3}T\d{1,4}|\d{1,6}N)$")      # 'XXX تونس XXXX' ou 'XXXXXX ن ت'
ARABIC = {"T": "تونس", "N": "ن ت"}                              # jeton du modèle -> mot écrit sur la plaque

CLASS_NAMES = ["truck", "car", "van", "bus"]
CHARACTERS = "0123456789TN"      # ordre de l'alphabet : chiffres, T (تونس), N (ن ت)
IMG_HEIGHT, IMG_WIDTH = 32, 128
RED_BGR = (19, 0, 231)                                           # #E70013 (couleur du theme)

TF = transforms.Compose([transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


# ============================ MODELES ============================
class CRNN(torch.nn.Module):
    def __init__(self, img_height, num_classes, hidden_size=256, num_layers=2):
        super().__init__()
        nn = torch.nn
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(True), nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(True), nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(512, 512, 2, padding=0), nn.BatchNorm2d(512), nn.ReLU(True),
        )
        self.rnn = nn.LSTM(512, hidden_size, num_layers, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        conv = self.cnn(x).squeeze(2).permute(0, 2, 1)
        out, _ = self.rnn(conv)
        return self.fc(out).permute(1, 0, 2)


@st.cache_resource(show_spinner=False)
def load_plate_detector(device):
    m = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None)
    m.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
        m.roi_heads.box_predictor.cls_score.in_features, 2)
    m.load_state_dict(torch.load(MODEL_PATHS["plate"], map_location=device))
    return m.to(device).eval()


@st.cache_resource(show_spinner=False)
def load_ocr(name, device):
    ckpt = torch.load(MODEL_PATHS[name], map_location=device, weights_only=False)
    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    n_cls = state["fc.bias"].shape[0]                       # nombre de classes réellement entraînées (+ blank)
    chars = ckpt.get("characters") if isinstance(ckpt, dict) else None
    chars = chars or CHARACTERS[: n_cls - 1]                # anciens modèles sans 'characters' (T seul, ou T+N)
    net = CRNN(IMG_HEIGHT, n_cls)
    net.load_state_dict(state)
    return net.to(device).eval(), chars


@st.cache_resource(show_spinner=False)
def load_vehicle_detector(conf, device):
    from detectron2.config import get_cfg
    from detectron2.engine import DefaultPredictor

    cfg = get_cfg()
    cfg_file = DETECTRON2_PATH / "configs" / "Misc" / "cascade_mask_rcnn_R_50_FPN_3x.yaml"
    if cfg_file.exists():
        cfg.merge_from_file(str(cfg_file))
    else:
        cfg.merge_from_file(str(DETECTRON2_PATH / "configs" / "COCO-Detection" / "faster_rcnn_R_50_FPN_3x.yaml"))
        cfg.MODEL.ROI_HEADS.NAME = "CascadeROIHeads"
    cfg.MODEL.WEIGHTS = str(MODEL_PATHS["vehicle"])
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = len(CLASS_NAMES)
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = conf
    cfg.MODEL.ROI_BOX_HEAD.CLS_AGNOSTIC_BBOX_REG = True
    cfg.MODEL.MASK_ON = False
    cfg.MODEL.DEVICE = device
    return DefaultPredictor(cfg)


def vehicle_status():
    """(disponible ?, raison) : modele present ET detectron2 importable."""
    if not MODEL_PATHS["vehicle"].exists():
        return False, "le modèle de véhicules n'est pas installé"
    try:
        import detectron2  # noqa: F401
    except Exception:  # noqa: BLE001
        return False, "Detectron2 n'est pas installé"
    return True, ""


# ============================ TRAITEMENT ============================
def detect_plates(detector, image_bgr, device, score_thr):
    with torch.no_grad():
        pred = detector([F.to_tensor(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)).to(device)])[0]
    h, w = image_bgr.shape[:2]
    out = []
    for box, score in zip(pred["boxes"].cpu(), pred["scores"].cpu()):
        if float(score) >= score_thr:
            x1, y1, x2, y2 = [int(v) for v in box.tolist()]
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            if x2 > x1 and y2 > y1:
                out.append(((x1, y1, x2, y2), float(score)))
    return sorted(out, key=lambda t: -t[1])


def read_plate(net_chars, device, img_bgr):
    """Retourne (texte brut, confiance du mot arabe lu par le modèle ou None)."""
    net, chars = net_chars
    rgb = cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), (IMG_WIDTH, IMG_HEIGHT))
    with torch.no_grad():
        out = net(TF(rgb).unsqueeze(0).to(device))
    best_p, best_i = out.softmax(2).squeeze(1).max(1)
    text, prev, word_conf = [], -1, None
    for p_, i in zip(best_p.tolist(), best_i.tolist()):
        if i != 0 and i != prev and i - 1 < len(chars):
            text.append(chars[i - 1])
            if chars[i - 1] in ARABIC and word_conf is None:
                word_conf = p_
        prev = i
    return "".join(text), word_conf


def pretty(raw):
    """'117T3989' -> '117 تونس 3989'   ;   '123456N' -> '123456 ن ت'."""
    for token, word in ARABIC.items():
        if token in raw:
            left, right = raw.split(token, 1)
            return f"{left} {word} {right}".strip()
    return raw


def ascii_plate(raw):
    """Version sans arabe (CSV / Excel) : '117T3989' -> '117 TUN 3989'."""
    words = {"T": " TUN ", "N": " NT "}
    return " ".join(re.sub(r"[TN]", lambda m: words[m.group()], raw).split())


def decide(readings):
    """1) garde les lectures de format valide ; 2) vote CARACTERE PAR CARACTERE parmi celles de meme longueur
    (3 lectures valides ou plus) ; 3) sinon vote simple. Egalites : ordre PRIORITY."""
    valid = {k: v for k, v in readings.items() if VALID_PLATE.match(v)}
    pool = valid or readings
    order = [n for n in PRIORITY if n in pool]
    lengths = Counter(len(v) for v in pool.values())
    best_len = max(lengths, key=lambda L: (lengths[L], -min(order.index(n) for n in order if len(pool[n]) == L)))
    same = [n for n in order if len(pool[n]) == best_len]
    if len(same) >= 3:
        out = []
        for i in range(best_len):
            cnt = Counter(pool[n][i] for n in same)
            top = max(cnt.values())
            out.append(next(pool[n][i] for n in same if cnt[pool[n][i]] == top))
        return "".join(out)
    counts = Counter(pool.values())
    top = max(counts.values())
    for name in order:
        if counts[pool[name]] == top:
            return pool[name]
    return next(iter(pool.values()))


# ============================ ANALYSE ============================
VEHICLE_CONF = 0.5             # seuils fixes : l'utilisateur n'a rien à régler
PLATE_CONF = 0.5
PLATE_CONF_LOW = 0.3           # 2e essai (plaque petite ou floue) si rien n'a été trouvé au 1er
MIN_READ_LEN = 4               # une lecture plus courte est ignorée
VIDEO_SAMPLE_FPS = 2           # la vidéo est découpée en ~2 images par seconde
VIDEO_MAX_FRAMES = 40          # et au maximum 40 images analysées
FRAME_MAX_SIDE = 1600          # taille max d'une image de vidéo (vitesse)
IMAGE_MAX_SIDE = 2200
IMAGE_TYPES = ["jpg", "jpeg", "png"]
VIDEO_TYPES = ["mp4", "mov", "avi", "mkv"]
MODEL_LABEL = {"original": "Image d'origine", "light": "Nettoyage léger", "full": "Nettoyage complet", "aggressive": "Nettoyage fort"}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def load_context(device):
    """Charge tous les modèles du pipeline et garde la raison si les véhicules sont indisponibles."""
    ctx = {"device": device, "plate": load_plate_detector(device), "enhancer": PlateEnhancer(), "vehicle": None,
           "vehicle_error": None, "ocr": {m: load_ocr(m, device) for m in METHODS if MODEL_PATHS[m].exists()}}
    ok, why = vehicle_status()
    if ok:
        try:
            ctx["vehicle"] = load_vehicle_detector(VEHICLE_CONF, device)
        except Exception as e:  # noqa: BLE001
            ctx["vehicle_error"] = f"{type(e).__name__}: {e}"
    else:
        ctx["vehicle_error"] = why
    return ctx


@st.cache_resource(show_spinner="Chargement des modèles…")
def get_context(device):
    return load_context(device)


def analyze_image(image, ctx, cb=None):
    """Pipeline complet sur UNE image : véhicules -> matricules -> lecture.
    Retourne (liste de matricules, cadres des véhicules, infos de diagnostic)."""
    h, w = image.shape[:2]
    cb = cb or (lambda stage: None)
    info = {"vehicles": 0, "found": 0, "veh_error": ctx.get("vehicle_error")}

    # 1) véhicules (automatique)
    cb("vehicles")
    regions, vboxes = [], []
    if ctx["vehicle"] is not None:
        try:
            inst = ctx["vehicle"](image)["instances"].to("cpu")
            for b in inst.pred_boxes.tensor.numpy():
                x1, y1, x2, y2 = max(0, int(b[0])), max(0, int(b[1])), min(w, int(b[2])), min(h, int(b[3]))
                if x2 - x1 > 20 and y2 - y1 > 20:
                    regions.append((x1, y1, image[y1:y2, x1:x2]))
                    vboxes.append((x1, y1, x2, y2))
        except Exception as e:  # noqa: BLE001
            regions, vboxes = [], []
            info["veh_error"] = f"{type(e).__name__}: {e}"
    info["vehicles"] = len(vboxes)

    # 2) matricules : d'abord dans chaque véhicule, sinon dans toute l'image ; 2e essai plus sensible si rien trouvé
    cb("plates")
    found = []
    for thr in (PLATE_CONF, PLATE_CONF_LOW):
        for ox, oy, crop in regions:
            for (x1, y1, x2, y2), score in detect_plates(ctx["plate"], crop, ctx["device"], thr):
                found.append(dict(score=score, box=(x1 + ox, y1 + oy, x2 + ox, y2 + oy)))
        if not found:   # plaque photographiée de très près, ou véhicule non repéré
            for box, score in detect_plates(ctx["plate"], image, ctx["device"], thr):
                found.append(dict(score=score, box=box))
        if found:
            break
    found.sort(key=lambda p: -p["score"])
    kept = []
    for p in found:                                   # supprime les doublons (même plaque vue deux fois)
        if all(iou(p["box"], q["box"]) < 0.5 for q in kept):
            kept.append(p)
    info["found"] = len(kept)

    # 3) lecture (OCR, 4 modèles + vote)
    cb("ocr")
    plates = []
    for p in kept:
        x1, y1, x2, y2 = p["box"]
        crop = image[y1:y2, x1:x2]
        reads, wconf, enh = {}, {}, {}
        for m, net in ctx["ocr"].items():
            enh[m] = ctx["enhancer"].enhance(crop, method=ENHANCE_NAME[m])
            reads[m], wconf[m] = read_plate(net, ctx["device"], enh[m])
        final = decide(reads)
        if len(final) >= MIN_READ_LEN:
            # mot arabe (تونس / ن ت) lu par les modèles, avec sa confiance
            tok = next((c for c in final if c in ARABIC), None)
            confs = [wconf[m] for m in reads if tok and tok in reads[m] and wconf[m] is not None]
            p.update(crop=crop, final=final, valid=bool(VALID_PLATE.match(final)), reads=reads, enh=enh,
                     word=ARABIC.get(tok), word_conf=float(np.mean(confs)) if confs else None)
            plates.append(p)
    plates.sort(key=lambda p: (p["box"][1] // max(1, h // 8), p["box"][0]))
    return plates, vboxes, info


def annotate(image, plates, vboxes):
    """Dessine les véhicules (gris) et les matricules numérotées (rouge)."""
    out = image.copy()
    w = out.shape[1]
    th = max(2, w // 320)
    for vb in vboxes:
        cv2.rectangle(out, vb[:2], vb[2:], (205, 205, 205), max(1, th - 1))
    r = max(13, w // 75)
    for n, p in enumerate(plates, 1):
        x1, y1, x2, y2 = p["box"]
        cv2.rectangle(out, (x1, y1), (x2, y2), RED_BGR, th)
        cx, cy = x1 + r, max(r, y1 - r)
        cv2.circle(out, (cx, cy), r, RED_BGR, -1, cv2.LINE_AA)
        cv2.putText(out, str(n), (cx - r // 2, cy + r // 3), FONT, r / 22, (255, 255, 255), max(1, th // 2), cv2.LINE_AA)
    return out


# ---------- vidéo : découpage en images ----------
def extract_frames(path):
    """Découpe la vidéo en images régulièrement espacées. Retourne ([(temps_s, image)], durée_s)."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []

    def shrink(fr):
        s = FRAME_MAX_SIDE / max(fr.shape[:2])
        return cv2.resize(fr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else fr

    if total > 0:
        duration = total / fps
        n = int(min(VIDEO_MAX_FRAMES, max(1, round(duration * VIDEO_SAMPLE_FPS))))
        idxs = [total // 2] if n == 1 else list(dict.fromkeys(int(i) for i in np.linspace(0, total - 1, n)))
        for i in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, fr = cap.read()
            if ok:
                frames.append((i / fps, shrink(fr)))
    else:                                            # durée inconnue : lecture séquentielle
        step, i = max(1, int(fps / VIDEO_SAMPLE_FPS)), 0
        while len(frames) < VIDEO_MAX_FRAMES:
            ok, fr = cap.read()
            if not ok:
                break
            if i % step == 0:
                frames.append((i / fps, shrink(fr)))
            i += 1
        duration = i / fps
    cap.release()
    return frames, duration


def cluster_texts(texts):
    """Regroupe les lectures qui ne diffèrent que d'un caractère (même matricule lue légèrement autrement)."""
    reps, mapping = [], {}
    for t, _ in Counter(texts).most_common():
        for r in reps:
            if len(r) == len(t) and sum(a != b for a, b in zip(r, t)) <= 1:
                mapping[t] = r
                break
        else:
            reps.append(t)
            mapping[t] = t
    return mapping


def aggregate(per_frame):
    """Regroupe les lectures de toutes les images en matricules distinctes."""
    items = [dict(text=p["final"], valid=p["valid"], score=p["score"], t=f["t"], fi=fi, plate=p)
             for fi, f in enumerate(per_frame) for p in f["plates"]]
    good = [i for i in items if i["valid"]] or items
    mapping = cluster_texts([i["text"] for i in good])
    groups = {}
    for i in good:
        groups.setdefault(mapping[i["text"]], []).append(i)
    out = []
    for text, mem in groups.items():
        best = max(mem, key=lambda m: m["score"])["plate"]
        out.append(dict(text=text, valid=bool(VALID_PLATE.match(text)), count=len({m["fi"] for m in mem}),
                        t_first=min(m["t"] for m in mem), crop=best["crop"], detail=best))
    out.sort(key=lambda g: (-g["count"], g["t_first"]))
    return out


def diagnose(unit, n, with_vehicle, with_plate, veh_error):
    """Message qui dit À QUELLE ÉTAPE ça n'a pas marché (véhicules / matricule / lecture)."""
    msg = f"Aucune matricule lisible. Véhicules détectés sur {with_vehicle}/{n} {unit}, matricule repérée sur {with_plate}/{n}. "
    if veh_error and with_vehicle == 0:
        msg += f"La détection des véhicules a rencontré un problème ({veh_error}). "
    elif with_vehicle == 0:
        msg += "Aucun véhicule n'a été reconnu : le véhicule doit être bien visible. "
    elif with_plate == 0:
        msg += "Les véhicules sont reconnus mais la matricule est trop petite, floue ou cachée. "
    else:
        msg += "La matricule est repérée mais illisible (trop petite ou floue). "
    return msg.strip()


def analyze_video(path, ctx, on_progress):
    frames, duration = extract_frames(path)
    if not frames:
        return None, "Cette vidéo n'a pas pu être lue. Essayez un fichier MP4."
    per_frame, with_vehicle, with_plate, veh_error = [], 0, 0, None
    for k, (t, fr) in enumerate(frames, 1):
        plates, vboxes, info = analyze_image(fr, ctx)
        with_vehicle += bool(info["vehicles"])
        with_plate += bool(info["found"])
        veh_error = veh_error or info["veh_error"]
        per_frame.append(dict(t=t, plates=plates, annotated=annotate(fr, plates, vboxes) if plates else None))
        on_progress(k, len(frames))
    groups = aggregate(per_frame)
    if not groups:
        return None, diagnose("images", len(frames), with_vehicle, with_plate, veh_error)
    shots = sorted((f for f in per_frame if f["annotated"] is not None), key=lambda f: -max(p["score"] for p in f["plates"]))[:3]
    shots.sort(key=lambda f: f["t"])
    rows = [{"Matricule": pretty(g["text"]), "Matricule (latin)": ascii_plate(g["text"]),
             "Vue sur (images)": g["count"], "Première apparition (s)": round(g["t_first"], 1)} for g in groups]
    return dict(kind="video", duration=duration, n_frames=len(frames), with_vehicle=with_vehicle, groups=groups, shots=shots,
                csv=pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig")), None


def analyze_photo(image, ctx, on_stage):
    plates, vboxes, info = analyze_image(image, ctx, cb=on_stage)
    if not plates:
        return None, diagnose("image", 1, int(info["vehicles"] > 0), int(info["found"] > 0), info["veh_error"])
    rows = [{"N°": n, "Matricule": pretty(p["final"]), "Matricule (latin)": ascii_plate(p["final"])}
            for n, p in enumerate(plates, 1)]
    return dict(kind="image", annotated=annotate(image, plates, vboxes), plates=plates, n_vehicles=info["vehicles"],
                csv=pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig")), None


# ============================ OUTILS D'AFFICHAGE ============================
def html(s):
    st.markdown(s.replace("\n", ""), unsafe_allow_html=True)


def pipeline_status(ctx):
    """Petites pastilles : quelles étapes du pipeline sont réellement actives."""
    veh_ok = ctx["vehicle"] is not None
    pills = [("🚗 Véhicules", veh_ok), ("🔴 Matricules", True), (f"🔤 Lecture · {len(ctx['ocr'])} modèles", True)]
    html('<div class="status">' + "".join(
        f'<span class="pill {"ok" if ok else "ko"}">{label} {"✓" if ok else "✗"}</span>' for label, ok in pills) + "</div>")
    if not veh_ok:
        why = _h.escape(str(ctx.get("vehicle_error") or "")[:220])
        html(f'<div class="hint">La détection des véhicules est indisponible ({why}) : '
             "la matricule est recherchée directement dans toute l'image.</div>")


def b64_jpeg(bgr, height=56):
    h, w = bgr.shape[:2]
    im = cv2.resize(bgr, (max(1, int(w * height / h)), height), interpolation=cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return base64.b64encode(buf).decode()


def plate_html(raw):
    """Matricule dessinée comme une plaque tunisienne : chiffres | تونس | chiffres."""
    for i, ch in enumerate(raw):
        if ch in ARABIC:
            left, right = raw[:i], raw[i + 1:]
            parts = ([f"<span>{_h.escape(left)}</span>"] if left else []) + [f'<span class="ar">{ARABIC[ch]}</span>'] \
                    + ([f"<span>{_h.escape(right)}</span>"] if right else [])
            return '<div class="plate">' + "".join(parts) + "</div>"
    return f'<div class="plate"><span>{_h.escape(raw)}</span></div>'


def fmt_time(s):
    s = int(round(s))
    return f"{s // 60}:{s % 60:02d}"


def technical_details(plates):
    """Section repliable : lectures de chaque modèle, mot arabe lu, et images lues par chaque modèle."""
    with st.expander("Détails techniques"):
        rows = []
        for n, p in enumerate(plates, 1):
            row = {"Plaque": n} if len(plates) > 1 else {}
            row["Confiance"] = f"{p['score']:.0%}"
            for m in METHODS:
                if m in p["reads"]:
                    row[MODEL_LABEL[m]] = pretty(p["reads"][m])
            row["Mot arabe lu"] = p["word"] or "—"
            row["Confiance du mot"] = f"{p['word_conf']:.0%}" if p["word_conf"] is not None else "—"
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        for n, p in enumerate(plates, 1):
            st.markdown(f"**Plaque {n} : images lues par chaque modèle**")
            items = [("Plaque découpée", p["crop"])] + [(MODEL_LABEL[m], p["enh"][m]) for m in METHODS if m in p["enh"]]
            for col, (cap, im) in zip(st.columns(len(items)), items):
                with col:
                    st.image(im, caption=cap, channels="BGR", width=150)


# ============================ PARKING : DONNÉES ============================
APP_NAME = "Karhba Park"
DATA_DIR = BASE_DIR / "data" / "parking"
RES_FILE = DATA_DIR / "residents.json"
LOG_FILE = DATA_DIR / "access_log.json"
STATUS_LABEL = {"ok": "Autorisé", "manual": "Autorisé (validation manuelle)", "check": "À vérifier", "no": "Refusé"}


def load_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return []


def save_json(path, data):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def now_str():
    return dt.datetime.now().strftime("%d/%m/%Y %H:%M:%S")


def add_log(plate, status, resident, source):
    log = load_json(LOG_FILE)
    log.append(dict(time=now_str(), plate=plate, decision=STATUS_LABEL[status],
                    name=resident["name"] if resident else "", apt=resident["apt"] if resident else "", source=source))
    save_json(LOG_FILE, log)


def split_raw(raw):
    """'117T3989' -> ('117', 'T', '3989') ; '123456N' -> ('123456', 'N', '')."""
    for i, ch in enumerate(raw):
        if not ch.isdigit():
            return raw[:i], ch, raw[i + 1:]
    return raw, "", ""


def build_plate(kind, left, right):
    left, right = left.strip(), right.strip()
    raw = f"{left}T{right}" if kind == "تونس" else f"{left}N"
    return raw if VALID_PLATE.match(raw) else None


# ============================ PARKING : DÉCISION ============================
def match_plate(text, residents):
    """'ok' = matricule enregistrée (identique) ; 'check' = lecture à 1 caractère d'une matricule enregistrée ; 'no' = inconnue."""
    for r in residents:
        if r["plate"] == text:
            return "ok", r
    for r in residents:
        if len(r["plate"]) == len(text) and sum(a != b for a, b in zip(r["plate"], text)) == 1:
            return "check", r
    return "no", None


def reads_from(res):
    if res["kind"] == "image":
        return [dict(text=p["final"], valid=p["valid"], count=1, crop=p["crop"]) for p in res["plates"]], 1
    return [dict(text=g["text"], valid=g["valid"], count=g["count"], crop=g["crop"]) for g in res["groups"]], res["n_frames"]


def make_decisions(reads, residents, n_frames):
    """La barrière ne s'ouvre automatiquement que sur une matricule IDENTIQUE à une matricule enregistrée.
    Dans une vidéo, la lecture doit aussi être vue sur au moins 2 images. Sinon : à vérifier ou refusé."""
    out = []
    for rd in reads:
        status, res = match_plate(rd["text"], residents)
        reason = ""
        if status == "ok" and n_frames >= 4 and rd["count"] < 2:
            status, reason = "check", "Lecture vue sur une seule image de la vidéo"
        elif status == "check":
            reason = f"Lecture proche de la matricule de {res['name']} (1 caractère de différence)"
        elif status == "no":
            reason = "Matricule non enregistrée" if rd["valid"] else "Lecture incertaine, matricule inconnue"
        out.append(dict(rd, status=status, resident=res, reason=reason))
    return out


def overall_status(decisions):
    sts = [d["status"] for d in decisions]
    if "ok" in sts or "manual" in sts:
        return "ok"
    return "check" if "check" in sts else "no"


# ============================ HABILLAGE ============================
CSS = """
:root{--navy:#0b1220;--indigo:#1e3a8a;--cyan:#22d3ee;--ok:#10b981;--ko:#ef4444;--warn:#f59e0b;--ink:#0f172a;--muted:#64748b;--line:#e2e8f0}
.stApp{background:#f1f5f9;color:var(--ink)}
#MainMenu,footer{visibility:hidden}
header[data-testid="stHeader"]{background:transparent}
.block-container{max-width:1120px;padding-top:1.4rem;padding-bottom:3rem}
.hero{background:linear-gradient(120deg,#0b1220 0%,#1e3a8a 58%,#0e7490 100%);border-radius:28px;padding:34px 40px;margin-bottom:20px;box-shadow:0 18px 40px rgba(15,23,42,.28)}
.hero .title{font-size:2.4rem;font-weight:900;letter-spacing:-.5px;color:#fff;line-height:1.1}
.hero .title span{color:#22d3ee}
.hero .tag{margin-top:8px;font-size:1.05rem;color:#dbeafe}
.steps{display:flex;gap:10px;margin-top:20px;flex-wrap:wrap}
.step{display:flex;align-items:center;gap:9px;background:rgba(255,255,255,.12);border:1px solid rgba(255,255,255,.18);border-radius:999px;padding:7px 16px 7px 8px;font-weight:600;font-size:.92rem;color:#fff}
.step b{display:inline-flex;width:25px;height:25px;border-radius:50%;background:#22d3ee;color:#0b1220;align-items:center;justify-content:center;font-size:.85rem}
.stTabs [data-baseweb="tab-list"]{gap:8px;border-bottom:none}
.stTabs [data-baseweb="tab"]{background:#fff;border:1px solid var(--line);border-radius:14px;padding:10px 22px;height:auto}
.stTabs [data-baseweb="tab"] p{font-weight:700;color:var(--ink)}
.stTabs [aria-selected="true"]{background:#0f172a;border-color:#0f172a}
.stTabs [aria-selected="true"] p{color:#fff}
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"]{display:none}
[data-testid="stFileUploaderDropzone"]{border:2px dashed #1e3a8a;border-radius:20px;background:#fff;padding:24px}
[data-testid="stFileUploaderDropzone"]:hover{background:#eff6ff}
button[kind="primary"],[data-testid="stBaseButton-primary"]{background:linear-gradient(120deg,#1e3a8a,#0e7490);color:#fff;border:none;border-radius:13px;font-weight:700;padding:.7rem 1.4rem}
button[kind="primary"]:hover,[data-testid="stBaseButton-primary"]:hover{filter:brightness(1.12);color:#fff}
[data-testid="stDownloadButton"] button,.stButton button{border-radius:13px;font-weight:600}
.card{background:#fff;border:1px solid var(--line);border-radius:20px;padding:18px 20px;box-shadow:0 2px 12px rgba(15,23,42,.06);margin-bottom:12px;color:var(--ink)}
.section{font-weight:800;font-size:1.2rem;margin:4px 0 12px;color:var(--ink)}
.hint{color:var(--muted);font-size:.93rem;margin:8px 0 14px}
.warnbox{background:#fffbeb;border:1px solid #fde68a;color:#92400e;border-radius:14px;padding:10px 16px}
.small{color:var(--muted);font-size:.85rem}
.status{display:flex;gap:8px;flex-wrap:wrap;margin:6px 0 10px}
.pill{border-radius:999px;padding:5px 14px;font-size:.84rem;font-weight:600}
.pill.ok{background:#dcfce7;color:#166534}
.pill.ko{background:#fee2e2;color:#991b1b}
.how{display:flex;gap:14px;flex-wrap:wrap;margin-top:6px}
.how .card{flex:1;min-width:220px;margin-bottom:0}
.how .ico{font-size:1.9rem}
.how .h{font-weight:800;margin:6px 0 4px;font-size:1.05rem}
.how .d{color:var(--muted);font-size:.93rem;line-height:1.45}
.gate{display:flex;align-items:center;gap:28px;border-radius:26px;padding:20px 32px;margin:8px 0 18px;color:#fff;box-shadow:0 12px 30px rgba(15,23,42,.18)}
.gate.ok{background:linear-gradient(120deg,#047857,#10b981)}
.gate.check{background:linear-gradient(120deg,#b45309,#f59e0b)}
.gate.no{background:linear-gradient(120deg,#991b1b,#ef4444)}
.gate.idle{background:linear-gradient(120deg,#334155,#64748b)}
.gate .svgwrap{flex:0 0 310px}
.gate .gt{font-size:2rem;font-weight:900;letter-spacing:.04em;line-height:1.1}
.gate .gs{font-size:1.12rem;margin-top:8px}
.gate .gm{margin-top:12px;font-size:.84rem;opacity:.85}
.barrier{width:100%;height:auto}
.barrier .arm.open{animation:lift 1.3s cubic-bezier(.2,.8,.2,1) forwards}
@keyframes lift{from{transform:rotate(0deg)}to{transform:rotate(-72deg)}}
.barrier .led{animation:blink 1.4s ease-in-out infinite}
@keyframes blink{50%{opacity:.4}}
.plate-card{display:flex;align-items:center;gap:14px;flex-wrap:wrap}
.num{width:30px;height:30px;border-radius:50%;background:var(--indigo);color:#fff;font-weight:800;display:flex;align-items:center;justify-content:center;flex:none}
.thumb{height:56px;border-radius:9px;border:1px solid var(--line);flex:none}
.mid{flex:1;min-width:230px}
.plate{display:inline-flex;align-items:center;direction:ltr;background:#fff;border:3px solid #0f172a;border-radius:11px;padding:4px 16px;gap:14px;font-family:"Arial Black","Segoe UI",Arial,sans-serif;font-weight:900;font-size:1.8rem;letter-spacing:3px;color:#0f172a;box-shadow:inset 0 0 0 2px #fff,inset 0 0 0 3px #cbd5e1}
.plate .ar{font-family:"Segoe UI",Tahoma,Arial,sans-serif;font-size:1.4rem;letter-spacing:0;direction:rtl;padding:0 14px;border-left:2px solid #0f172a;border-right:2px solid #0f172a;line-height:1.35}
.sub{color:var(--muted);font-size:.86rem;margin-top:7px}
.chip{border-radius:999px;padding:5px 14px;font-size:.84rem;font-weight:700;white-space:nowrap}
.chip.ok{background:#dcfce7;color:#166534}
.chip.check{background:#fef3c7;color:#92400e}
.chip.no{background:#fee2e2;color:#991b1b}
.stats{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:16px}
.stat{flex:1;min-width:150px;background:#fff;border:1px solid var(--line);border-radius:18px;padding:14px 18px;box-shadow:0 2px 12px rgba(15,23,42,.06)}
.stat .v{font-size:1.8rem;font-weight:800;line-height:1.1}
.stat .l{color:var(--muted);font-size:.85rem;margin-top:2px}
.stat.ok .v{color:#059669}.stat.no .v{color:#dc2626}.stat.check .v{color:#d97706}.stat.all .v{color:#1e3a8a}
.rcard{display:flex;align-items:center;gap:16px;flex-wrap:wrap}
.av{width:46px;height:46px;border-radius:50%;background:linear-gradient(135deg,#1e3a8a,#0e7490);color:#fff;font-weight:800;display:flex;align-items:center;justify-content:center;flex:none}
.rn{font-weight:800;font-size:1.05rem}
"""


def inject_css():
    st.markdown("<style>" + re.sub(r"\n\s*\n", "\n", CSS) + "</style>", unsafe_allow_html=True)


def hero():
    html(f'<div class="hero"><div class="title">🅿️ {_h.escape(APP_NAME.split()[0])} <span>{_h.escape(" ".join(APP_NAME.split()[1:]))}</span></div>'
         '<div class="tag">Parking résidentiel intelligent : la barrière s\'ouvre pour les résidents et reste fermée pour les inconnus</div>'
         '<div class="steps"><div class="step"><b>1</b>Détection du véhicule</div>'
         '<div class="step"><b>2</b>Repérage de la matricule</div>'
         '<div class="step"><b>3</b>Lecture du numéro</div>'
         '<div class="step"><b>4</b>Contrôle d\'accès</div></div></div>')


def how_it_works():
    html('<div class="section">Comment ça marche</div><div class="how">'
         '<div class="card"><div class="ico">👥</div><div class="h">1 · Les résidents s\'enregistrent</div>'
         '<div class="d">Chaque habitant déclare la matricule de sa voiture (onglet « Résidents »).</div></div>'
         '<div class="card"><div class="ico">🚗</div><div class="h">2 · Un véhicule arrive</div>'
         '<div class="d">Photo ou vidéo à l\'entrée : le véhicule, sa matricule, puis le numéro sont lus automatiquement.</div></div>'
         '<div class="card"><div class="ico">🚧</div><div class="h">3 · La barrière décide</div>'
         '<div class="d">Matricule enregistrée : la barrière s\'ouvre. Voiture inconnue : elle reste fermée.</div></div></div>')


def barrier_svg(state):
    light = {"idle": "#cbd5e1", "ok": "#34d399", "check": "#fde68a", "no": "#fecaca"}[state]
    arm = "arm open" if state == "ok" else "arm"
    return ('<svg viewBox="0 0 320 170" class="barrier" xmlns="http://www.w3.org/2000/svg"><defs>'
            '<pattern id="stripes" width="30" height="30" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
            '<rect width="15" height="30" fill="#ef4444"/><rect x="15" width="15" height="30" fill="#f8fafc"/></pattern></defs>'
            '<rect x="0" y="150" width="320" height="8" rx="4" fill="rgba(255,255,255,.35)"/>'
            f'<g class="{arm}" style="transform-origin:58px 96px"><rect x="58" y="86" width="244" height="20" rx="5" fill="url(#stripes)" stroke="#1e293b" stroke-width="2"/></g>'
            '<rect x="22" y="66" width="40" height="86" rx="9" fill="#0f172a"/>'
            f'<circle cx="42" cy="84" r="9" fill="{light}" class="led"/>'
            '<rect x="30" y="104" width="24" height="38" rx="5" fill="#1e3a8a"/>'
            '<text x="42" y="131" text-anchor="middle" font-size="22" font-weight="800" fill="#ffffff" font-family="Arial">P</text></svg>')


GATE_TITLE = {"ok": "ACCÈS AUTORISÉ", "check": "VÉRIFICATION REQUISE", "no": "ACCÈS REFUSÉ", "idle": "EN ATTENTE D'UN VÉHICULE"}


def gate_html(state, sub):
    return (f'<div class="gate {state}"><div class="svgwrap">{barrier_svg(state)}</div><div class="gtxt">'
            f'<div class="gt">{GATE_TITLE[state]}</div><div class="gs">{sub}</div>'
            '<div class="gm">Simulation de la barrière · en réel, ce signal commande le relais du moteur</div></div></div>')


def access_card(n, d):
    r = d["resident"]
    st_ = "ok" if d["status"] in ("ok", "manual") else d["status"]
    if d["status"] in ("ok", "manual"):
        sub = f'{_h.escape(r["name"])} · appartement {_h.escape(r["apt"])}' + (" · validé par le gardien" if d["status"] == "manual" else "")
    else:
        sub = _h.escape(d["reason"])
    label = {"ok": "✅ Autorisé", "check": "⚠️ À vérifier", "no": "⛔ Refusé"}[st_]
    return ('<div class="card plate-card">'
            f'<div class="num">{n}</div><img class="thumb" src="data:image/jpeg;base64,{b64_jpeg(d["crop"])}"/>'
            f'<div class="mid">{plate_html(d["text"])}<div class="sub">{sub}</div></div><span class="chip {st_}">{label}</span></div>')


def resident_card(r):
    ini = "".join(w[0] for w in r["name"].split()[:2]).upper() or "?"
    return ('<div class="card rcard">'
            f'<div class="av">{_h.escape(ini)}</div><div class="mid"><div class="rn">{_h.escape(r["name"])}</div>'
            f'<div class="small">Appartement {_h.escape(r["apt"])} · ajouté le {_h.escape(r["added"])}</div></div>{plate_html(r["plate"])}</div>')


def stat_tiles(items):
    html('<div class="stats">' + "".join(
        f'<div class="stat {k}"><div class="v">{v}</div><div class="l">{l}</div></div>' for k, v, l in items) + "</div>")


def load_image(up):
    img = cv2.imdecode(np.frombuffer(up.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    s = IMAGE_MAX_SIDE / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


# ============================ PAGE : BARRIÈRE ============================
def validate_manual(i):
    state = st.session_state["access"]
    d = state["decisions"][i]
    d["status"] = "manual"
    state["status"] = overall_status(state["decisions"])
    add_log(d["text"], "manual", d["resident"], state["source"])


def render_access(state):
    decisions, status = state["decisions"], state["status"]
    ok_d = next((d for d in decisions if d["status"] in ("ok", "manual")), None)
    if status == "ok":
        sub = f'Bienvenue {_h.escape(ok_d["resident"]["name"])} · appartement {_h.escape(ok_d["resident"]["apt"])} : la barrière s\'ouvre'
    elif status == "check":
        sub = "La lecture est proche d'une matricule enregistrée : un gardien doit confirmer"
    elif state["res"] is None:
        sub = "Aucune matricule lisible : la barrière reste fermée"
    else:
        sub = "Véhicule inconnu : la barrière reste fermée"
    html(gate_html(status, sub))
    if state["res"] is None:
        st.warning(state["err"])
        return
    res = state["res"]
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        st.image(res["annotated"] if res["kind"] == "image" else res["shots"][0]["annotated"], channels="BGR")
        if res["kind"] == "video":
            st.caption(f'Vidéo analysée : {res["n_frames"]} images extraites')
    with right:
        st.markdown('<div class="section">Matricule(s) lue(s)</div>', unsafe_allow_html=True)
        for i, d in enumerate(decisions):
            html(access_card(i + 1, d))
            if d["status"] == "check":
                st.button("✅ Valider l'ouverture (gardien)", key=f"val{i}", on_click=validate_manual, args=(i,))
    plates = res["plates"] if res["kind"] == "image" else [g["detail"] for g in res["groups"]]
    technical_details(plates)


def page_gate(ctx):
    residents = load_json(RES_FILE)
    pipeline_status(ctx)
    if not residents:
        html('<div class="hint warnbox">Aucun résident enregistré : toute voiture sera refusée. Ajoutez des résidents dans l\'onglet « Résidents ».</div>')
    up = st.file_uploader("Photo ou vidéo du véhicule à l'entrée", type=IMAGE_TYPES + VIDEO_TYPES, key="gate_up")
    with st.expander("📷 Ou utiliser la caméra"):
        cam = st.camera_input("Photographier le véhicule", key="gate_cam", label_visibility="collapsed")
    src = up if up is not None else cam

    if src is None:
        html(gate_html("idle", "Déposez une photo ou une vidéo du véhicule à l'entrée"))
        how_it_works()
        return

    ext = Path(src.name).suffix.lower().lstrip(".")
    is_video = ext in VIDEO_TYPES
    key = (src.name, src.size)
    state = st.session_state.get("access")
    if state and state["key"] == key:
        render_access(state)
        return

    image = None
    if not is_video:
        image = load_image(src)
        if image is None:
            st.error("Cette image n'a pas pu être lue. Essayez un autre fichier JPG ou PNG.")
            return
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        st.video(src.getvalue()) if is_video else st.image(image, channels="BGR")
    with right:
        html(gate_html("idle", "Véhicule détecté à l'entrée : prêt à vérifier l'accès"))
        go = st.button("Vérifier l'accès", type="primary")
    if not go:
        return

    prog = st.progress(0.0, text="Chargement des modèles…")
    try:
        if is_video:
            with tempfile.NamedTemporaryFile(delete=False, suffix="." + ext) as tmp:
                tmp.write(src.getvalue())
            try:
                res, err = analyze_video(tmp.name, ctx, lambda k, n: prog.progress(k / n, text=f"Analyse des images de la vidéo… {k}/{n}"))
            finally:
                try:
                    os.unlink(tmp.name)
                except OSError:
                    pass
        else:
            stages = {"vehicles": (0.15, "① Détection du véhicule…"), "plates": (0.5, "② Repérage de la matricule…"),
                      "ocr": (0.8, "③ Lecture du numéro…")}
            res, err = analyze_photo(image, ctx, lambda s: prog.progress(*stages[s]))
    except Exception as e:  # noqa: BLE001
        res, err = None, f"Une erreur est survenue pendant l'analyse : {e}"
    prog.empty()

    if res is None:
        decisions, status = [], "no"
        add_log("—", "no", None, src.name)
    else:
        reads, n_frames = reads_from(res)
        decisions = make_decisions(reads, residents, n_frames)
        status = overall_status(decisions)
        for d in decisions:
            add_log(d["text"], d["status"], d["resident"], src.name)
    st.session_state["access"] = dict(key=key, res=res, err=err, decisions=decisions, status=status, source=src.name)
    st.rerun()


# ============================ PAGE : RÉSIDENTS ============================
def add_resident():
    s = st.session_state
    raw = build_plate(s.get("reg_kind", "تونس"), s.get("reg_left", ""), s.get("reg_right", "") if s.get("reg_kind", "تونس") == "تونس" else "")
    residents = load_json(RES_FILE)
    name, apt = s.get("reg_name", "").strip(), s.get("reg_apt", "").strip()
    if not name or not apt:
        s["msg"] = ("error", "Indiquez le nom du résident et son appartement.")
    elif raw is None:
        s["msg"] = ("error", "Matricule invalide : chiffres uniquement (تونس : 1 à 3 chiffres + 1 à 4 chiffres ; ن ت : 1 à 6 chiffres).")
    elif any(r["plate"] == raw for r in residents):
        s["msg"] = ("error", "Cette matricule est déjà enregistrée.")
    else:
        residents.append(dict(id=uuid.uuid4().hex[:8], name=name, apt=apt, plate=raw, added=dt.datetime.now().strftime("%d/%m/%Y")))
        save_json(RES_FILE, residents)
        s["msg"] = ("success", f"Résident ajouté : {name}")
        for k in ("reg_name", "reg_apt", "reg_left", "reg_right"):
            s[k] = ""


def delete_resident(rid):
    save_json(RES_FILE, [r for r in load_json(RES_FILE) if r["id"] != rid])


def page_residents(ctx):
    s = st.session_state
    pf = s.pop("prefill", None)                       # matricule lue sur une photo -> pré-remplit le formulaire
    if pf:
        left, tok, right = split_raw(pf)
        s["reg_kind"] = "ن ت" if tok == "N" else "تونس"
        s["reg_left"], s["reg_right"] = left, right
    s.setdefault("reg_kind", "تونس")

    msg = s.pop("msg", None)
    if msg:
        (st.success if msg[0] == "success" else st.error)(msg[1])

    st.markdown('<div class="section">Ajouter un résident</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.text_input("Nom du résident", key="reg_name", placeholder="Ex. Ahmed Ben Salah")
        st.text_input("Appartement", key="reg_apt", placeholder="Ex. B12")
    with c2:
        kind = st.radio("Type de matricule", ["تونس", "ن ت"], horizontal=True, key="reg_kind")
        if kind == "تونس":
            a, b = st.columns(2)
            a.text_input("Numéro (1 à 3 chiffres)", key="reg_left", max_chars=3)
            b.text_input("Numéro (1 à 4 chiffres)", key="reg_right", max_chars=4)
        else:
            st.text_input("Numéro (1 à 6 chiffres)", key="reg_left", max_chars=6)
        raw = build_plate(kind, s.get("reg_left", ""), s.get("reg_right", "") if kind == "تونس" else "")
        html(plate_html(raw) if raw else '<div class="small">L\'aperçu de la plaque apparaît ici</div>')
    st.button("Ajouter le résident", type="primary", on_click=add_resident)

    with st.expander("📷 Remplir à partir d'une photo de la voiture"):
        pic = st.file_uploader("Photo de la voiture", type=IMAGE_TYPES, key="reg_photo", label_visibility="collapsed")
        if pic is not None and st.button("Lire la matricule", key="reg_read"):
            img = load_image(pic)
            plates, _, _ = analyze_image(img, ctx) if img is not None else ([], [], {})
            s["reg_found"] = [p["final"] for p in plates if p["valid"]]
            if not s["reg_found"]:
                st.warning("Aucune matricule lisible sur cette photo : saisissez-la à la main.")
        for i, f in enumerate(s.get("reg_found", [])):
            html(plate_html(f))
            st.button("Utiliser cette matricule", key=f"use{i}", on_click=lambda f=f: s.update(prefill=f))

    residents = load_json(RES_FILE)
    st.markdown(f'<div class="section" style="margin-top:22px">Résidents enregistrés ({len(residents)})</div>', unsafe_allow_html=True)
    if not residents:
        html('<div class="hint">Aucun résident pour le moment.</div>')
    for r in residents:
        c_card, c_del = st.columns([6, 1])
        with c_card:
            html(resident_card(r))
        with c_del:
            st.button("🗑 Retirer", key=f"del{r['id']}", on_click=delete_resident, args=(r["id"],))


# ============================ PAGE : HISTORIQUE ============================
def page_history():
    log = load_json(LOG_FILE)
    ok = sum(1 for e in log if e["decision"].startswith("Autorisé"))
    stat_tiles([("all", len(log), "passages enregistrés"), ("ok", ok, "accès autorisés"),
                ("no", sum(1 for e in log if e["decision"] == "Refusé"), "accès refusés"),
                ("check", sum(1 for e in log if e["decision"] == "À vérifier"), "à vérifier")])
    if not log:
        html('<div class="hint">Aucun passage pour le moment : le journal se remplit à chaque vérification d\'accès.</div>')
        return
    df = pd.DataFrame(log[::-1]).rename(columns={"time": "Date et heure", "plate": "Matricule", "decision": "Décision",
                                                 "name": "Résident", "apt": "Appartement", "source": "Fichier"})
    df["Matricule"] = df["Matricule"].map(pretty)
    st.dataframe(df, hide_index=True)
    c1, c2 = st.columns([1, 1])
    with c1:
        st.download_button("⬇️ Télécharger le journal (CSV)", df.to_csv(index=False).encode("utf-8-sig"), "journal_acces.csv", "text/csv")
    with c2:
        if st.checkbox("Je veux vider le journal", key="clear_ok"):
            st.button("Vider le journal", on_click=lambda: save_json(LOG_FILE, []))


# ============================ INTERFACE ============================
def main():
    inject_css()
    hero()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if not MODEL_PATHS["plate"].exists() or not any(MODEL_PATHS[m].exists() for m in METHODS):
        st.error("Il manque des modèles dans le dossier `models/`. "
                 "Détecteur de plaques : `models/detection/fasterrcnn_tunisia_plates.pth` ; "
                 "OCR : `models/ocr/best_crnn_model.pth`.")
        st.stop()
    ctx = get_context(device)

    tab_gate, tab_res, tab_log = st.tabs(["🚪 Barrière", "👥 Résidents", "📜 Historique"])
    with tab_gate:
        page_gate(ctx)
    with tab_res:
        page_residents(ctx)
    with tab_log:
        page_history()


if __name__ == "__main__":
    main()
