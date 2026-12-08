# 🅿️ Karhba Park : contrôle d'accès d'un parking par reconnaissance de matricule

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-interface-FF4B4B?logo=streamlit&logoColor=white)
![Detectron2](https://img.shields.io/badge/Detectron2-Cascade%20R--CNN-0e7490)

Système complet de **reconnaissance automatique des matricules tunisiennes** à partir d'une photo ou d'une vidéo, appliqué à un **parking résidentiel privé** : la barrière s'ouvre automatiquement pour les voitures des résidents enregistrés et reste fermée pour les véhicules inconnus.

Projet du cours *Vision par ordinateur et application*, Faculté des Sciences de Sfax (Université de Sfax), filière I3, 2026-2027.

![Aperçu de l'application](docs/images/02-acces-autorise.png)

---

## Sommaire
1. [Fonctionnalités](#-fonctionnalités)
2. [Aperçu de l'interface](#-aperçu-de-linterface)
3. [Architecture du système](#-architecture-du-système)
4. [Modèles et données](#-modèles-et-données)
5. [Résultats expérimentaux](#-résultats-expérimentaux)
6. [Structure du projet](#-structure-du-projet)
7. [Installation](#-installation)
8. [Utilisation](#-utilisation)
9. [Règles de décision de la barrière](#-règles-de-décision-de-la-barrière)
10. [Entraîner les modèles](#-entraîner-les-modèles)
11. [Évaluer et comparer les modèles](#-évaluer-et-comparer-les-modèles)
12. [Dépannage](#-dépannage)
13. [Limites et perspectives](#-limites-et-perspectives)
14. [Crédits et licence](#-crédits-et-licence)

---

## ✨ Fonctionnalités

- **Photo ou vidéo** : une vidéo est découpée en images (≈ 2 par seconde, 40 au maximum) et chaque image est analysée.
- **Chaîne automatique** : détection du véhicule → repérage de la matricule → lecture OCR. Aucun réglage pour l'utilisateur.
- **Lecture des mots arabes** : le format `XXX تونس XXXX` est reconnu et affiché comme sur la plaque. Le format `XXXXXX ن ت` est également géré.
- **4 modèles OCR + vote** : quatre prétraitements d'image (original, léger, complet, fort), puis vote caractère par caractère.
- **Contrôle d'accès** : base de résidents, décision *autorisé / à vérifier / refusé*, barrière animée, validation manuelle par un gardien.
- **Journal des passages** : historique horodaté, compteurs, export CSV.
- **Détails techniques** : lecture de chaque modèle, images prétraitées et confiance du mot arabe, pour comprendre la décision.

## 🖼️ Aperçu de l'interface

| | |
|---|---|
| ![En attente](docs/images/01-accueil.png) **Accueil** : en attente d'un véhicule | ![Autorisé](docs/images/02-acces-autorise.png) **Accès autorisé** : la barrière s'ouvre |
| ![Refusé](docs/images/03-acces-refuse.png) **Accès refusé** : véhicule inconnu | ![À vérifier](docs/images/04-verification-requise.png) **Vérification requise** : validation par le gardien |
| ![Détails](docs/images/05-details-techniques.png) **Détails techniques** : lecture de chaque modèle | ![Résidents](docs/images/06-residents.png) **Résidents** : enregistrement des matricules |
| ![Historique](docs/images/07-historique.png) **Historique** : journal des passages | ![Vidéo](docs/images/08-video.png) **Mode vidéo** : matricules distinctes et moments clés |

## 🧠 Architecture du système

```mermaid
flowchart LR
    A[Photo ou vidéo] -->|vidéo : ~2 images/s| B[Images]
    B --> C["Détection des véhicules<br/>Cascade R-CNN (Detectron2)"]
    C --> D["Détection de la matricule<br/>Faster R-CNN ResNet-50 + FPN"]
    D --> E["Prétraitement de la plaque<br/>4 variantes"]
    E --> F["OCR : 4 modèles CRNN<br/>+ vote"]
    F --> G{Matricule enregistrée ?}
    G -->|identique| H[Barrière ouverte]
    G -->|proche d'une matricule connue| I[Validation par le gardien]
    G -->|inconnue| J[Barrière fermée]
```

1. **Détection des véhicules** : Cascade R-CNN (ResNet-50 + FPN, Detectron2) cherche les véhicules (camion, voiture, camionnette, bus) pour réduire la zone de recherche.
2. **Détection de la matricule** : Faster R-CNN (ResNet-50 + FPN, torchvision) localise la plaque dans chaque véhicule. Si aucune plaque n'est trouvée dans les véhicules, elle est cherchée dans toute l'image, puis la recherche est refaite avec un seuil plus sensible.
3. **Prétraitement** : quatre variantes de la plaque (`original`, `light`, `full`, `aggressive` : débruitage, agrandissement, contraste CLAHE, binarisation…).
4. **OCR** : un CRNN (CNN + BiLSTM, perte CTC) par variante. Les lectures de format valide sont privilégiées, puis vote caractère par caractère.
5. **Décision** : comparaison à la liste des résidents (voir [règles de décision](#-règles-de-décision-de-la-barrière)).

## 📦 Modèles et données

| Étape | Modèle | Données d'entraînement |
|---|---|---|
| Véhicules | Cascade R-CNN R-50-FPN (Detectron2), 4 classes | [UA-DETRAC 10K (Roboflow)](https://universe.roboflow.com/rjacaac1/ua-detrac-dataset-10k/dataset/2) |
| Matricule | Faster R-CNN R-50-FPN (torchvision), 2 classes (fond + plaque) | [Tunisian Licensed Plates](https://datasetninja.com/tunisian-licensed-plates) : 709 images (567 apprentissage, 142 test) |
| OCR | CRNN (CNN + BiLSTM + CTC), 4 variantes de prétraitement | [Zindi : AI Hack Tunisia 2, Computer Vision Challenge 2](https://zindi.africa/competitions/ai-hack-tunisia-2-computer-vision-challenge-2/data) : 900 plaques |

> **Les modèles entraînés (`.pth`) ne sont pas dans le dépôt** (fichiers trop lourds). Ils sont à placer dans `models/` (voir [Installation](#-installation)). Lien de téléchargement : **[À COMPLÉTER : Google Drive / GitHub Releases]**

Fichiers attendus :

```
models/
├── detection/
│   ├── cascade_best.pth                 # détection des véhicules
│   └── fasterrcnn_tunisia_plates.pth    # détection de la matricule
└── ocr/
    ├── best_crnn_model.pth              # OCR « original »
    ├── light/best_crnn_light.pth        # optionnels : variantes de prétraitement
    ├── full/best_crnn_full.pth
    └── aggressive/best_crnn_aggressive.pth
```

Seuls `fasterrcnn_tunisia_plates.pth` et `best_crnn_model.pth` sont indispensables ; sans `cascade_best.pth` la matricule est cherchée dans toute l'image, et sans les variantes l'application utilise le seul modèle OCR disponible.

## 📊 Résultats expérimentaux

Résultats obtenus sur notre machine avec les notebooks du dossier `notebooks/`.

### Détection de la matricule : comparaison de deux modèles (142 images de test)

| Métrique | **A · ResNet-50 + FPN** (retenu) | B · MobileNetV3 + FPN |
|---|---|---|
| AP50 | 99,9 % | 99,9 % |
| mAP 0,5:0,95 | **74,2 %** | 67,4 % |
| Précision | 94,7 % | **99,3 %** |
| Rappel | **100 %** | 99,3 % |
| F1 | 97,3 % | **99,3 %** |
| IoU moyen | **86,7 %** | 83,8 % |
| Fausses alertes / manquées | 8 / 0 | **1 / 1** |
| Temps par image (CPU) | 2 979 ms | **151 ms** |
| Paramètres / taille | 41,4 M / 166 Mo | **18,9 M / 76 Mo** |

**Choix : ResNet-50 + FPN**, pour la qualité du cadrage (meilleur IoU et mAP) et son rappel de 100 % : la plaque est ensuite découpée pour l'OCR. Le compromis accepté : un modèle plus lent et plus de fausses alertes. Le modèle B (MobileNetV3) a été entraîné en version allégée (6 époques, entrée 512 px) : une partie de son avantage de vitesse vient de la taille d'entrée. MobileNetV3 reste une piste pour le temps réel.

![Comparaison des détecteurs de matricule](docs/images/comparaison_detection_plaques.png)

### Détection des véhicules
Le Cascade R-CNN entraîné sur UA-DETRAC atteint un **AP50 de 96,5 %**, contre **67,8 %** pour un Faster R-CNN générique pré-entraîné sur COCO (notebook `04_comparaison_vehicules.ipynb`).

### OCR : 4 modèles et vote (200 plaques)

| Modèle | Plaque entière | Par caractère | CER | Format valide |
|---|---|---|---|---|
| Original | 96,0 % | 99,1 % | 0,9 % | 98,5 % |
| Léger | 95,5 % | 99,0 % | 1,0 % | 99,0 % |
| Complet | 95,0 % | 98,6 % | 1,4 % | 99,0 % |
| Fort | 94,5 % | 98,5 % | 1,5 % | 99,0 % |
| **Vote des 4 modèles** | **98,0 %** | **99,7 %** | **0,3 %** | **99,5 %** |

**Limite importante** : ces 200 plaques sont tirées du dataset (900 plaques), qui peut contenir des images vues à l'entraînement ; les chiffres OCR sont donc probablement optimistes. Les écarts entre modèles sont faibles (1,5 point au plus). Une validation sur de nouvelles photos reste à faire.

## 🗂️ Structure du projet

```
.
├── app.py                          # application Streamlit « Karhba Park »
├── requirements.txt
├── platedetectortest.py            # détection de plaques (script en ligne de commande)
├── vehicle_detection_inference.py  # détection de véhicules (script en ligne de commande)
├── test_crnn_model.py              # test de l'OCR
├── src/
│   ├── detection/                  # entraînement : véhicules, plaques
│   ├── ocr/                        # entraînement : CRNN (original et variantes)
│   └── preprocessing/image_enhancing.py   # 4 prétraitements de la plaque
├── notebooks/                      # tests et comparaisons (01 à 05)
├── models/                         # modèles entraînés (non versionnés)
├── data/
│   ├── raw/                        # datasets (non versionnés)
│   └── parking/                    # résidents et journal (créés par l'application, non versionnés)
├── results/                        # CSV, JSON et graphiques des évaluations
├── docs/images/                    # captures d'écran du README
└── detectron2/                     # cloné séparément (non versionné)
```

## 🚀 Installation

**Prérequis** : Python 3.11 (version utilisée pour le développement), Git. Une carte graphique NVIDIA accélère fortement l'entraînement, mais l'application tourne aussi sur CPU.

```bash
# 1. Cloner le projet
git clone https://github.com/<votre-compte>/<votre-depot>.git
cd <votre-depot>

# 2. Environnement virtuel
python -m venv venv
venv\Scripts\activate            # Windows (PowerShell)
# source venv/bin/activate       # Linux / macOS

# 3. PyTorch (choisir UNE ligne)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118   # GPU NVIDIA (CUDA 11.8)
# pip install torch torchvision torchaudio                                                    # CPU

# 4. Dépendances du projet
pip install -r requirements.txt

# 5. Detectron2 : à cloner dans le dossier du projet (pas d'installation obligatoire)
git clone https://github.com/facebookresearch/detectron2.git
```

6. **Placer les modèles** dans `models/detection/` et `models/ocr/` (voir [Modèles et données](#-modèles-et-données)).

Vérifier l'installation (depuis un autre dossier que le projet) :

```bash
python -c "import torch, detectron2; print(torch.__version__, torch.cuda.is_available(), detectron2.__version__)"
```

> L'application ajoute elle-même le dossier `detectron2/` au chemin Python. Si l'import échoue, essayez `pip install --no-build-isolation -e detectron2`. L'avertissement « Error checking compiler version for cl » sous Windows est sans conséquence.

## ▶️ Utilisation

```bash
streamlit run app.py
```

Puis ouvrir http://localhost:8501. L'interface comporte trois onglets.

**🚪 Barrière**
1. Déposer une photo ou une vidéo du véhicule (ou utiliser la caméra).
2. Cliquer sur **Vérifier l'accès**.
3. La barrière s'ouvre ou reste fermée, avec la matricule lue et le nom du résident. La section **Détails techniques** montre la lecture de chaque modèle.

**👥 Résidents**
- Enregistrer un résident : nom, appartement, matricule (تونس ou ن ت), avec aperçu de la plaque.
- Ou cliquer sur **Remplir à partir d'une photo de la voiture** : la matricule est lue automatiquement.
- Les résidents sont enregistrés dans `data/parking/residents.json`.

**📜 Historique** : tous les passages (autorisés, refusés, à vérifier), compteurs et export CSV (`data/parking/access_log.json`).

**Scénario de démonstration** : enregistrer la matricule d'une photo de test dans l'onglet Résidents, charger cette photo dans l'onglet Barrière (la barrière s'ouvre), puis charger la photo d'une autre voiture (la barrière reste fermée).

Scripts en ligne de commande (optionnels) :

```bash
python vehicle_detection_inference.py   # véhicules : data/samples/test1.jpg -> data/processed/detected_vehicules/
python platedetectortest.py             # plaques    : véhicules détectés -> data/processed/detected_plates/
python src/preprocessing/image_enhancing.py   # 4 prétraitements des plaques détectées
```

## 🔐 Règles de décision de la barrière

| Situation | Décision |
|---|---|
| Matricule lue **identique** à celle d'un résident | ✅ **Autorisé** : la barrière s'ouvre |
| Lecture à **1 seul caractère** d'une matricule enregistrée | ⚠️ **À vérifier** : un gardien peut valider |
| (Vidéo) Matricule identique mais vue sur **une seule image** | ⚠️ **À vérifier** |
| Matricule non enregistrée, ou lecture incertaine | ⛔ **Refusé** : la barrière reste fermée |
| Aucune matricule lisible | ⛔ **Refusé** |

Une erreur de lecture ne peut donc jamais ouvrir la barrière à un inconnu. Chaque décision est enregistrée dans le journal.

> La barrière est **simulée à l'écran**. Dans une installation réelle, le signal d'ouverture commanderait un relais (par exemple un Raspberry Pi).

## 🏋️ Entraîner les modèles

| Modèle | Commande / notebook | Où |
|---|---|---|
| Véhicules | `src/detection/VehiculeDetection.ipynb` ou `train_vehicle_detector.py` (dataset UA-DETRAC au format YOLO dans Google Drive) | Google Colab (GPU) |
| Matricule | `python src/detection/train_license_plate_detector.py` (dataset dans `data/raw/tunisian-licensed-plates-DatasetNinja/`) | GPU conseillé |
| OCR (original) | `python src/ocr/train_crnn_tunisian_plates.py` (dataset Zindi dans `data/raw/OCR_Dataset_Models/`) | GPU conseillé |
| OCR (variantes) | `python src/ocr/train_multi_enhancement_crnn.py` | GPU conseillé |

Alphabet de l'OCR : chiffres `0-9`, `T` (= تونس) et `N` (= ن ت, très rare dans les données : 5 plaques sur 900).

## 📏 Évaluer et comparer les modèles

Ouvrir le dossier du projet dans VS Code, choisir le noyau du `venv`, puis exécuter les notebooks :

| Notebook | Contenu |
|---|---|
| `01_test_detection_vehicules.ipynb` | métriques de la détection de véhicules (AP, précision, rappel) |
| `02_test_detection_plaques.ipynb` | métriques de la détection de matricule (AP50, IoU, précision, rappel, F1) |
| `03_test_ocr.ipynb` | exactitude de l'OCR, comparaison des 4 modèles et du vote |
| `04_comparaison_vehicules.ipynb` | Cascade R-CNN affiné contre Faster R-CNN COCO |
| `05_comparaison_detection_plaques.ipynb` | ResNet-50 contre MobileNetV3 (précision, vitesse, taille) |

Les tableaux et graphiques sont enregistrés dans `results/`.

## 🛠️ Dépannage

| Problème | Solution |
|---|---|
| Pastille « Véhicules ✗ » dans l'application | Detectron2 absent ou `cascade_best.pth` manquant : la raison s'affiche sous la pastille. L'application cherche alors la matricule dans toute l'image. |
| « Aucune matricule lisible » | Le message indique à quelle étape ça bloque (véhicules, matricule, lecture). Utiliser une photo où la plaque est nette et assez grande. |
| `pip install torch ... --index-url` échoue (typing-extensions, flit_core) | `pip install typing-extensions flit_core` depuis PyPI, puis relancer ; ou utiliser `--extra-index-url`. |
| `No module named 'detectron2'` | Cloner `detectron2/` à la racine du projet, ou `pip install --no-build-isolation -e detectron2`. |
| Analyse lente | Sur CPU, la détection de plaque prend ≈ 3 s par image. Utiliser un GPU, ou une vidéo plus courte. |
| `detectron2` sans `__version__` | Python lit le dossier local : tester depuis un autre répertoire. |

## 🔭 Limites et perspectives

**Limites**
- OCR évalué sur 200 plaques tirées du dataset (pouvant inclure des images d'entraînement).
- Format « ن ت » quasi absent des données (5 plaques sur 900).
- La lecture de plaque seule ne protège pas contre une photo de plaque présentée à la caméra.
- Les plaques sont des données personnelles : en usage réel, le consentement des résidents est nécessaire.

**Perspectives**
- Valider sur de nouvelles photos et mesurer l'exactitude de bout en bout ; mesurer l'effet de la finesse du cadre sur l'OCR.
- Enrichir les données (formats rares, nuit, flou, angle) et tester d'autres modèles de lecture (CRNN plus profond, TrOCR).
- Suivre chaque véhicule en vidéo pour lire sa matricule une seule fois ; utiliser MobileNetV3 pour le temps réel.
- Commander une vraie barrière (relais / Raspberry Pi) et ajouter une détection d'attaque par photo.

## 🙏 Crédits et licence

- Projet de départ : **AutoPlateTN** (dépôt d'origine à citer : **[À COMPLÉTER : lien du dépôt GitHub]**), adapté et étendu (interface de contrôle d'accès, vidéo, comparaisons de modèles).
- Données : [UA-DETRAC](https://detrac-db.rit.albany.edu/) (via Roboflow), [Tunisian Licensed Plates](https://datasetninja.com/tunisian-licensed-plates) (Achraf Khazri), [Zindi AI Hack Tunisia 2](https://zindi.africa/).
- Bibliothèques : [PyTorch](https://pytorch.org/), [torchvision](https://pytorch.org/vision/), [Detectron2](https://github.com/facebookresearch/detectron2), [OpenCV](https://opencv.org/), [Streamlit](https://streamlit.io/).

**Auteurs** : **[À COMPLÉTER : noms]**

**Licence** : **[À COMPLÉTER : vérifier la licence du projet d'origine avant de choisir la vôtre]**
