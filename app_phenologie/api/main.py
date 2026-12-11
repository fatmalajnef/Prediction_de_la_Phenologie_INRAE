"""
API FastAPI — Détection de phénologie des cerisiers
Charge tous les modèles UNE FOIS au démarrage, puis sert les prédictions.

Lancement :
    uvicorn main:app --reload --port 8000

Documentation interactive automatique :
    http://localhost:8000/docs
"""

import io
import json
from pathlib import Path
from datetime import date

import numpy as np
import joblib
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops

from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, Literal

# ── Configuration ───────────────────────────────────────────────────
MODELS_DIR = Path(__file__).parent / "app_models"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

with open(MODELS_DIR / "config.json", encoding="utf-8") as f:
    CONFIG = json.load(f)

CLASSES_FEUILL = CONFIG["classes_feuillaison"]
CLASSES_FLOR   = CONFIG["classes_floraison"]
NOMS_STADES    = CONFIG["noms_stades"]
IMG_W = CONFIG["img_size_cnn"]["w"]
IMG_H = CONFIG["img_size_cnn"]["h"]


# ════════════════════════════════════════════════════════════════════
# CHARGEMENT DES MODÈLES — une seule fois au démarrage du serveur
# ════════════════════════════════════════════════════════════════════

app = FastAPI(title="API Phénologie Cerisiers", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # en production, restreindre à l'URL de Streamlit
    allow_methods=["*"],
    allow_headers=["*"],
)

MODELES = {}  # dictionnaire global qui contiendra tous les modèles chargés


def build_efficientnet(num_classes: int) -> nn.Module:
    """EfficientNetB0 avec entrée 4 canaux (RGB + masque), sans injection de date."""
    model = models.efficientnet_b0(weights=None)
    old_conv = model.features[0][0]
    new_conv = nn.Conv2d(
        4, old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=False,
    )
    model.features[0][0] = new_conv
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    return model


class EfficientNetDateInject(nn.Module):
    """EfficientNetB0 avec date (doy_norm + month_norm) injectée au classifieur."""
    def __init__(self, num_classes: int):
        super().__init__()
        base = models.efficientnet_b0(weights=None)
        old_conv = base.features[0][0]
        new_conv = nn.Conv2d(
            4, old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False,
        )
        base.features[0][0] = new_conv
        self.features    = base.features
        self.avgpool     = base.avgpool
        n_features       = base.classifier[1].in_features
        self.dropout     = nn.Dropout(p=0.3)
        # +2 pour doy_norm et month_norm
        self.classifier  = nn.Linear(n_features + 2, num_classes)

    def forward(self, img: torch.Tensor, date_feat: torch.Tensor) -> torch.Tensor:
        x = self.features(img)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = torch.cat([x, date_feat], dim=1)
        return self.classifier(x)


@app.on_event("startup")
def charger_tous_les_modeles():
    """Charge tous les modèles disponibles en mémoire au démarrage."""
    print(f"Chargement des modèles depuis {MODELS_DIR} sur {DEVICE}...")

    # ── Machine Learning ─────────────────────────────────────────────
    # Les pipelines sklearn intègrent déjà leur StandardScaler :
    # pas de scaler séparé à charger.
    # On expose deux variantes : avec/sans features temporelles (doy + month).
    ml_specs = [
        # clé interne            fichier .pkl
        # Feuillaison → full ; Floraison → tuned (choix validé expérimentalement)
        ("svm_feuill_avec_temp", "svm_feuill_full_avec_temp.pkl"),
        ("svm_flor_avec_temp",   "svm_flor_tuned_avec_temp.pkl"),
        ("svm_feuill_sans_temp", "svm_feuill_full_sans_temp.pkl"),
        ("svm_flor_sans_temp",   "svm_flor_tuned_sans_temp.pkl"),
    ]
    for cle, fichier in ml_specs:
        chemin = MODELS_DIR / "ml" / fichier
        if chemin.exists():
            MODELES[cle] = joblib.load(chemin)
            print(f"  ✓ {cle}")
        else:
            print(f"  ✗ Manquant : {fichier}")

    # Listes de features (ordre critique pour la reconstruction du vecteur)
    for variante in ("avec_temp", "sans_temp"):
        chemin_json = MODELS_DIR / "ml" / f"features_list_{variante}.json"
        if chemin_json.exists():
            with open(chemin_json) as f:
                feat = json.load(f)
            # feat["all"] contient toutes les features dans l'ordre d'entraînement
            MODELES[f"features_order_{variante}"] = feat["all"]
            print(f"  ✓ features_order_{variante}  ({len(feat['all'])} features)")
        else:
            print(f"  ✗ Manquant : features_list_{variante}.json")

    # ── Deep Learning ────────────────────────────────────────────────
    # EfficientNetB0 sans injection de date
    dl_specs = [
        ("efficientnet_feuill", build_efficientnet, CLASSES_FEUILL, "efficientnet_feuill.pth"),
        ("efficientnet_flor",   build_efficientnet, CLASSES_FLOR,   "efficientnet_flor.pth"),
    ]
    for cle, builder, classes, fichier in dl_specs:
        chemin = MODELS_DIR / "dl" / fichier
        if chemin.exists():
            m = builder(len(classes))
            m.load_state_dict(torch.load(chemin, map_location=DEVICE))
            MODELES[cle] = m.to(DEVICE).eval()
            print(f"  ✓ {cle}")
        else:
            print(f"  ✗ Manquant : {fichier}")

    # EfficientNetB0 avec injection de date
    date_specs = [
        ("efficientnet_date_feuill", CLASSES_FEUILL, "efficientnet_date_feuill.pth"),
        ("efficientnet_date_flor",   CLASSES_FLOR,   "efficientnet_date_flor.pth"),
    ]
    for cle, classes, fichier in date_specs:
        chemin = MODELS_DIR / "dl" / fichier
        if chemin.exists():
            m = EfficientNetDateInject(len(classes))
            m.load_state_dict(torch.load(chemin, map_location=DEVICE))
            MODELES[cle] = m.to(DEVICE).eval()
            print(f"  ✓ {cle}")
        else:
            print(f"  ✗ Manquant : {fichier}")

    print("Démarrage terminé.\n")


# ════════════════════════════════════════════════════════════════════
# PREPROCESSING — fonctions partagées
# ════════════════════════════════════════════════════════════════════

NORMALIZE_IMAGENET = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225],
)


def charger_image(fichier_bytes: bytes) -> Image.Image:
    try:
        return Image.open(io.BytesIO(fichier_bytes)).convert("RGB")
    except Exception:
        raise HTTPException(400, "Image illisible. Formats acceptés : .tif, .png, .jpg")


def image_vers_tensor_4ch(img: Image.Image) -> torch.Tensor:
    """Image PIL → tensor (4, H, W) : RGB normalisé ImageNet + masque fond noir."""
    img_resized = img.resize((IMG_W, IMG_H), resample=Image.NEAREST)
    arr = np.array(img_resized).astype(np.float32)
    mask = (arr.sum(axis=2) > 15).astype(np.float32)
    rgb_t  = NORMALIZE_IMAGENET(torch.from_numpy(arr / 255.0).permute(2, 0, 1))
    mask_t = torch.from_numpy(mask).unsqueeze(0)
    return torch.cat([rgb_t, mask_t], dim=0)


def calculer_indices_visuels(img: Image.Image) -> dict:
    """Calcule GCC, BCC, GLI, ExGR sur les pixels non-noirs (fond filtré)."""
    arr = np.array(img.resize((IMG_W, IMG_H))).astype(np.float64)
    R, G, B = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    mask = (R + G + B) > 15
    if mask.sum() == 0:
        return {"GCC": 0.0, "BCC": 0.0, "GLI": 0.0, "ExGR": 0.0}

    Rm, Gm, Bm = R[mask], G[mask], B[mask]
    somme = Rm + Gm + Bm + 1e-6
    return {
        "GCC" : float(np.mean(Gm / somme)),
        "BCC" : float(np.mean(Bm / somme)),
        "GLI" : float(np.mean((2 * Gm - Rm - Bm) / (2 * Gm + Rm + Bm + 1e-6))),
        "ExGR": float(np.mean(1.4 * Rm - Gm)),
    }


def calculer_texture(img: Image.Image) -> dict:
    """
    Calcule LBP (26 bins, P=24 R=3 uniform) + GLCM multicanal (R, G, B)
    conformément au notebook SVM : 26 bins LBP + 5 props × 3 canaux = 41 features.
    """
    arr_rgb = np.array(img.resize((IMG_W, IMG_H)).convert("RGB"))

    # ── LBP sur le canal gris ────────────────────────────────────
    gray = np.mean(arr_rgb, axis=2).astype(np.uint8)
    lbp  = local_binary_pattern(gray, P=24, R=3, method="uniform")
    n_bins = 24 + 2  # = 26
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True)
    lbp_features = {f"lbp_{i}": float(v) for i, v in enumerate(hist)}

    # ── GLCM multicanal (R, G, B) — 5 props × 3 = 15 features ──
    props = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]
    canal_labels = ["R", "G", "B"]
    glcm_features = {}
    for c_idx, c_label in enumerate(canal_labels):
        canal = arr_rgb[:, :, c_idx]
        mask  = canal > 0
        if mask.sum() < 100:
            for p in props:
                glcm_features[f"glcm_{c_label}_{p}"] = 0.0
            continue
        img_q = (canal // 4).astype(np.uint8)
        glcm  = graycomatrix(
            img_q, distances=[1, 3], angles=[0, np.pi / 4, np.pi / 2],
            levels=64, symmetric=True, normed=True,
        )
        for p in props:
            glcm_features[f"glcm_{c_label}_{p}"] = float(graycoprops(glcm, p).mean())

    return {**lbp_features, **glcm_features}


def calculer_doy_month(date_str: str) -> tuple[float, float]:
    """Convertit une date YYYY-MM-DD en (doy_norm, month_norm) ∈ [0, 1]."""
    d = date.fromisoformat(date_str)
    return d.timetuple().tm_yday / 365.0, d.month / 12.0


# ════════════════════════════════════════════════════════════════════
# ENDPOINTS
# ════════════════════════════════════════════════════════════════════

class PredictionStade(BaseModel):
    stade: str
    nom_complet: str
    confiance: float


class ReponsePrediction(BaseModel):
    methode: str
    modele: str
    phenophase: str
    prediction: PredictionStade
    probabilites: dict[str, float]
    indices_visuels: Optional[dict] = None
    indices_texture: Optional[dict] = None


@app.get("/")
def racine():
    return {"status": "ok", "message": "API Phénologie Cerisiers active"}


@app.get("/modeles_disponibles")
def modeles_disponibles():
    """Liste les modèles effectivement chargés en mémoire."""
    return {"modeles": list(MODELES.keys())}


@app.post("/predict/ml", response_model=ReponsePrediction)
async def predict_ml(
    fichier: UploadFile = File(...),
    phenophase: Literal["feuillaison", "floraison"] = Query(...),
    avec_date: bool = Query(
        True,
        description="True = utilise les features temporelles doy + month. "
                    "False = modèle sans features temporelles.",
    ),
    date_photo: Optional[str] = Query(
        None,
        description="Requis si avec_date=True. Format YYYY-MM-DD.",
    ),
    afficher_indices: bool = Query(
        False,
        description="True = renvoie les indices visuels (GCC, BCC, GLI, ExGR) dans la réponse.",
    ),
    afficher_texture: bool = Query(
        False,
        description="True = renvoie les features de texture (LBP, GLCM) dans la réponse.",
    ),
):
    """
    Prédiction Machine Learning (SVM pipeline sklearn).

    Le pipeline intègre le StandardScaler : aucun pré-traitement manuel requis.
    Les features (indices visuels + texture LBP/GLCM) sont calculées à la volée
    depuis l'image uploadée.
    """
    variante = "avec_temp" if avec_date else "sans_temp"
    cible    = "feuill" if phenophase == "feuillaison" else "flor"
    cle_modele  = f"svm_{cible}_{variante}"
    cle_features = f"features_order_{variante}"

    if cle_modele not in MODELES:
        raise HTTPException(503, f"Modèle ML non chargé : {cle_modele}")
    if cle_features not in MODELES:
        raise HTTPException(503, f"Liste de features non chargée : {cle_features}")
    if avec_date and date_photo is None:
        raise HTTPException(400, "date_photo est requis quand avec_date=True (format YYYY-MM-DD)")

    img_bytes = await fichier.read()
    img       = charger_image(img_bytes)

    indices = calculer_indices_visuels(img)
    texture = calculer_texture(img)

    # Features temporelles
    if avec_date:
        doy_norm, month_norm = calculer_doy_month(date_photo)
        date_features = {"doy": doy_norm * 365.0, "month": float(date.fromisoformat(date_photo).month)}
    else:
        date_features = {}

    toutes_features = {**indices, **texture, **date_features}

    # Reconstruction du vecteur dans l'ordre exact de l'entraînement
    ordre = MODELES[cle_features]
    try:
        vecteur = np.array([[toutes_features[f] for f in ordre]])
    except KeyError as e:
        raise HTTPException(500, f"Feature manquante lors de la reconstruction du vecteur : {e}")

    # predict_proba sur le pipeline complet (scaler inclus)
    pipeline = MODELES[cle_modele]
    classes  = CLASSES_FEUILL if phenophase == "feuillaison" else CLASSES_FLOR
    proba    = pipeline.predict_proba(vecteur)[0]

    # Réordonner les probas selon l'ordre des classes du pipeline
    classes_pipeline = pipeline.classes_
    proba_dict = {c: float(p) for c, p in zip(classes_pipeline, proba)}
    proba_ordered = np.array([proba_dict.get(c, 0.0) for c in classes])
    idx_predit   = int(np.argmax(proba_ordered))
    stade_predit = classes[idx_predit]

    return ReponsePrediction(
        methode="machine_learning",
        modele=f"SVM {'avec' if avec_date else 'sans'} features temporelles",
        phenophase=phenophase,
        prediction=PredictionStade(
            stade=stade_predit,
            nom_complet=NOMS_STADES.get(stade_predit, stade_predit),
            confiance=float(proba_ordered[idx_predit]),
        ),
        probabilites=proba_dict,
        indices_visuels=indices if afficher_indices else None,
        indices_texture=texture if afficher_texture else None,
    )


@app.post("/predict/dl", response_model=ReponsePrediction)
async def predict_dl(
    fichier: UploadFile = File(...),
    phenophase: Literal["feuillaison", "floraison"] = Query(...),
    date_photo: Optional[str] = Query(
        None,
        description="Format YYYY-MM-DD. Si fourni, utilise EfficientNetB0 avec injection de date (meilleur modèle DL).",
    ),
):
    """
    Prédiction Deep Learning (EfficientNetB0, entrée 4 canaux RGB + masque).

    - Sans date → EfficientNetB0 standard
    - Avec date → EfficientNetB0 + injection de (doy_norm, month_norm) au classifieur
    """
    img_bytes  = await fichier.read()
    img        = charger_image(img_bytes)
    img_tensor = image_vers_tensor_4ch(img).unsqueeze(0).to(DEVICE)
    classes    = CLASSES_FEUILL if phenophase == "feuillaison" else CLASSES_FLOR
    cible      = "feuill" if phenophase == "feuillaison" else "flor"

    if date_photo is not None:
        # Modèle avec injection de date (recommandé)
        cle_modele = f"efficientnet_date_{cible}"
        if cle_modele not in MODELES:
            raise HTTPException(503, f"Modèle DL avec date non chargé : {cle_modele}")
        doy_norm, month_norm = calculer_doy_month(date_photo)
        date_feat = torch.tensor([[doy_norm, month_norm]], dtype=torch.float32).to(DEVICE)
        with torch.no_grad():
            logits = MODELES[cle_modele](img_tensor, date_feat)
        nom_modele_affiche = "EfficientNet-B0 + date"
    else:
        # Modèle sans date
        cle_modele = f"efficientnet_{cible}"
        if cle_modele not in MODELES:
            raise HTTPException(503, f"Modèle DL non chargé : {cle_modele}")
        with torch.no_grad():
            logits = MODELES[cle_modele](img_tensor)
        nom_modele_affiche = "EfficientNet-B0"

    proba        = torch.softmax(logits, dim=1).cpu().numpy()[0]
    idx_predit   = int(np.argmax(proba))
    stade_predit = classes[idx_predit]

    return ReponsePrediction(
        methode="deep_learning",
        modele=nom_modele_affiche,
        phenophase=phenophase,
        prediction=PredictionStade(
            stade=stade_predit,
            nom_complet=NOMS_STADES.get(stade_predit, stade_predit),
            confiance=float(proba[idx_predit]),
        ),
        probabilites={c: float(p) for c, p in zip(classes, proba)},
    )
