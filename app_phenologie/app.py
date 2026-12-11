"""
Interface Streamlit — Détection de phénologie des cerisiers
INRAE PIAF/LISC — verger DIVAE Toulenne

Lancement :
    streamlit run app.py

Nécessite que l'API FastAPI tourne en parallèle :
    uvicorn main:app --reload --port 8000

Dépendance supplémentaire pour le découpage de patch :
    pip install streamlit-drawable-canvas
"""

import io
from datetime import date

import requests
import streamlit as st
from PIL import Image, ImageDraw

try:
    from streamlit_drawable_canvas import st_canvas
    CANVAS_DISPONIBLE = True
except ImportError:
    CANVAS_DISPONIBLE = False

# ── Configuration générale ───────────────────────────────────────
API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="Prédiction de la phénologie des arbres fruitiers — INRAE PIAF",
    layout="centered",
)

NOMS_STADES = {
    "0": "Avant feuillaison", "B7": "Débourement",
    "B11": "10% des feuilles", "B15": "Pointe verte",
    "1": "Avant floraison", "B61": "Début floraison",
    "B65": "Pleine floraison", "B69": "Fin floraison",
}

# ── Identité visuelle INRAE / PIAF ───────────────────────────────
INRAE_GREEN       = "#2E7D32"
INRAE_GREEN_LIGHT = "#43A047"
INRAE_GREEN_MID   = "#A5D6A7"
PIAF_BROWN        = "#5D4037"
PIAF_BROWN_PALE   = "#EFEBE9"
CHERRY_PINK       = "#C2185B"

st.markdown(f"""
<style>
    .stApp {{ background-color: #FAFAFA; }}

    .app-header {{
        background: {INRAE_GREEN};
        border-radius: 16px;
        padding: 20px 24px;
        display: flex;
        align-items: center;
        gap: 16px;
        margin-bottom: 18px;
    }}
    .app-header h1 {{
        color: white; font-size: 19px; font-weight: 700; margin: 0;
    }}
    .app-header p {{
        color: rgba(255,255,255,0.78); font-size: 12.5px; margin: 2px 0 0 0;
    }}
    .header-badges {{ display: flex; gap: 6px; margin-top: 8px; flex-wrap: wrap; }}
    .badge {{
        background: rgba(255,255,255,0.18); color: white; font-size: 10.5px;
        padding: 3px 9px; border-radius: 20px;
    }}

    .section-card {{
        background: white;
        border: 1px solid #EEEEEE;
        border-radius: 16px;
        padding: 18px 20px;
        margin-bottom: 14px;
    }}
    .section-title {{
        display: flex; align-items: center; gap: 8px;
        font-size: 14px; font-weight: 600; color: #212121; margin-bottom: 12px;
    }}
    .step-num {{
        width: 22px; height: 22px; border-radius: 50%;
        background: {INRAE_GREEN}; color: white;
        display: inline-flex; align-items: center; justify-content: center;
        font-size: 11px; font-weight: 700;
    }}

    .stButton button {{
        border-radius: 8px;
        font-weight: 600;
    }}
    .stButton button[kind="primary"] {{
        background-color: {INRAE_GREEN};
        border-color: {INRAE_GREEN};
    }}
    .stButton button[kind="primary"]:hover {{
        background-color: {INRAE_GREEN_LIGHT};
        border-color: {INRAE_GREEN_LIGHT};
    }}

    div[role="radiogroup"] {{ gap: 6px; }}

    .resultat-header {{
        background: {INRAE_GREEN};
        border-radius: 12px 12px 0 0;
        padding: 14px 20px;
        display: flex; align-items: center; gap: 12px;
        margin-top: 1rem;
    }}
    .resultat-header h3 {{ color: white; margin: 0; font-size: 16px; }}
    .resultat-header p {{ color: rgba(255,255,255,0.8); margin: 0; font-size: 11.5px; }}
    .resultat-body {{
        background: white;
        border: 2px solid {INRAE_GREEN_MID};
        border-top: none;
        border-radius: 0 0 12px 12px;
        padding: 18px 20px;
    }}
    .model-tag {{
        display: inline-flex; align-items: center; gap: 4px;
        background: {PIAF_BROWN_PALE}; color: {PIAF_BROWN};
        font-size: 11px; padding: 3px 10px; border-radius: 20px; margin-bottom: 12px;
    }}

    .app-footer {{
        text-align: center; font-size: 11px; color: #757575;
        padding: 16px 0 4px;
    }}
</style>
""", unsafe_allow_html=True)

# ── En-tête ───────────────────────────────────────────────────────
st.markdown(f"""
<div class="app-header">
    <div>
        <h1> Détection de phénologie — Arbres fruitiers</h1>
        <p>INRAE PIAF/LISC </p>
        <div class="header-badges">
            <span class="badge">Réseaux DIVAE </span>
            <span class="badge">Feuillaison · Floraison</span>
            <span class="badge">ML + DL</span>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Étape 1 : image (upload direct OU découpage) ──────────────────
st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.markdown('<div class="section-title"><span class="step-num">1</span>Image du patch</div>', unsafe_allow_html=True)

mode_image = st.radio(
    "Mode de chargement de l'image",
    options=["Patch déjà découpé", "Dessiner le patch sur l'image"],
    horizontal=True,
    label_visibility="collapsed",
)

image_finale = None
nom_fichier_final = "patch.png"

if mode_image == "Patch déjà découpé":
    fichier = st.file_uploader(
        "Glissez une image ou cliquez pour parcourir",
        type=["tif", "tiff", "png", "jpg", "jpeg"],
    )
    if fichier is not None:
        image_finale = Image.open(fichier).convert("RGB")
        nom_fichier_final = fichier.name
        st.image(image_finale, caption="Patch chargé", width=220)

else:
    if not CANVAS_DISPONIBLE:
        st.error(
            "Le module `streamlit-drawable-canvas` n'est pas installé. "
            "Lancez `pip install streamlit-drawable-canvas` puis relancez l'application."
        )
    else:
        fichier = st.file_uploader(
            "Chargez l'image complète, puis placez les points du contour du patch",
            type=["tif", "tiff", "png", "jpg", "jpeg"],
        )
        if fichier is not None:
            image_complete = Image.open(fichier).convert("RGB")
            st.caption(
                "🖱️ Cliquez pour placer chaque point du contour de la zone qui vous intéresse, "
                "puis double-cliquez pour fermer le polygone."
            )

            # Redimensionnement pour l'affichage (le canvas travaille en coordonnées écran)
            LARGEUR_MAX_AFFICHAGE = 700
            ratio = min(1.0, LARGEUR_MAX_AFFICHAGE / image_complete.width)
            largeur_aff = int(image_complete.width * ratio)
            hauteur_aff = int(image_complete.height * ratio)
            image_affichage = image_complete.resize((largeur_aff, hauteur_aff))

            canvas_result = st_canvas(
                fill_color="rgba(194, 24, 91, 0.2)",
                stroke_width=2,
                stroke_color=CHERRY_PINK,
                background_image=image_affichage,
                drawing_mode="polygon",
                height=hauteur_aff,
                width=largeur_aff,
                key="canvas_patch",
            )

            if canvas_result.json_data is not None and canvas_result.json_data["objects"]:
                dernier_objet = canvas_result.json_data["objects"][-1]

                # Le polygone fermé est renvoyé comme un objet "path" (commandes fabric.js)
                if dernier_objet["type"] == "path":
                    points_affichage = [
                        (seg[1], seg[2])
                        for seg in dernier_objet["path"]
                        if len(seg) >= 3
                    ]
                    # Repasser en coordonnées de l'image originale
                    points = [(x / ratio, y / ratio) for x, y in points_affichage]

                    if len(points) >= 3:
                        # Masque binaire de la forme dessinée
                        masque = Image.new("L", image_complete.size, 0)
                        ImageDraw.Draw(masque).polygon(points, fill=255)

                        xs = [p[0] for p in points]
                        ys = [p[1] for p in points]
                        gauche, droite = int(min(xs)), int(max(xs))
                        haut, bas = int(min(ys)), int(max(ys))

                        # Applique le masque puis recadre sur le rectangle englobant
                        image_rgba = image_complete.convert("RGBA")
                        image_rgba.putalpha(masque)
                        patch_rogne = image_rgba.crop((gauche, haut, droite, bas))

                        # Fond blanc à la place des zones hors polygone (transparentes)
                        image_finale = Image.new("RGB", patch_rogne.size, (255, 255, 255))
                        image_finale.paste(patch_rogne, mask=patch_rogne.split()[3])

                        nom_fichier_final = "patch_polygone.png"
                        w, h = image_finale.size
                        st.success(f"Patch défini avec {len(points)} points — {w} × {h} px")
                        st.image(image_finale, caption="Aperçu du patch découpé (zone précisée)", width=200)
                    else:
                        st.info("Continuez à placer des points, puis double-cliquez pour fermer le contour.")

st.markdown('</div>', unsafe_allow_html=True)

# ── Étape 2 : méthode + date ───────────────────────────────────────
st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.markdown('<div class="section-title"><span class="step-num">2</span>Méthode d\'analyse</div>', unsafe_allow_html=True)

methode = st.radio(
    "Méthode",
    options=["Machine Learning", "Deep Learning"],
    horizontal=True,
    label_visibility="collapsed",
)

connait_date = st.checkbox("📅 Je connais la date de la photo")
date_photo = None
if connait_date:
    date_photo = st.date_input("Date de la photo", value=date.today())

afficher_indices = False
afficher_texture = False
if methode == "Machine Learning":
    st.markdown("**Options d'affichage supplémentaires :**")
    col_opt1, col_opt2 = st.columns(2)
    with col_opt1:
        afficher_indices = st.checkbox("Indices visuels (GCC, BCC, GLI, ExGR)", value=False)
    with col_opt2:
        afficher_texture = st.checkbox("Indices de texture (LBP + GLCM)", value=False)
else:
    st.caption("ℹ️ Architecture utilisée : EfficientNet-B0 (avec ou sans date)")

st.markdown('</div>', unsafe_allow_html=True)

# ── Étape 3 : phénophase ───────────────────────────────────────────
st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.markdown('<div class="section-title"><span class="step-num">3</span>Phénophase à détecter</div>', unsafe_allow_html=True)
phenophase = st.radio(
    "Phénophase",
    options=["feuillaison", "floraison"],
    horizontal=True,
    label_visibility="collapsed",
)
st.markdown('</div>', unsafe_allow_html=True)

# ── Bouton de détection ─────────────────────────────────────────────
detecter = st.button("🔍 Détecter le stade", type="primary", use_container_width=True)

# ── Appel API et affichage du résultat ──────────────────────────────
if detecter:
    if image_finale is None:
        st.error("Merci de charger une image (et de définir le patch) avant de lancer la détection.")
    else:
        with st.spinner("Analyse en cours..."):
            try:
                buffer = io.BytesIO()
                image_finale.save(buffer, format="PNG")
                buffer.seek(0)
                files = {"fichier": (nom_fichier_final, buffer.read(), "image/png")}

                if methode == "Machine Learning":
                    params = {
                        "phenophase": phenophase,
                        "avec_date": connait_date,
                        "afficher_indices": afficher_indices,
                        "afficher_texture": afficher_texture,
                    }
                    if connait_date and date_photo is not None:
                        params["date_photo"] = date_photo.isoformat()
                    reponse = requests.post(
                        f"{API_URL}/predict/ml",
                        files=files,
                        params=params,
                        timeout=30,
                    )
                else:
                    params = {"phenophase": phenophase}
                    if connait_date and date_photo is not None:
                        params["date_photo"] = date_photo.isoformat()
                    reponse = requests.post(
                        f"{API_URL}/predict/dl",
                        files=files,
                        params=params,
                        timeout=30,
                    )

                if reponse.status_code != 200:
                    st.error(f"Erreur API : {reponse.json().get('detail', reponse.text)}")
                else:
                    data = reponse.json()

                    stade       = data["prediction"]["stade"]
                    nom_complet = data["prediction"]["nom_complet"]
                    confiance   = data["prediction"]["confiance"]

                    st.markdown(f"""
                    <div class="resultat-header">
                        <div style="font-size:32px">🌱</div>
                        <div>
                            <h3>{stade} — {nom_complet}</h3>
                            <p>Modèle utilisé : {data['modele']} ({data['methode']})</p>
                        </div>
                    </div>
                    <div class="resultat-body">
                    """, unsafe_allow_html=True)

                    st.progress(confiance, text=f"Confiance : {confiance*100:.1f}%")

                    st.markdown("**Probabilités par stade :**")
                    for cls, proba in sorted(
                        data["probabilites"].items(), key=lambda x: -x[1]
                    ):
                        nom_cls = NOMS_STADES.get(cls, cls)
                        st.progress(proba, text=f"{cls} ({nom_cls}) — {proba*100:.1f}%")

                    if data.get("indices_visuels"):
                        with st.expander("📊 Indices visuels (GCC, BCC, GLI, ExGR)"):
                            cols = st.columns(2)
                            for i, (nom, val) in enumerate(data["indices_visuels"].items()):
                                cols[i % 2].metric(nom, f"{val:.4f}")

                    if data.get("indices_texture"):
                        with st.expander("🔬 Indices de texture (LBP + GLCM)"):
                            st.json(data["indices_texture"])

                    st.markdown('</div>', unsafe_allow_html=True)

            except requests.exceptions.ConnectionError:
                st.error(
                    "Impossible de contacter l'API. "
                    "Vérifiez qu'elle tourne bien : `uvicorn main:app --port 8000`"
                )

# ── Pied de page ─────────────────────────────────────────────────────
st.markdown(
    '<div class="app-footer">INRAE · Unité PIAF · Stage M2 ENET\'COM Sfax · '
    'Usage indicatif, ne remplace pas une observation terrain.</div>',
    unsafe_allow_html=True,
)
