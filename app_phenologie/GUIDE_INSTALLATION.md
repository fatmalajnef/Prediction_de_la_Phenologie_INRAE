# Application de détection de phénologie — Guide complet A → Z

Cette application a 2 parties qui tournent en parallèle :
- **API FastAPI** (`api/main.py`) — héberge vos modèles ML et DL, fait les prédictions
- **Interface Streamlit** (`app.py`) — interface graphique que l'utilisateur voit et utilise

```
Utilisateur → Interface Streamlit → API FastAPI → Modèles (SVM, ResNet50, EfficientNet)
              (ce qu'on voit)        (le cerveau)    (ce qui prédit)
```

---

## Étape 0 — Pourquoi cette séparation ?

Vous pourriez tout mettre dans Streamlit directement, mais séparer API et interface est la bonne pratique car :
- Vous pouvez tester l'API seule (avec la doc auto `/docs`) avant de toucher à l'interface
- Si demain vous voulez une appli mobile ou un autre frontend, l'API reste la même
- C'est exactement la structure utilisée en entreprise — bon point pour votre rapport de stage

---

## Étape 1 — Exporter vos modèles

Ouvrez le notebook **`Export_Modeles_App.ipynb`** fourni séparément, et adaptez :
- Les noms de vos variables SVM (`svm_feuillaison`, `scaler`, etc.)
- Les chemins vers vos fichiers `.pth` déjà entraînés (`Results_2023/`, `Results_EfficientNet/`...)

Exécutez-le. Il crée un dossier `app_models/` contenant tout ce qu'il faut.

Copiez ensuite ce dossier `app_models/` à l'intérieur de `api/` :
```
app_phenologie/
├── api/
│   ├── main.py
│   ├── requirements.txt
│   └── app_models/        ← à copier ici depuis le notebook d'export
│       ├── config.json
│       ├── ml/
│       └── dl/
└── app.py
```

---

## Étape 2 — Installer les dépendances

Ouvrez un terminal. Créez un environnement virtuel dédié (recommandé pour ne pas mélanger avec vos autres projets) :

```bash
cd app_phenologie
python -m venv venv

# Windows
venv\Scripts\activate
# Mac/Linux
source venv/bin/activate
```

Installez les dépendances de l'API :
```bash
cd api
pip install -r requirements.txt
```

Installez les dépendances de l'interface (dans un second terminal, ou après) :
```bash
cd ..
pip install -r requirements.txt
```

---

## Étape 3 — Lancer l'API FastAPI

Dans un premier terminal :
```bash
cd app_phenologie/api
uvicorn main:app --reload --port 8000
```

Vous devriez voir dans la console :
```
Chargement des modèles depuis .../app_models sur cpu...
  ✓ Modèles ML chargés
  ✓ resnet50_feuillaison
  ✓ resnet50_floraison
  ✓ efficientnet_feuillaison
  ✓ efficientnet_floraison
Démarrage terminé.
```

**Vérification** : ouvrez votre navigateur sur **http://localhost:8000/docs** — vous devez voir une page de documentation interactive Swagger avec tous les endpoints. C'est FastAPI qui génère ça automatiquement, sans rien coder en plus. Vous pouvez même tester une prédiction directement depuis cette page avant de toucher à Streamlit.

---

## Étape 4 — Lancer l'interface Streamlit

Dans un **second terminal** (laissez le premier tourner) :
```bash
cd app_phenologie
streamlit run app.py
```

Votre navigateur s'ouvre automatiquement sur **http://localhost:8501** avec l'interface graphique.

---

## Étape 5 — Tester de bout en bout

1. Chargez une image patch `.tif` (prenez-en une de votre dossier `test/`)
2. Choisissez "Machine Learning" ou "Deep Learning"
3. Sélectionnez feuillaison ou floraison
4. Cliquez "Détecter le stade"
5. Le résultat avec les probabilités par classe doit apparaître

Si une erreur "Impossible de contacter l'API" apparaît, vérifiez que le terminal de l'étape 3 tourne toujours et n'a pas affiché d'erreur.

---

## Étape 6 — Comprendre le code pour pouvoir le modifier

### Dans `api/main.py`

- `charger_tous_les_modeles()` — s'exécute une seule fois au démarrage, charge tout en mémoire (RAM/GPU). C'est pour ça que les prédictions suivantes sont rapides : pas de rechargement à chaque requête.
- `calculer_indices_visuels()` et `calculer_texture()` — recalculent GCC/BCC/GLI/ExGR + LBP/GLCM depuis l'image brute, exactement comme dans vos notebooks de preprocessing.
- `/predict/ml` — endpoint pour le mode Machine Learning
- `/predict/dl` — endpoint pour le mode Deep Learning (gère ResNet50, EfficientNet, et EfficientNet+date)

### Dans `app.py`

- Tout est dans l'ordre visuel : upload image → choix méthode → choix options → bouton → résultat
- `requests.post(...)` est l'unique endroit qui parle à l'API — si vous changez l'URL de l'API (déploiement en ligne), c'est la seule ligne à modifier (`API_URL` en haut du fichier)

---

## Étape 7 — Aller plus loin (optionnel)

**Ajouter ViT** : suivez le même patron que `build_efficientnet()` dans `main.py`, ajoutez une entrée dans `dl_specs`.

**Déployer en ligne** (pour que d'autres y accèdent sans installer Python) :
- API : déployez sur [Render](https://render.com) (gratuit, supporte FastAPI nativement)
- Interface : déployez sur [Streamlit Community Cloud](https://streamlit.io/cloud) (gratuit, fait pour ça)
- Il faudra juste changer `API_URL` dans `app.py` pour pointer vers l'URL de votre API déployée au lieu de `localhost`

**Améliorer l'esthétique** : Streamlit a un thème configurable via un fichier `.streamlit/config.toml` :
```toml
[theme]
primaryColor = "#1D9E75"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F1F5F1"
textColor = "#262730"
```

---

## Récapitulatif des fichiers livrés

```
app_phenologie/
├── api/
│   ├── main.py              ← backend FastAPI complet
│   └── requirements.txt
├── app.py                    ← interface Streamlit complète
├── requirements.txt
└── GUIDE_INSTALLATION.md     ← ce fichier
```

Plus séparément : **`Export_Modeles_App.ipynb`** — à exécuter dans votre environnement d'entraînement pour générer le dossier `app_models/`.
