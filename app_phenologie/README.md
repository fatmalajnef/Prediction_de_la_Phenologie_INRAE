# Détection de phénologie des cerisiers — INRAE PIAF/LISC

Application de prédiction du stade phénologique (feuillaison / floraison) des cerisiers du verger DIVAE, à partir de patchs d'images issus des caméras fixes. Deux méthodes disponibles : **Machine Learning** (SVM sur indices visuels + texture) et **Deep Learning** (EfficientNet-B0).

L'application est composée de deux parties qui tournent en parallèle :

- une **API FastAPI** (`api/main.py`) qui charge les modèles et sert les prédictions,
- une **interface Streamlit** (`app.py`) qui permet de charger une image, définir le patch, et afficher le résultat.

---

## 1. Structure du projet

```
app_phenologie/
├── app.py                  ← Interface Streamlit
├── requirements.txt         ← Dépendances de l'interface
├── README.md
└── api/
    ├── main.py              ← API FastAPI
    ├── requirements.txt      ← Dépendances de l'API
    └── app_models/           ← Modèles entraînés (ne pas déplacer)
        ├── config.json
        ├── ml/               ← Pipelines SVM (.pkl) + listes de features (.json)
        └── dl/               ← Poids EfficientNet-B0 (.pth)
```

⚠️ Le dossier `app_models/` doit impérativement rester dans `api/`, à côté de `main.py` : c'est là que l'API va chercher les modèles au démarrage.

---

## 2. Installation

Ouvrir un terminal à la racine du projet (`app_phenologie/`).

**(Optionnel mais recommandé) Créer un environnement virtuel :**

```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac / Linux
```

**Installer les dépendances de l'API :**

```bash
cd api
pip install -r requirements.txt
cd ..
```

**Installer les dépendances de l'interface :**

```bash
pip install -r requirements.txt
```

**Dépendance supplémentaire pour le découpage de patch** (dessin du contour au clic) :

```bash
pip install streamlit-drawable-canvas
```

---

## 3. Lancer l'application

Il faut **deux terminaux ouverts en même temps**.

### Terminal 1 — API FastAPI

```bash
cd app_phenologie/api
uvicorn main:app --reload --port 8000
```

Au démarrage, la console affiche le chargement des modèles :

```
Chargement des modèles depuis .../app_models sur cpu...
  ✓ svm_feuill_avec_temp
  ✓ svm_flor_avec_temp
  ✓ efficientnet_feuill
  ✓ efficientnet_flor
  ...
Démarrage terminé.
```

Si des lignes affichent `✗ Manquant : ...`, le fichier modèle correspondant n'est pas présent dans `app_models/`.

Vérification que l'API tourne bien : ouvrir **http://localhost:8000/docs** dans un navigateur (documentation interactive Swagger).

### Terminal 2 — Interface Streamlit

```bash
cd app_phenologie
streamlit run app.py
```

L'application s'ouvre automatiquement dans le navigateur, en général à l'adresse **http://localhost:8501**.

⚠️ L'API doit être lancée **avant** Streamlit, sinon un message d'erreur de connexion apparaît lors du clic sur "Détecter".

---

## 4. Utilisation de l'interface

**Étape 1 — Image du patch**
Deux modes disponibles :
- *Patch déjà découpé* : charger directement une image déjà recadrée sur la zone d'intérêt.
- *Dessiner le patch sur l'image* : charger l'image complète, puis cliquer point par point pour dessiner le contour de la zone à analyser (double-clic pour fermer le contour).

**Étape 2 — Méthode d'analyse**
- *Machine Learning* : possibilité d'afficher en plus les indices visuels (GCC, BCC, GLI, ExGR) et les indices de texture (LBP, GLCM).
- *Deep Learning* : utilise EfficientNet-B0, avec ou sans date selon si la case "Je connais la date de la photo" est cochée.

Cocher *Je connais la date de la photo* si la date de prise de vue est connue : elle améliore la précision du modèle (features temporelles).

**Étape 3 — Phénophase à détecter**
Choisir *feuillaison* ou *floraison*.

**Détection**
Cliquer sur *🔍 Détecter le stade*. Le résultat affiche :
- le stade prédit et sa confiance,
- les probabilités pour chaque stade possible,
- (optionnel) les indices visuels et de texture si sélectionnés.

---

## 5. Problèmes fréquents

| Symptôme | Cause probable | Solution |
|---|---|---|
| `Impossible de contacter l'API` | L'API n'est pas lancée ou tourne sur un autre port | Vérifier le Terminal 1, relancer `uvicorn main:app --reload --port 8000` |
| `Le module streamlit-drawable-canvas n'est pas installé` | Package absent de l'environnement actif | `pip install streamlit-drawable-canvas`, puis relancer Streamlit (pas juste rafraîchir la page) |
| `Modèle ML/DL non chargé` (503) | Fichier `.pkl` ou `.pth` manquant dans `app_models/` | Vérifier la présence des fichiers dans `api/app_models/ml/` et `api/app_models/dl/` |
| Erreur au démarrage de l'API | `app_models/` introuvable | Vérifier que `app_models/` est bien dans le même dossier que `main.py` |

---

## 6. Notes

Application développée dans le cadre du stage de fin d'études (M2 ENET'COM Sfax) au sein de l'unité INRAE PIAF, réseau DIVAE. Usage indicatif à des fins de recherche : ne remplace pas une observation terrain.
