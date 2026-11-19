# 🏎️ `autonomous-car-lab` — 2D Autonomous Racing & 1v1 Duel Benchmark (Control, Vision & RL)

Plateforme modulaire en Python conçue pour développer, évaluer et comparer des algorithmes de **contrôle classique**, de **vision par ordinateur embarquée** et d'**apprentissage par renforcement (RL)** sur un simulateur de véhicule 2D **nerveux (avec gestion de la glisse / drift)**, doté d'un **mode course 1v1 (dépassement & collisions élastiques)** et **100% compatible Headless (Google Colab / serveurs sans serveur X)** comme en local.

---

## 📁 Arborescence du Projet

```text
autonomous-car-lab/
├── pyproject.toml                 # Configuration du package installable (`pip install -e .`)
├── requirements.txt               # Dépendances Python (NumPy, SciPy, OpenCV, Gymnasium, PyTorch, SB3, ONNX)
├── README.md                      # Documentation et guide de démarrage
├── notebooks/
│   └── colab_runner.ipynb         # Notebook clé-en-main pour Google Colab (GPU, ONNX, RL, Duel 1v1 MP4)
├── scripts/
│   ├── play_manual.py             # Validation interactive : conduite clavier vs pilote Stanley Aggressive
│   └── race_arena.py              # Arène de Course 1v1 : Duel temps réel (Humain vs IA ou IA vs IA)
└── src/
    ├── __init__.py
    ├── env/
    │   ├── __init__.py
    │   ├── physics.py             # Modèle bicyclette nerveux EECS 461+ avec dynamique de glisse / drift contrôlé
    │   ├── track.py               # Circuits F1/Rallye (hairpins, chicanes, difficulty, anti auto-intersection)
    │   ├── car_env.py             # Environnement Gymnasium (Solo 7D ou Duel 1v1 11D + rendu rival caméra 64x64)
    │   └── wrappers.py            # VisualPerturbationWrapper (occlusions + FIFO) & RandomShiftWrapper (DrQ-v2)
    ├── controllers/
    │   ├── __init__.py
    │   └── stanley.py             # Contrôleur Stanley ("Aggressive" : freinage tardif, relance & dépassement 1v1)
    ├── vision/
    │   ├── __init__.py
    │   ├── state_estimator.py     # CNN PyTorch (3,64,64) -> [lat_err, head_err, curv_1] + collecte Stanley
    │   └── export_onnx.py         # Export ONNX FP32, quantization dynamique INT8 et benchmark CPU (ms/frame)
    └── rl/
        ├── __init__.py
        └── train_rl.py            # Entraînement PPO / SAC (modes "state", "image", "image_drq", "--opponent")
```

---

## ⚙️ Caractéristiques Techniques

1. **Physique "Nerveuse" & Dynamique de Drift Contrôlé (`src/env/physics.py`) :**
   - Accélération franche ($a_{\max} = 14.0\text{ m/s}^2$), freinage mordant ($19.5\text{ m/s}^2$), vitesse de pointe élevée ($36.0\text{ m/s} \approx 130\text{ km/h}$) et direction ultra-réactive ($\delta_{\max} = 0.62\text{ rad}$).
   - **Gestion de la glisse (Survireur & Contre-braquage)** : lorsque l'accélération centripète approche ou dépasse la limite d'adhérence ($\mu g$) ou lors d'un freinage appuyé en appui (*trail-braking*), le train arrière développe un angle de dérive progressif récupérable par contre-braquage.
   - Expose `is_drifting: bool` et `slip_ratio: float` dans `VehicleState` avec dépôt de traces de gomme et fumée sur l'asphalte.
2. **Circuits F1 / Rallye Techniques sans Auto-Intersection (`src/env/track.py`) :**
   - Paramètre `difficulty` (`"easy"`, `"medium"`, `"hard"`, `"mixed"`) combinant de longues lignes droites rapides, des épingles serrées (*hairpins*) et des chicanes rapides.
   - Vérification matricielle stricte d'absence d'auto-intersection avec marge de sécurité inter-brins $\ge 2.35 \times \text{track\_width}$.
3. **Mode Course 1v1 & Dépassement (`src/env/car_env.py` & `scripts/race_arena.py`) :**
   - Option `enable_opponent: bool = False` (par défaut `False` pour une rétrocompatibilité 100%).
   - Lorsque `enable_opponent=True` :
     - Ajoute une voiture rivale (Bleu/Or) face à la voiture joueur (Rouge) avec **collisions élastiques légères 2D** (frottement/rebond roue-contre-roue sans blocage).
     - Enrichit le vecteur `"state"` avec `[opp_rel_x, opp_rel_y, opp_rel_vx, opp_rel_vy]` dans le repère local de la voiture (dimension 11 au lieu de 7).
     - Rend la voiture rivale et ses dérives visibles dans la caméra égocentrique `64x64`.
4. **Contrôleur Stanley "Aggressive" & Récompense Course (`src/controllers/stanley.py`) :**
   - Freinage tardif basé sur la courbure lointaine `curvature_ahead_3`, relance plein gaz dès la sortie de virage, contre-braquage stabilisateur sur `yaw_rate`, et **décalage latéral automatique de dépassement** lorsqu'un rival plus lent est détecté devant.

---

## 🚀 Installation & Commandes d'Exécution

### 1. Installation
```bash
python -m venv .venv
# Sur Windows (PowerShell) :
.venv\Scripts\Activate.ps1
# Sur Linux / macOS :
# source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

### 2. Lancer l'Arène de Course 1v1 (`scripts/race_arena.py`)
```bash
# Duel IA vs IA : Stanley Aggressive (Voiture 1 Rouge) vs Stanley Standard (Voiture 2 Bleue) sur circuit difficile
python scripts/race_arena.py --p1 stanley --p2 stanley_standard --difficulty hard

# Duel Pilote Humain (Clavier) contre Stanley Aggressive
python scripts/race_arena.py --p1 human --p2 stanley --difficulty medium

# Duel Modèle RL entraîné (.zip) contre Stanley Aggressive
python scripts/race_arena.py --p1 rl --p1-model checkpoints/rl/ppo_state_hard_1v1.zip --p2 stanley --difficulty hard

# Exécution Headless + Génération d'une vidéo MP4 du duel 1v1 (idéal sur serveur / Colab)
python scripts/race_arena.py --p1 stanley --p2 stanley_standard --difficulty hard --headless-steps 400 --record-mp4 videos/duel_1v1.mp4
```
- **Touches dans `race_arena.py`** :
  - `TAB` ou clic sur le bouton orange : Prendre/rendre le volant de la Voiture 1 (Humain $\leftrightarrow$ IA).
  - `R` ou clic sur le bouton vert : Générer un nouveau circuit à la volée.
  - `D` : Changer la difficulté du circuit (`easy` $\rightarrow$ `medium` $\rightarrow$ `hard` $\rightarrow$ `mixed`).

### 3. Validation Interactive Solo ou avec Rival (`scripts/play_manual.py`)
```bash
# Sur circuit technique 'hard' :
python scripts/play_manual.py --difficulty hard

# Avec une voiture rivale sur la piste :
python scripts/play_manual.py --difficulty hard --opponent
```

### 4. Entraîner un Agent RL (Solo ou Dépassement 1v1)
```bash
# Entraînement PPO sur circuit 'hard' en mode solo (vecteur state 7D) :
python -m src.rl.train_rl --algo ppo --mode state --difficulty hard --timesteps 50000

# Entraînement PPO au dépassement 1v1 (vecteur state 11D incluant le rival) :
python -m src.rl.train_rl --algo ppo --mode state --difficulty hard --opponent --timesteps 80000

# Entraînement End-to-End sur caméra 64x64 avec RandomShiftWrapper (DrQ-v2) :
python -m src.rl.train_rl --algo sac --mode image_drq --difficulty mixed --opponent --timesteps 100000
```

### 5. Vision Embarquée (CNN PyTorch + Export ONNX INT8)
```bash
python -m src.vision.state_estimator --samples 4000 --epochs 15
python -m src.vision.export_onnx --checkpoint checkpoints/state_estimator.pt --runs 500
```
