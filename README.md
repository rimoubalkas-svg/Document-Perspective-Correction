# SmartDoc AI — Scanner intelligent de documents

**Rim Oubalkas et Ikram Oubalkas · EMSI · 2026/2027**

Le projet 11 réunit Vision par Ordinateur et Développement d’Applications Intelligentes. Une même photo alimente le redressement OpenCV et l’analyse de qualité. Aucun service distant ne reçoit le document.

## Démarrage sous PowerShell

```powershell
Set-Location D:\Document-Perspective-Correction
# Uniquement si .venv manque
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Dans un second terminal ouvert à la racine pour utiliser l’API facultative

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Ouvrir [le scanner](http://localhost:8501) ou [la documentation OpenAPI](http://127.0.0.1:8000/docs). Streamlit et FastAPI appellent directement les mêmes fonctions de src/services.py et src/quality_model.py. Le scanner fonctionne sans serveur API ni modèle. Les modules historiques de prétraitement, détection et perspective restent indépendants. Le rendu par défaut est en niveaux de gris. Vérifier le tracé avant export, surtout si la zone couvre moins de 20 % de la photo, touche le bord ou repose sur une estimation de Hough. Le seuillage affiché à titre pédagogique peut être calculé après une détection réussie par contours.

## Contrat HTTP local

GET /health vérifie le service. GET /model-info indique la disponibilité du modèle, les variables et les classes. Les deux POST reçoivent les **octets bruts** JPEG ou PNG avec le Content-Type correspondant. Limites de 10 Mio, 32 à 6 000 pixels par côté et 16 mégapixels. Une image vide, illisible ou impossible à redresser produit une erreur 422, une taille excessive 413 et un type incompatible 415.

```powershell
# Le fichier historique document.jpg contient en réalité un PNG.
Invoke-RestMethod http://127.0.0.1:8000/predict-quality -Method Post -InFile data/raw/document.jpg -ContentType image/png
Invoke-WebRequest 'http://127.0.0.1:8000/scan?page=a4_portrait&mode=gray' -Method Post -InFile data/raw/document.jpg -ContentType image/png -OutFile "$env:TEMP\smartdoc-$([guid]::NewGuid()).png"
```

- /predict-quality renvoie features, prediction (null si indisponible), status, recommendations et latency_ms incluant mesures et chargement éventuel. Les conseils de src/recommendations.py utilisent des seuils indicatifs indépendants du classifieur. Aucune probabilité calibrée. Le cadrage est évalué pendant la numérisation.
- /scan accepte page parmi a4_portrait et auto, mode parmi gray, bw et color. Réponse image/png avec X-Processing-Ms et X-Corners-Uncertain. Les durées excluent le transfert et le décodage initial.

## SmartDoc 2015 Challenge 1 · version 2.0.0

Le dossier externe `D:\DSmartDoc-Dataset\frames` reste en lecture seule. Les cinq dossiers background01 à background05 comptent respectivement 6 180, 6 011, 5 952, 4 169 et 2 577 JPEG, soit 24 889 images (1 292 426 153 octets), 150 séquences et 30 documents A4. Les six familles sont les fiches techniques, lettres, magazines, articles, brevets et formulaires fiscaux. Le README fourni décrit l’archive models. Le véritable metadata.csv.gz contient les identifiants de fond, document, catégorie et image, le chemin, l’indice temporel, les dimensions du modèle et les quatre coins. Aucune annotation de qualité. Le fichier original_datasets_files.txt répertorie les sources Ghega, MARG, Prima, SFD et Tobacco.

**Attribution** — Jean-Christophe Burie, Joseph Chazalon, Mickaël Coustaty, Sébastien Eskenazi, Muhammad Muzzamil Luqman, Maroua Mehri, Nibal Nayef, Jean-Marc OGIER, Sophea Prum et Marçal Rusinol, « ICDAR2015 Competition on Smartphone Document Capture and OCR (SmartDoc) », ICDAR 2015. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). D’après LICENCE, les images originales restent la propriété de leurs auteurs. Conserver l’attribution, la licence et indiquer les modifications (sélection, dégradations, contours et redressement) lors de toute diffusion. Aucun sous-ensemble distribué ici.

### Reproduire l’expérience locale

Depuis la racine, après installation, exécuter dans l’ordre suivant. Les fichiers dérivés de l’expérience sont régénérés. Archiver les expériences précédentes à conserver.

```powershell
.\.venv\Scripts\python.exe -m scripts.smartdoc
.\.venv\Scripts\python.exe -m scripts.train_quality
.\.venv\Scripts\python.exe -m scripts.evaluate_cv
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pip freeze
```

La graine 42 répartit chaque famille en trois documents d’entraînement, un de validation et un de test avant augmentation. Les cinq fonds restent représentés dans chaque partition. Le premier et le dernier tiers de chaque séquence fournissent chacun une image aléatoire. Les JPEG sélectionnés sont décodés et contrôlés, les erreurs consignées dans artifacts/smartdoc/errors.log. Les chemins relatifs, empreintes des pixels, mesures et coins réels restent dans manifest.json. Aucune copie massive. Les 300 originaux restent sans étiquette.

| Partition | Documents | Séquences | Photos | Variantes légères | Variantes fortes |
|---|---:|---:|---:|---:|---:|
| Entraînement | 18 | 90 | 180 | 180 | 180 |
| Validation | 6 | 30 | 60 | 60 | 60 |
| Test | 6 | 30 | 60 | 60 | 60 |

Pour chaque photo, un défaut tiré au sort donne deux variantes. Flou gaussien σ 0,35–0,65 ou 1,8–3,5 px, gain sombre 0,88–0,98 ou 0,25–0,50, gain clair 1,02–1,10 ou 1,60–2,30 avec saturation, contraste autour de 128 multiplié par 0,85–0,98 ou 0,20–0,45. Les paramètres sont enregistrés dans features.json. La transformation légère sert de substitut à « Acceptable », la forte à « Photo à reprendre » (classe positive). Une photo déjà floue peut conserver une mauvaise lisibilité après transformation légère. L’écart entre plages rend cette tâche artificielle particulièrement simple.

Les variables sont la variance du laplacien, la moyenne et l’écart type du gris et les proportions sous 20 et au-dessus de 245. La forêt de 100 arbres utilise ces seules mesures sur la photo entière. Le modèle local models/quality.joblib contient l’ordre des variables, la configuration et les références de l’expérience. Charger uniquement des modèles de confiance.

### Résultats de référence

Sur 120 variantes de test, le prédicteur constant choisit Acceptable en cas d’égalité. Exactitude 50 %, précision, rappel et F1 positifs nuls. La forêt atteint 100 % sur ces quatre mesures, également sur les variantes de validation. Matrices de test dans l’ordre Acceptable puis À reprendre (lignes réelles, colonnes prédites) : [[60,0],[60,0]] et [[60,0],[0,60]]. Les durées moyenne, médiane et p95 par prédiction hors extraction sont respectivement 0,0105 / 0,0094 / 0,0128 ms et 4,347 / 4,261 / 5,188 ms. Voir artifacts/evaluation/report.json. Six documents indépendants seulement en test, fonds connus et défauts simulés. Aucune estimation fiable de la performance humaine ou sur de nouveaux environnements.

Avant amélioration, sur les mêmes 60 photos naturelles de test, la chaîne OpenCV a renvoyé 60 quadrilatères. Seulement 16/60 (26,7 %) atteignent une intersection sur union de 0,80 avec le polygone annoté dans le plan de l’image. Moyenne 0,464. Par fond, 4, 5, 6, 1 et 0 réussites sur 12. Les 28 résultats de la méthode par seuillage échouent au seuil choisi. Aucun coin annoté hors cadre dans ce test, les occultations ne sont pas annotées séparément. Les impressions A4 sont documentées par le jeu. Les exemples locaux sous artifacts/smartdoc/examples illustrent réussites et échecs. vision.json conserve les coordonnées et mesures par photo. Ce protocole local ne reproduit pas le classement officiel.

### Détection des limites de page · nouvelle version

Le premier quadrilatère valide pouvait être une colonne de texte, une table ou le bord du cadre. Sur les 60 images de validation, le seuillage historique a fourni 27 candidats, certains couvrant plus de 90 % du cadre. Les images peu contrastées et les objets traversant la feuille rendent les contours discontinus.

Le détecteur de src/boundaries.py travaille sur une copie limitée à 800 pixels de grand côté. Il compare les contours, enveloppes convexes et rectangles orientés après lissage, Canny à plusieurs seuils, seuillage par quantiles de gris et de chrominance Lab et fermeture morphologique. Le classement tient compte de la surface, des angles, de la position, du contraste des marges et des bords soutenus par des gradients. Les coins retrouvent les coordonnées originales avant la transformation. Hough reste visible et disponible via le repli historique detect_legacy. Les alertes sont heuristiques. Aucune annotation n’intervient pendant la détection.

| Partition et détecteur | IoU moyenne | Médiane | ≥ 0,50 | ≥ 0,80 | Alertes | Échecs sans résultat |
|---|---:|---:|---:|---:|---:|---:|
| Validation historique | 0,504 | 0,246 | 26/60 | 21/60 | 60 | 0 |
| Validation après réglages | 0,954 | 0,969 | 60/60 | 60/60 | 7 | 0 |
| Test historique archivé | 0,464 | 0,260 | 23/60 | 16/60 | 57 | 0 |
| Test final | 0,936 | 0,967 | 60/60 | 57/60 | 6 | 0 |

Résultats au seuil 0,80 sur 12 photos par fond, dans l’ordre 01 à 05. Validation de 7/3/11/0/0 à 12/12/12/12/12. Test de 4/5/6/1/0 à 12/12/12/12/9. Durées moyennes de prétraitement et de détection seules de 33,7 à 92,5 ms sur validation et 91,9 ms sur le test final. L’ancien chronométrage du test incluait la numérisation et ne permet pas de comparaison directe.

Les choix ont été réglés sur la validation. Les résultats historiques du test étaient déjà connus. Une seule évaluation finale après fixation des paramètres, sans nouvel ajustement. Six documents par partition, fonds connus, deux photos corrélées par séquence. Les trois erreurs finales du fond 05 n’ont déclenché aucune alerte. Toujours vérifier les limites, surtout en présence d’objets et de pages superposées.

Commandes pour une nouvelle expérience indépendante (la dernière commande est réservée au test après gel des paramètres)

```powershell
.\.venv\Scripts\python.exe -m scripts.benchmark_boundary --legacy
.\.venv\Scripts\python.exe -m scripts.benchmark_boundary
.\.venv\Scripts\python.exe -m scripts.benchmark_boundary --split test
```

Chaque passage crée un répertoire horodaté dans artifacts/smartdoc/boundaries avec report.json et rows.csv. Les montages comparent le tracé vert à la référence cyan. Pour les mesures de bout en bout, scripts.evaluate_cv conserve désormais ses sorties séparément dans artifacts/smartdoc/scans.

### Validation humaine facultative

Dans **Validation humaine**, examiner chaque page avant d’ouvrir la suggestion facultative. Choisir « Qualité acceptable (0) » si la page entière est lisible ou « Photo à reprendre (1) » si le cadrage, le flou ou l’exposition gênent la lecture. « Valider et suivant » enregistre le choix, « Passer » conserve la valeur existante et « Précédent » permet une correction. Les décisions du réviseur local sont sauvegardées dans artifacts/smartdoc/review.csv avec les valeurs Acceptable et Retake Recommended. Le curseur de reprise est indépendant. Utiliser une seule instance pour la revue et éviter les modifications externes pendant la saisie.

Après préparation, si la feuille manque, lancer `python -m scripts.review` dans l’environnement actif pour la créer. Une fois les 60 choix confirmés et les deux classes présentes, le bouton d’évaluation ou cette même commande produit manual.json pour le modèle associé au manifeste. Ne pas compléter les cas ambigus par des réponses automatiques. Au gel, 0/60 et aucun résultat humain. Le scanner fonctionne indépendamment.

### Gel technique du 25 décembre 2026

[Résumé pour le rapport](docs/FINAL_PROJECT_SUMMARY.md) · [Index des preuves](soutenance_finale/EVIDENCE_INDEX.md). 30 tests réussis sur 30, un avertissement de dépréciation. La commande `python -m scripts.freeze_evidence` produit les exemples locaux et les graphiques à partir des résultats enregistrés. Les rapports historiques et le modèle restent locaux. Sur une nouvelle installation, régénérer les données et le modèle avant les tests d’intégration. Conserver le dossier artifacts du gel pour retrouver les rapports et captures d’origine.

Le flux historique pour des photos propres préalablement vérifiées reste disponible avec `python -m scripts.prepare_dataset` puis `python -m scripts.train_quality --raw`. Il remplace le modèle actif. Le fichier data/raw/document.jpg demeure la démonstration indépendante.

Contrôle navigateur facultatif avec Edge installé et `pip install playwright` puis `python -m scripts.browser_check`. Captures dans artifacts/freeze, versions et résultats ML dans artifacts/evaluation. Swagger peut nécessiter Internet pour ses fichiers CSS et JavaScript. Environnement vérifié avec Python 3.11, OpenCV 5.1.0.95, NumPy 2.4.6, scikit-learn 1.9.1, Streamlit 1.67.0 et FastAPI 0.168.4. Les tests d’intégration des données nécessitent les artefacts locaux.

---

## Documentation historique du projet 11


# Project 11 — Document Perspective Correction

## 1. Project Overview

This project implements automatic document perspective correction
using Python and OpenCV.

The objective is to transform a photograph of a document taken
at an angle into a flat, rectangular, readable scanned image.

## 2. Technologies

- Python 3.11
- OpenCV
- NumPy
- Streamlit
- Scikit-image
- Pillow
- Pytest

## 3. Processing Pipeline

### Phase 1: Preprocessing
- Convert the image to grayscale.
- Apply Gaussian smoothing.
- Detect edges using Canny.

### Phase 2: Feature Extraction
- Detect straight lines using HoughLinesP.
- Identify document contours.
- Extract the four document corners.
- Use enhanced thresholding as a fallback.

### Phase 3: Perspective Transformation
- Calculate the transformation matrix.
- Apply getPerspectiveTransform().
- Apply warpPerspective().

### Phase 4: Final Correction
- Generate a corrected color document.
- Generate an enhanced black-and-white scan.
- Allow image downloads through Streamlit.

## 4. Project Structure

Document-Perspective-Correction/
    app.py
    requirements.txt
    README.md
    src/
        preprocessing.py
        document_detection.py
        perspective.py
        pipeline.py
    data/
        raw/
        processed/
    results/
    tests/
        test_pipeline.py

## 5. Installation

Create a virtual environment:

    py -3.11 -m venv .venv

Activate it:

    .\.venv\Scripts\Activate.ps1

Install dependencies:

    pip install -r requirements.txt

## 6. Execution

Preprocessing:

    python -m src.preprocessing

Document detection:

    python -m src.document_detection

Perspective correction:

    python -m src.perspective

Streamlit application:

    streamlit run app.py

## 7. Testing

Run:

    python -m pytest tests/ -v

Latest verified result:
11 tests passed, 0 failed.

## 8. Generated Results

- detected_corners.png
- corrected_document.png
- scanned_document.png
- transformation_matrix.csv
- test_results.txt

## 9. Limitations

Document detection depends on visible paper boundaries,
lighting conditions, and background contrast.

Perspective correction cannot restore document content
missing from the original photograph.

Automated unit tests validate processing functions and
geometric transformations. They do not establish accuracy
on a labeled real-world dataset.

## 10. Conclusion

The project demonstrates a complete classical computer
vision pipeline for document perspective correction.

It combines edge detection, feature extraction,
geometric transformation, and image enhancement.

A Streamlit interface makes the functionality accessible
through a web application.
