# SmartDoc AI · Preuves pour la soutenance

Les chemins relatifs pointent vers les preuves locales exclues de Git. Vérifier les droits et conserver l’attribution SmartDoc du README avant diffusion.

## Démonstration de la chaîne

Source de validation dans le dossier externe `D:\DSmartDoc-Dataset\frames\background01\datasheet005\frame_0006.jpeg`.

1. [Photo originale décodée](../artifacts/freeze/original.png) · [Canny](../artifacts/freeze/edges.png) · [Hough](../artifacts/freeze/hough.png)
2. [Quatre coins](../artifacts/freeze/corners.png) · [Perspective corrigée en couleur](../artifacts/freeze/color.png) · [Niveaux de gris](../artifacts/freeze/gray.png)
3. [Scanner Streamlit](../artifacts/freeze/scanner.png) · [Évaluation](../artifacts/freeze/dashboard.png) · [Validation humaine vierge](../artifacts/freeze/review.png)
4. [Exemples de prédiction sur cinq fonds](../artifacts/freeze/predictions.json) · [Swagger FastAPI](../artifacts/freeze/swagger.png)

## Résultats à commenter

- [Comparaison des détecteurs par fond](../artifacts/freeze/comparison.png) · [Graphique Streamlit](../artifacts/freeze/vision.png)
- [Ancien détecteur](../artifacts/smartdoc/vision.json) · [Test final](../artifacts/smartdoc/boundaries/test-ranked-20261225-124703-116194/report.json) · [Mesures individuelles](../artifacts/smartdoc/boundaries/test-ranked-20261225-124703-116194/rows.csv)
- [Fond 05, réussite](../artifacts/smartdoc/boundaries/test-ranked-20261225-124703-116194/background05-ok.jpg) · [Fond 05, erreur](../artifacts/smartdoc/boundaries/test-ranked-20261225-124703-116194/background05-miss.jpg). Cyan pour la référence, vert pour la prédiction.
- [Matrices de confusion synthétiques](../artifacts/freeze/matrices.png) · [Rapport ML](../artifacts/evaluation/report.json). Ne pas attribuer ces scores à une évaluation humaine.
- [Manifeste](../artifacts/smartdoc/manifest.json) · [Tests automatisés](../artifacts/freeze/tests.txt) · [Synthèse technique](../docs/FINAL_PROJECT_SUMMARY.md)

Reproduire les illustrations avec `python -m scripts.freeze_evidence` et les captures avec `python -m scripts.browser_check` depuis la racine dans l’environnement du projet.
