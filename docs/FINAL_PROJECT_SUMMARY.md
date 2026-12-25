# SmartDoc AI — Scanner intelligent de documents

**Rim Oubalkas et Ikram Oubalkas · EMSI · 2026/2027**

## Objectif et périmètre

Une photo prise en perspective doit devenir une page plane et lisible, téléchargeable en PNG. Le projet associe la localisation et la rectification géométrique en Vision par Ordinateur à la classification de qualité, aux recommandations et à l’intégration logicielle en Développement d’Applications Intelligentes. Une bonne localisation ne garantit pas la netteté du texte.

## Données et protocole

SmartDoc 2015 Challenge 1, version 2.0.0, contient 24 889 JPEG (1 292 426 153 octets) issus de 150 séquences, de 30 documents imprimés au format A4, de six familles et de cinq fonds. Les annotations donnent les quatre coins de chaque feuille. La qualité de lecture n’est pas annotée.

Le manifeste conserve les chemins relatifs et les empreintes des images. La graine 42 fixe le partage par document avant augmentation, avec trois documents par famille pour l’entraînement, un pour la validation et un pour le test. Une image du premier tiers et une du dernier tiers de chaque séquence donnent 300 photos. Les partitions comptent respectivement 180, 60 et 60 photos, issues de 18, 6 et 6 documents distincts. Les fonds sont communs aux partitions. Les images d’une même séquence restent corrélées.

Source à citer selon la licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) — Jean-Christophe Burie et al., « ICDAR2015 Competition on Smartphone Document Capture and OCR (SmartDoc) », ICDAR 2015. Attribution complète dans le README. Signaler les transformations et conserver les mentions d’origine lors de toute diffusion.

## Vision par ordinateur

Après conversion en gris, lissage gaussien et détection de Canny, la transformée de Hough visualise les segments. La méthode initiale acceptait le premier quadrilatère plausible, parfois un bloc de texte ou une zone du fond. La méthode retenue examine plusieurs seuils de gris et de chrominance Lab, ferme les interruptions, puis compare contours, enveloppes convexes et rectangles orientés sur une copie de taille réduite. Le classement combine surface, angles, position, contraste et présence de gradients le long des côtés. La méthode historique reste disponible en repli.

Les coins ordonnés sont ramenés aux dimensions initiales. OpenCV calcule une homographie puis applique la transformation de perspective. Le rendu A4 portrait mesure 1 240 × 1 754 pixels. Le mode automatique estime les dimensions à partir des côtés. Le scanner propose la couleur, le gris par défaut et le noir et blanc.

### Mesure géométrique sur les photos naturelles

L’IoU est l’aire d’intersection des polygones prédit et annoté divisée par celle de leur union. Une localisation est réussie si l’IoU atteint 0,80. L’annotation intervient uniquement dans la mesure.

| Échantillon | Détecteur | IoU moyenne | Médiane | IoU ≥ 0,50 | IoU ≥ 0,80 |
|---|---|---:|---:|---:|---:|
| Validation | Initial | 0,504 | 0,246 | 26/60 | 21/60 |
| Validation | Amélioré | 0,954 | 0,969 | 60/60 | 60/60 |
| Test | Initial | 0,464 | 0,260 | 23/60 | 16/60 |
| Test | Amélioré | 0,936 | 0,967 | 60/60 | 57/60 |

Le taux de réussite passe de 26,67 % à 95 % sur les mêmes photos de test. Les fonds 01 à 05 donnent respectivement 12, 12, 12, 12 et 9 succès sur 12. Le fond 05 présente des objets et des pages superposées. Les six alertes heuristiques ont manqué les trois échecs. Une vérification visuelle reste nécessaire.

Les réglages ont été choisis sur la validation. Les résultats historiques du test étaient déjà connus. Le gel technique vérifie les rapports et les empreintes du code sans réoptimisation. Le protocole local ne constitue pas le classement officiel de la compétition.

Le prétraitement et la détection sur le test prennent en moyenne 91,9 ms, avec une médiane de 88,7 ms. Sur validation, la moyenne passe de 33,7 à 92,5 ms. Le chronométrage historique du test englobait également la numérisation.

## Classification de qualité

La forêt aléatoire de 100 arbres exploite la variance du laplacien, la luminosité moyenne, l’écart type du gris et les proportions de pixels sous 20 et au-dessus de 245. Les recommandations françaises utilisent des seuils indépendants et le diagnostic des bords. Aucune probabilité calibrée n’est affichée.

Chaque photo donne deux variantes du même défaut tiré au sort parmi flou gaussien, faible lumière, surexposition et faible contraste. La variante légère reçoit l’étiquette « Acceptable » et la variante forte « Photo à reprendre », classe positive. Les paramètres sont conservés dans features.json. Les 600 variantes se répartissent en 360, 120 et 120 exemples équilibrés. Les originaux restent sans étiquette humaine.

| Test synthétique | Exactitude | Précision positive | Rappel positif | F1 positif | Matrice |
|---|---:|---:|---:|---:|---|
| Classe majoritaire, égalité départagée en faveur d’Acceptable | 50 % | 0 | 0 | 0 | [[60, 0], [60, 0]] |
| Forêt aléatoire | 100 % | 1 | 1 | 1 | [[60, 0], [0, 60]] |

Les lignes représentent les classes simulées et les colonnes les prédictions, dans l’ordre Acceptable puis À reprendre. La précision du prédicteur constant est fixée à zéro faute de prédictions positives. Les plages de dégradation séparées facilitent la tâche. Une variante légère peut provenir d’une photo déjà illisible. **Le F1 de 1 ne mesure pas la qualité réelle jugée par des personnes.**

La prédiction individuelle de la forêt hors extraction prend 4,347 ms en moyenne, 4,261 ms en médiane et 5,188 ms au 95ᵉ centile. La référence constante prend en moyenne 0,011 ms. Dans les cinq exemples de démonstration, le service complet de qualité, chargement compris, prend 2,214 s au premier appel puis 43 à 52 ms environ. Ces mesures locales dépendent de la machine.

### Validation humaine facultative

Au gel, 0 décision sur 60. Aucun score humain disponible. Le réviseur vérifie cadrage, lisibilité et exposition, laisse la suggestion automatique fermée pour éviter l’influence du modèle et passe les cas ambigus avant de les réexaminer. Seule une validation explicite écrit le choix. La matrice et les mesures humaines exigent une feuille complète, les deux classes et le modèle associé au manifeste.

## Démonstration et architecture

Le tableau de bord guide l’import. Scanner intelligent compare original, perspective corrigée et gris, montre le tracé et exporte les PNG. Analyse de qualité détaille les mesures. Pipeline de traitement affiche les étapes et l’homographie. Évaluation du modèle sépare les résultats synthétiques et géométriques. Validation humaine conserve les décisions et permet l’export CSV.

Streamlit et FastAPI réutilisent les services Python locaux. GET /health et GET /model-info vérifient le service et le modèle. POST /predict-quality reçoit les octets JPEG ou PNG et retourne un JSON. POST /scan renvoie un PNG et les en-têtes de durée et d’incertitude. Le serveur contrôle le type, le décodage, les dimensions et la limite de 10 Mio. Les erreurs 413, 415 et 422 distinguent taille excessive, format incompatible et entrée inexploitable. Sans modèle, le scanner et les mesures restent disponibles.

## Vérification et perspectives

26 tests initiaux puis 30 réussis, aucun échec, un avertissement de dépréciation du client de test. Compilation Python et dépendances vérifiées. Les tests incluent les trois rendus sur photos réelles, la cohérence des PNG et des prédictions, les entrées invalides, la navigation et une feuille temporaire. Inspection locale dans Edge et vérification de Swagger. Les données et preuves volumineuses restent hors Git.

Le système permet une démonstration complète de rectification et de classification expérimentale. Les priorités scientifiques sont une annotation humaine indépendante, davantage de documents et de fonds inédits, puis une meilleure alerte en cas d’occultation. Le rapport académique et la présentation restent à rédiger.
