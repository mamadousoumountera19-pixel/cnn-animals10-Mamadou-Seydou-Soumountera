# Animals-10 — Comparaison CNN et transfert d'apprentissage

## Objectif

Comparer un CNN entraîné de zéro avec ResNet-18 préentraîné sur les dix classes d'Animals-10.

## Dataset

Le corpus contient 26 179 images réparties en dix classes. La classe majoritaire est Chien avec 4 863 images. La classe minoritaire est Éléphant avec 1 446 images. Le rapport majoritaire/minoritaire est de 3,36.

Les partitions sont stratifiées et reproductibles avec le seed 42 :

- entraînement : 18 325 images ;
- validation : 3 927 images ;
- test : 3 927 images.

## Protocole

Les images sont redimensionnées vers 224 × 224. Le train utilise des augmentations aléatoires. La validation et le test utilisent des transformations déterministes. Les modèles produisent dix logits et utilisent `CrossEntropyLoss`.

Les quatre expériences sont :

- A1 : CNN de zéro + SGD ;
- A2 : CNN de zéro + Adam ;
- B1 : ResNet-18 + SGD ;
- B2 : ResNet-18 + Adam.

Le meilleur checkpoint de chaque famille est sélectionné selon le F1 macro de validation.

## Résultats finaux sur le test

- A2 : loss=0.8966, accuracy=0.7036, precision macro=0.7195, rappel macro=0.6623, F1 macro=0.6809
- B2 : loss=0.1410, accuracy=0.9582, precision macro=0.9527, rappel macro=0.9524, F1 macro=0.9522

## Analyse

A2 est le meilleur CNN entraîné de zéro selon la validation. B2 est le meilleur modèle de transfert. Sur le test, B2 obtient un F1 macro nettement supérieur à A2. Le transfert d'apprentissage permet donc d'obtenir une meilleure performance avec une tête contenant beaucoup moins de paramètres entraînables.

Les erreurs restantes sont principalement liées aux images difficiles, aux animaux partiellement visibles, aux arrière-plans complexes et aux confusions entre classes visuellement proches.

## Limites

Les expériences utilisent une seule graine et une seule partition. Les conclusions peuvent varier avec d'autres graines, d'autres transformations ou un fine-tuning plus complet de ResNet-18.

## Reproduction

Ouvrir le notebook dans Google Colab, sélectionner un GPU T4, installer les dépendances et exécuter les cellules dans l'ordre. Les checkpoints sont conservés dans `checkpoints/` et les résultats dans `results/`.
