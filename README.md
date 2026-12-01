# Sonoscope

Logiciel pour enregistrer le son d'un produit (électroménager, moteur...) et le décomposer : forme d'onde, spectre de fréquences (FFT), spectrogramme et fréquences dominantes.

## Objectif

Étudier le bruit émis par un produit pour repérer, par exemple, un bruit aigu inhabituel apparaissant au fil du temps (usure, dérive de fréquence par rapport à un enregistrement de référence).

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Sur Linux, l'enregistrement micro (`sounddevice`) nécessite la bibliothèque système `portaudio` :

```bash
sudo apt install libportaudio2
```

## Lancer l'application

```bash
python app.py
```

Interface de bureau Tkinter (pas de serveur web, pas de popup pare-feu/réseau privé).

## Fonctionnalités (v1)

- Enregistrement depuis le micro ou import d'un fichier audio (wav, flac, ogg, mp3)
- Visualisation : forme d'onde, spectre FFT (zoom auto sur les pics), spectrogramme
- Détection des fréquences dominantes
- Comparaison à une référence ("neuf" vs "actuel") : écart de fréquence, superposition sur la FFT
- Historique par produit (arborescence DE / Type / Nom / Numéro) : courbe de tendance de la fréquence dominante dans le temps, histogramme des fréquences détectées sur les tests sélectionnés (ou tous les tests du produit si aucun n'est choisi) — utile pour comparer uniquement des tests faits à la suite plutôt que tout l'historique
- Sauvegarde organisée par demande d'essai (voir ci-dessous)

## Organisation des enregistrements

Chaque produit est rangé sous `data/recordings/<DE>/<Type>/<Nom>/<Numéro>/` :

- **DE** : numéro de demande d'essai (2 chiffres, en général l'année : "26" pour 2026)
- **Type** : KT ou LT
- **Nom** et **Numéro** (4 chiffres) : identifient le produit au sein de ce DE/Type

Ces 4 informations définissent l'emplacement du produit sur le disque et ne sont plus modifiables une fois le produit créé (seules la spécificité et la date le sont, via "Modifier ce produit").

Si tu as des enregistrements faits avant l'ajout du DE (rangés directement sous `data/recordings/<nom>_<numéro>/`), lance `python migrer_arborescence.py` une fois pour les basculer automatiquement vers cette structure (par défaut sous DE 26 — modifiable en tête du script).

## Pistes pour la suite

- Détection d'anomalie automatique (alerte sur bruit aigu hors plage normale)
