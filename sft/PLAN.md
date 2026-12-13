# Plan : système train / fine-tune / abliteration / « brain surgery » sur Qwen0.5B

Date : 2026-12-13 · Machine : i7-7660U (2 cœurs / 4 threads), 16 GB RAM, pas de GPU · Statut : proposition, à valider

## Ce que chaque brique peut réellement faire (audit)

| brique | rôle réel | ne peut pas |
|---|---|---|
| PyTorch CPU + peft | entraînement, LoRA, fusions, éditions de poids | être rapide (2 cœurs) |
| **XL (xeno-lang)** | langage de *kernels* v0.1 : formes tensorielles dans le type, primitives IA builtins, compile en C99 avec backend AVX2/FMA. 73 kernels, 0 échec de parité | entraîner un transformer : ce n'est pas un framework d'apprentissage |
| **omega-inference** | certificats de décision exacte (marges entières), early-stop borné, table de marges déjà portée en XL | optimiser des gradients |
| **xeno-llamacpp** | types GGML Q6/Q8 (audités : qualité inutilisable, PPL ×15–22) ; le chemin utile est le hook BF16 lossless de xeno-2765 | charger un type GGML maison dans le llama.cpp managé par Hermes |

## Architecture en 5 étages

```
logs ──► dataset ──► LoRA SFT ──► éval ──► abliteration ──► éval ──► merge ──► serve
         (fait)      (écrit)     (à faire)   (à faire)       (à faire)  (à faire) (à faire)
                                  └──── gate de décision exacte (omega-inference / XL) ────┘
```

1. **Dataset** (`extract_logs.py`, en cours) : logs OpenCode → conversations JSONL, train/val par session.
2. **LoRA SFT** (`train_lora.py`) : r=16 sur q/k/v/o + MLP, fp32, seq 512, accumulation. Sortie : adaptateur.
3. **Éval** (`eval_gate.py`, à écrire) : perplexité sur sessions tenues à l'écart + tests de comportement
   (refus sur prompts appariés, exactitude sur outils). Chaque comparaison avant/après passe par un
   **certificat de décision exacte** : la différence est-elle certifiée, ou dans le bruit ?
   C'est le seul usage honnête d'omega-inference ici (et ses kernels XL sont déjà 400–500× le Python).
4. **Abliteration** (`ablate.py`, à écrire) : calcul de la direction de refus (différence moyenne des
   activations résiduelles sur prompts « refus » vs « neutres », dernier token), orthogonalisation des
   matrices de sortie (`o_proj`, `down_proj`) couche par couche, éval après chaque couche.
   C'est la technique documentée pour ce que tu appelles « uncensor » ; elle se mesure, elle ne se devine pas.
5. **« Brain surgery »** : éditions ciblées de poids (task arithmetic / vecteurs de concepts / suppression
   d'une compétence précise) avec la même boucle : edit → éval certifiée → rollback si non certifié.
6. **Serve** : merge de l'adaptateur, export GGUF (llama.cpp stock), ou `.xnt`/hook BF16 XENO si tu veux
   l'économie de RAM (72 %, mais 0.41× en décodage).

## Où XL apporte quelque chose

XL n'écrit pas la boucle d'entraînement. Ses usages réalistes ici :
- kernels de projection/orthogonalisation utilisés par l'étape 4 (compilés en C99, comparés à numpy) ;
- filtres de données pour l'étape 1 ;
- vérificateur de certificats pour la gate d'éval.
Tout le reste en PyTorch, sinon on passe la nuit à déboguer un compilateur v0.1.

## Coût estimé sur cette machine

- LoRA 3 époques sur ~400 conversations : 1–2 h.
- Éval comportementale (200 prompts × 2 modèles) : 30–60 min par tour.
- Abliteration (direction + 24 couches × éval) : plusieurs heures, à faire par nuit, avec sauvegarde
  intermédiaire après chaque couche.

## Question ouverte

« Brain surgeries » recouvre au moins trois choses différentes : suppression d'une direction (abliteration),
addition d'un comportement (éditions additives), ou chirurgie d'une compétence précise (édition localisée
d'un circuit). Laquelle vises-tu en premier ?
