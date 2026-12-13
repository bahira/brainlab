# Top 25 et Top 50 : idées classées, honnêtement étiquetées

Extension de `PLAN-TOP10.md`. Contraintes : 2 cœurs, 16 GB RAM, pas de GPU, ~40 GB disque, modèles ≤ 1B.

**Étiquette de nouveauté** (honnête, pas marketing) :
- `S` = standard : technique publiée, qu'on applique pour mesurer.
- `V` = variante : combinaison nouvelle d'ingrédients connus.
- `N` = à ma connaissance inédit : rien de publié ne fait exactement ça.

Un `S` n'est pas un échec : c'est une mesure dont on a besoin avant de prétendre à un `N`.
Un `N` sans contrôle n'est pas un résultat.

## Top 25

| # | idée | nouveauté | coût | critère de succès |
|---|---|---|---:|---|
| 1 | Abliteration croisée par Plato's Key | N | 4–6 h | refus en baisse vs rotation aléatoire, ppl < +5 % |
| 2 | Gate d'éval certifiée (omega-inference) | V | 3–4 h | 0 erreur quand il certifie, 0 sur-certification |
| 3 | Procrustes rectangulaire (576↔896) | V | 3 h | R² ajusté > identité + 0.05, aléatoire ≈ 0 |
| 4 | Atlas par couche de la direction de refus | S | 2 h | une couche domine, delta certifié |
| 5 | Récupération de mémoires sombres | V | 2–3 h | +10 pts vs injection identité |
| 6 | Kernel XL de projection orthogonale | V | 4–5 h | parité < 1e-6, > 2× numpy |
| 7 | Stockage d'expériences compressé XENO | V | 2 h | 20 checkpoints, 0 échec memcmp |
| 8 | LoRA SFT sur logs curatés | S | 3–5 h/époque | ppl de validation en baisse |
| 9 | Portage pshufb du kernel Q8 GGML | V | 1 h | +20 % mesuré, bit-identique |
| 10 | Cahier de laboratoire génératif | S | 2 h | `report.py` reproduit le README |
| 11 | Matrice d'appariement couche↔couche | V | 2 h | une diagonale nette émerge |
| 12 | Stabilité de la clé vs nombre d'ancres | S | 1 h | R² plateau à N ancres |
| 13 | Stabilité de la clé vs corpus de calibration | V | 2 h | écart inter-corpus documenté |
| 14 | Alignement par sous-tokens (tokenizers différents) | V | 3 h | R² > alignement dernier-token |
| 15 | Test d'invariance par permutation des dimensions | S | 30 min | permutation < true alignment |
| 16 | Alignement par tête d'attention (Procrustes par tête) | V | 3 h | quelques têtes alignées, la majorité non |
| 17 | Résidu non linéaire : test kNN après la clé | V | 1 h | résidu structuré ou bruit blanc, tranché |
| 18 | Sweep du coefficient de steering | S | 2 h | courbe refus/ppl, point de Pareto |
| 19 | Steering croisé (direction donneur dans receveur) | V | 2 h | effet mesurable sans édition de poids |
| 20 | Ablation de rang k (sous-espace, pas une direction) | S | 3 h | refus ↓ avec ppl plate à k optimal |
| 21 | Abliteration certifiée (marge retournée) | V | 3 h | marge certifiée positive après édition |
| 22 | Sensibilité par couche : tolérance à l'édition | S | 2 h | courbe de ppl par couche éditée |
| 23 | Localité de l'effet (une couche à la fois) | S | 2 h | effet local ou diffus, tranché |
| 24 | Distillation 2.6B → 0.5B sur logs | S | 4–6 h | ppl de validation < LoRA direct |
| 25 | Dédoublonnage du corpus par XPv4 | V | 1 h | % de doublons mesuré, corpus réduit |

## Top 50 (26 à 50)

| # | idée | nouveauté | coût | but |
|---|---|---|---:|---|
| 26 | Packing de séquences avec masque d'attention | S | 2 h | ~15 % de débit gagné |
| 27 | Curriculum court→long | S | 1 h | convergence plus rapide ou non, tranché |
| 28 | Ablation du loss masking (supervisé vs complet) | S | 2 h | mesurer si le masquage aide |
| 29 | Sweep de learning rate (3 points, budget fixe) | S | 3 h | choisir sur courbe, pas au hasard |
| 30 | Sweep de rang LoRA (8/16/32) | S | 4 h | rang utile vs coût |
| 31 | Modules cibles : attention seule vs MLP seul | S | 3 h | où la capacité sert |
| 32 | Adapter soup (moyenne de 3 adaptateurs) | S | 1 h | soup ≥ meilleur composant ? |
| 33 | Génération de données synthétiques par le 2.6B | S | 3 h | +N exemples utiles, bruit mesuré |
| 34 | Vérification de cohérence du format de prompt | S | 1 h | 0 écart train/inférence |
| 35 | Bootstrap apparié vs certificat | V | 2 h | quand le certificat est trop conservateur |
| 36 | Analyse de puissance (nb de prompts pour 10 %) | S | 1 h | table de puissance, décisions futures |
| 37 | Plancher de bruit de génération | S | 1 h | variance run-to-run chiffrée |
| 38 | Dérive thermique des timings sur 30 min | S | 40 min | facteur de ralentissement mesuré |
| 39 | Déterminisme bit à bit (même seed) | S | 30 min | 0 écart ou cause identifiée |
| 40 | Harnais de parité XL vs numpy (10 formes) | V | 3 h | 10/10 ou liste des échecs |
| 41 | `xeno-osfs` comme répertoire de cache | V | 2 h | transparence vérifiée ou Dokan requis |
| 42 | KV-cache compressé dans le harnais d'éval | V | 4 h | mémoire ↓ à sortie identique |
| 43 | Re-mesure du hook llama.cpp sur HEAD | S | 3 h | tg128 actuel, patch portable ou non |
| 44 | Export GGUF du modèle fine-tuné + PPL | S | 3 h | PPL GGUF ≈ PPL PyTorch |
| 45 | Validation du schéma d'artefacts | S | 1 h | tout artefact conforme ou rejeté |
| 46 | Script de reproduction en une commande | S | 1 h | un run complet rejoué |
| 47 | Atlas de directions multiples (refus, outil, style) | V | 4 h | directions séparables ? |
| 48 | Transfert de direction entre 0.5B et 95M | N | 3 h | effet au-delà du contrôle |
| 49 | Éval de capacités après chaque chirurgie | S | 2 h | aucune régression cachée |
| 50 | Rapport final : table unique, tous contrôles | S | 3 h | un document, zéro chiffre manuel |

## Sélection immédiate (prochaine soirée)

1. **#10 + #2** (cahier + gate) : sans eux, tout le reste est invérifiable.
2. **#9** (pshufb, 1 h) : quick win déjà mesuré, à figer.
3. **#4** (atlas de refus) : le premier vrai résultat.
4. **#15 + #37** (contrôles bon marché) : ils évitent de croire à un artefact.

## Règle de tri final

Un item ne passe de la liste au README que si : artefact JSON présent, contrôle présent,
et delta au-dessus du plancher de bruit mesuré (#37).
