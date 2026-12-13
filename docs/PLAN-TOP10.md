# Plan complet : laboratoire « brain surgery » sur 2 cœurs

Date : 2026-12-13 · Machine : i7-7660U (2 cœurs / 4 threads), 16 GB RAM, Intel Iris Plus 640 (iGPU, pas de compute), ~40 GB disque · Statut : plan validé par mesures locales

## 0. Contraintes mesurées (elles décident de tout)

| contrainte | valeur | conséquence |
|---|---|---|
| compute | CPU seulement, torch 2.9.1+cpu, `cuda: False` | pas d'entraînement lourd, pas de modèle > 1B |
| RAM | 15,9 GB | 2 instances de 0.5B en fp32 tiennent, 2.6B est limite |
| débit | ~30–50 GFLOP/s fp32 utiles | 3–5 h par époque de LoRA sur 0.5B |
| disque | ~40 GB libres | checkpoints multiples à compresser (XENO) |
| corpus | 203 216 tokens, 20 sessions | une époque = quelques centaines de pas |
| fenêtre | 512 couvre 82 % des messages | seq 512, pas 256 |

Règle d'or : chaque expérience doit tenir en **< 3 h** et produire un artefact JSON reproductible, sinon elle n'entre pas dans le plan.

## 1. Actifs vérifiés (audités, pas supposés)

- `xeno-2765` : codec BF16 lossless (66,40 % storage, `memcmp == 0`), hook llama.cpp (75,75 % RAM, prefill 0.97×, décodage 0.41×), KV paged, XPv4 exact-retrieval.
- `xeno-llamacpp` : types GGML Q6/Q8, **qualité inutilisable** (rel-L2 10–36 % à budget égal) → hors périmètre.
- `xpv4-plato-d128` : Procrustes orthogonal + échelle déjà implémentés et vérifiés (s=1.85, orth_err 1.7e-12).
- `xeno-lang` (XL) : langage de kernels v0.1 → C99, backend AVX2, 73 kernels à parité 0.
- `omega-inference` : certificats d'argmax entiers exacts, early-stop borné, tables de marges portées en XL.
- `superspear` : kernels mathématiques + export C/WASM + interface MCP.
- Modèles locaux : Qwen2.5-0.5B et Instruct (fp32), Jeeves-Small-95M (architecture à boucle, `trust_remote_code`), LFM2.5-2.6B.
- Outils : torch CPU, transformers 5.15, peft, datasets, accelerate, tokenizers, safetensors, mingw64 gcc.

## 2. Top 10 MUST HAVE

Chaque item donne : *ce qui est inédit*, *pourquoi la machine le permet*, *coût*, *critère de succès falsifiable*, *et ce qui le tuerait*.

### 1. Abliteration croisée par Plato's Key
- **Inédit** : la direction de refus est calculée dans un modèle donneur, transportée par la clé (rotation + échelle) dans un receveur d'architecture différente, puis retirée des matrices du receveur. L'abliteration classique ne quitte jamais le modèle qu'elle édite. À ma connaissance, personne ne publie l'abliteration *cross-model* avec contrôles.
- **Faisable ici** : deux modèles de 0.5B, 2 cœurs, quelques heures.
- **Coût** : 4–6 h (direction, fit, édition, éval).
- **Succès** : le taux de refus du receveur baisse significativement vs contrôle rotation-aléatoire, ET la perplexité reste à moins de 5 % de l'originale.
- **Tueur** : si le contrôle aléatoire fait aussi bien, la clé n'apporte rien et la direction est un artefact.

### 2. Gate d'éval certifiée (omega-inference)
- **Inédit** : décider « A bat B » par un **certificat d'argmax exact sur marges entières** au lieu d'une moyenne sur 8 prompts. Convertit les logits comparés en modèle affine sur boîtes d'entrée, certifie le gagnant, sinon déclare « non certifié ».
- **Faisable ici** : pur Python, millisecondes.
- **Coût** : 3–4 h.
- **Succès** : sur 200 comparaisons synthétiques, le gate ne se trompe jamais quand il certifie, et refuse de certifier quand le delta est dans le bruit.
- **Tueur** : si tout est « non certifié » sur des deltas réels, le gate est trop conservateur et doit être remplacé par un bootstrap apparié.

### 3. Plato's Key rectangulaire (d_donneur ≠ d_receveur)
- **Inédit** : la rotation orthogonale carrée est impossible entre 576 et 896 dimensions. On passe à l'isométrie partielle `R = U Vᵀ` (SVD), avec l'échelle `s = Σσ / ‖A‖²_F`, et on mesure le R² contre identité et rotation aléatoire sur 3 paires de modèles.
- **Faisable ici** : Qwen0.5B ↔ Jeeves-95M ↔ LFM2.5-350M.
- **Coût** : 3 h.
- **Succès** : R² ajusté > R² identité + 0.05 sur au moins une paire, avec R² aléatoire ≈ 0.
- **Tueur** : si toutes les paires sont au niveau du contrôle, l'hypothèse de représentation platonique ne tient pas à cette échelle, et c'est un résultat en soi (négatif, publié).

### 4. Atlas par couche de la direction de refus
- **Inédit** : z-score de séparation par couche, avec ablation *vs* simple steering, et delta de perplexité *certifié* par le gate (#2) après chaque couche.
- **Faisable ici** : 24 couches × éval courte.
- **Coût** : 2 h par run.
- **Succès** : une couche domine nettement, et l'ablation à cette couche bat le steering en refus à perplexité égale.
- **Tueur** : si la séparation est plate sur toutes les couches, il n'y a pas de « couche de refus » et l'édition doit être distribuée.

### 5. Récupération de « mémoires sombres »
- **Inédit** : mesurer la fraction de faits que le modèle ne restitue pas en question directe mais restitue après injection d'un état donneur, avec contrôle identité.
- **Faisable ici** : jeux de questions factuelles courtes, modèle 0.5B.
- **Coût** : 2–3 h.
- **Succès** : récupération > contrôle identité de plus de 10 points.
- **Tueur** : si l'injection dégrade au lieu d'améliorer, la clé n'est pas assez précise.

### 6. Kernel XL de projection orthogonale
- **Inédit** : écrire l'opération `W ← W − α r (rᵀW)` en XL, la compiler en C99/AVX2, vérifier la parité bit à bit contre numpy, puis l'utiliser dans l'abliteration.
- **Faisable ici** : XL est un langage de kernels, exactement son usage prévu.
- **Coût** : 4–5 h (dont débogage du compilateur v0.1).
- **Succès** : parité < 1e-6 et accélération > 2× sur numpy pour 896×896.
- **Tueur** : si le compilateur XL ne gère pas ce motif, on garde numpy et on documente la limite.

### 7. Stockage d'expériences compressé XENO
- **Inédit** : chaque checkpoint/activation d'expérience est stocké en BF16 lossless XENO avec vérification `memcmp == 0` à la relecture, plus `xeno-osfs` comme répertoire de cache transparent.
- **Faisable ici** : 40 GB de disque, checkpoints de 0.5B (~1 GB chacun).
- **Coût** : 2 h.
- **Succès** : 20 checkpoints tiennent là où 12 tenaient avant, avec 0 échec de vérification.
- **Tueur** : si `xeno-osfs` exige Dokan/WinFsp non installé, on se rabat sur le codec seul (ce qui marche déjà).

### 8. LoRA SFT sur logs curatés
- **Inédit** : corpus plafonné par session (les 3 plus grosses pèsent 62 %), fenêtré à 512, avec budget de pas mesuré avant de lancer.
- **Faisable ici** : oui, mais c'est la nuit.
- **Coût** : 3–5 h par époque.
- **Succès** : perplexité de validation en baisse vs base, sur des sessions tenues à l'écart.
- **Tueur** : si la validation ne bouge pas, le corpus est trop petit ou trop hétérogène.

### 9. Portage du LUT pshufb dans le kernel Q8 GGML
- **Inédit** : le code rapide existe dans `ingemv.c:106` mais n'est pas celui qui est branché dans `xeno_ggml_types.h:118` (`i32gather`).
- **Mesuré** : +23 % sur le dot (1.66 vs 1.35 Gweight/s), bit-identique.
- **Coût** : 1 h.
- **Succès** : +20 % minimum re-mesuré, résultats identiques.
- **Tueur** : aucun ; c'est le quick win le plus sûr.

### 10. Cahier de laboratoire génératif
- **Inédit** : chaque run écrit un artefact JSON (config, seed, contrôles, résultats), et `report.py` régénère toutes les tables du README depuis les artefacts, jamais à la main.
- **Faisable ici** : trivial.
- **Coût** : 2 h.
- **Succès** : `python report.py` reproduit les chiffres du README à partir des seuls artefacts.
- **Tueur** : aucun. C'est ce qui empêche de se raconter des histoires.

## 3. Phasage (soirées de 2–3 h)

| phase | contenu | dépendances |
|---|---|---|
| P0 | gate d'éval certifiée (#2) + cahier (#10) | aucune |
| P1 | atlas de refus (#4) + ablation simple | P0 |
| P2 | Plato's Key rectangulaire (#3) + ablation croisée (#1) | P1 |
| P3 | mémoires sombres (#5) + kernel XL (#6) | P2 |
| P4 | LoRA curaté (#8) + stockage XENO (#7) | P0 |
| P5 | portage pshufb (#9) + re-mesure tg128 | aucune (indépendant) |

## 4. Critères d'arrêt (anti-enthousiasme)

- Un résultat qui n'est pas au-dessus de son contrôle est rapporté **négatif**, pas « prometteur ».
- Un delta non certifié n'est pas une conclusion.
- Aucun chiffre n'entre dans le README sans artefact JSON associé.
- Toute expérience qui dépasse 3 h sur cette machine est découpée ou abandonnée.

## 5. Risques

- **Thermique** : 2 cœurs à 100 % pendant des heures → throttling possible, les timings se dégradent (mesurer la durée réelle, pas idéale).
- **RAM** : deux modèles de 0.5B en fp32 + activations ≈ 4–6 GB, ça passe ; éviter deux jobs lourds simultanés.
- **Jeeves** : `trust_remote_code=True` exécute du code distant, à lire avant.
- **Bruit** : 8–12 prompts ne certifient que des effets énormes ; les tailles d'effet se mesurent sur 200+ prompts.

## 6. Ce qu'on ne fait pas (et pourquoi)

- Brancher XL ou omega dans la boucle d'entraînement : aucun ne calcule de gradient.
- Revenir sur XENO_Q6/Q8 pour l'inférence : 10–36 % d'erreur relative, déjà mesuré.
- Entraîner un modèle > 1B : ni le temps ni la RAM.
- Utiliser Inkling : le plus petit fait 276B paramètres.
