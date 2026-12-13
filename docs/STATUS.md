# État des 50 items (2026-12-13)

Légende : `DONE` livré et vérifié · `RUN` en cours · `CPU` écrit, bloqué par la machine · `TRAIN` exige un entraînement · `TODO` pas commencé.

| état | items |
|---|---|
| DONE | #2 gate certifiée · #9 port pshufb (1,48×) · #10 cahier génératif · #45 validateur d'artefacts |
| RUN | #3 Procrustes rectangulaire/alignement · #4 atlas de refus (run nul, re-run corrigé) · #25 dedup · #36 puissance · #40 parité XL · #41 xeno-osfs |
| CPU | #15 permutation · #37 plancher de bruit · #39 déterminisme (écrits dans `controls.py`) |
| TRAIN | #8 LoRA SFT · #24 distillation · #26 packing · #27 curriculum · #28 masking · #29 lr · #30 rang · #31 modules · #32 soup · #33 données synthétiques · #34 format de prompt · #44 export GGUF · #49 éval de capacités |
| TODO | #1 ablation croisée · #5 mémoires sombres · #6 kernel XL · #7 stockage XENO · #11 matrice d'appariement · #12–#14 stabilité de la clé · #16 par tête · #17 résidu kNN · #18 sweep steering · #19 steering croisé · #20 rang k · #21 ablation certifiée · #22 sensibilité · #23 localité · #35 bootstrap vs certificat · #38 thermique · #42 KV compressé · #43 llama.cpp HEAD · #46 reproduction · #47 directions multiples · #48 transfert 0.5B↔95M · #50 rapport final |

## Ce qu'on a concrètement dans `brainlab`

- `artifacts.py` / `report.py` : tout résultat passe par un artefact JSON validé, les tables du README sont générées, jamais écrites à la main.
- `gate.py` : gate d'éval certifiée (omega-inference) + bootstrap apparié ; le régime bruit n'est jamais certifié.
- `controls.py` : plancher de bruit, test de permutation, déterminisme.
- `plato_key_real.py` : fit Procrustes + échelle entre deux modèles, injection d'état, contrôles identité / rotation aléatoire.
- `ablate.py` : direction par couche, édition `o_proj`/`down_proj` ou steering, éval refus + perplexité, delta de Frobenius affiché.
- `xpv4_index.py` : index exact par blocs (bornes duales boîte/boule, arrondi extérieur signé, requêtes masquées, queue certifiée e⁻²⁸, Neff, gradient par covariance noyau, encadrement certifié de `ln Z` par histogramme, top-k exact), vérifié contre la force brute en CI à 1M de clés.
- `kernel_local.py` : kernel ridge local sur la frontière top-M exacte ; négatif conservé (perd contre le ridge global sur une spirale, mais le global est incalculable à 1M).
- `omp_rff.py` : OMP sur 100k neurones aléatoires, argmax exact par l'index à chaque étape, ridge refit, contrôle neurones aléatoires (15×).
- `plato_adjoint.py` : adjoint de Plato's Key (port de `xpv4-plato-telepathy`, D=64/128), zéro reconstruction de l'index donneur.
- `gibbs_pauli.py` : Gibbs/état fondamental sur 2^20 sommets Pauli-Z contre forme close et force brute (port de `xpv4-quantum-d128`).
- `sparse_qsim.py` : circuit creux de `xeno-quantum` reproduit, mur de Hadamard (aucune compression), Grover élagué avec borne d'erreur certifiée.
- `sft/` : extraction des logs (20 conversations, 203 216 tokens), analyse du corpus, script LoRA.
- `docs/` : le plan, les top 25/50, le rapport généré, l'état ci-dessus.

## Position par rapport à `bahira/experiments`

Les deux dépôts partagent la philosophie (aucun chiffre non mesuré, verdicts TRUE/FALSE/UNVERIFIABLE, négatifs conservés) et des briques communes (codec BF16, Procrustes, 0.5B), mais ils ne font pas la même chose :

- `experiments` : laboratoire large (compression, indexation d'attention, seeding, finance, imagerie), dashboard public, baselines ZipNN / zstd / lzma.
- `brainlab` : la chaîne de *décision* autour d'un résultat : gate d'éval certifiée, table de puissance, contrôles (identité, rotation aléatoire, permutation, déterminisme), abliteration et chirurgie de poids, tout résultat passant par un artefact JSON validé.

La fusion n'est pas décidée (elle demanderait l'accord explicite de l'utilisateur, action publique irréversible) ; par défaut on se différencie plutôt que de dupliquer.

## Résultats négatifs conservés

- `ablate-layer23-null` : édition réelle des poids (2,88 % / 3,29 % de Frobenius) sans effet sur le refus. La couche était choisie par argmax du z-score, qui croît monotone avec la profondeur → toujours la dernière couche. Corrigé (`--layer-range 8-20`).
