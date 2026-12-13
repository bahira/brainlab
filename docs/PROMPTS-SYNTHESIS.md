# Synthèse des prompts locaux → brainlab (2026-12-13)

Portée : les 38 fichiers joints de `C:\Users\Yuri\Desktop\PROMPTS\`, lus intégralement par 4 sous-agents, notes brutes dans `docs/prompts-survey/part1-4.md`. Chaque « validé » ci-dessous signifie : le chiffre est écrit dans le fichier source, avec sa phrase d'origine. **Aucun benchmark n'a été ré-exécuté** (cette machine orchestre uniquement) : ce sont des affirmations des auteurs, pas des reproductions.

## Le substrat commun

Tous les fichiers XENO/XPv4 reposent sur le même objet : un index par blocs de ~1M de clés qui répond exactement à

- `O1 : t* = argmax_t <Q, K_t>`
- `O2 : ln Z(β) = ln Σ_t exp(β<Q, K_t>)` et `E[V] = Σ p_t V_t`

en n'ouvrant que les blocs dont la borne supérieure peut encore compter. Deux bornes duales : Hölder signée sur la boîte du bloc (`UB_box`) et Cauchy-Schwarz sur sa moyenne/rayon (`UB_ball`), `UB = min`. Le rapport XPv4 annonce 25–35 µs à D=64 et « 0 violations en 80 000 tests adverses » ; ces chiffres sont ceux du fichier, pas les nôtres.

## Intégré maintenant dans brainlab

1. **`xpv4_index.py`** (nouveau) : l'index ci-dessus en pur numpy, avec les quatre idées qui reviennent dans presque tous les fichiers :
   - bornes duales boîte/boule (`XPv4.md`, `BASEFORRESEARCHPROMPT.md`) ;
   - **arrondi vers l'extérieur signé** : pour une borne négative, élargir en magnitude puis un ulp vers +∞, jamais multiplier une valeur négative par (1+ε) (le bug 1-ULP décrit dans `Arbitrary-Subset Marginalization`) ;
   - **requêtes masquées** : ne sommer que les dimensions actives = marginalisation exacte, pas de remplissage par zéro (`Sub-Millisecond Bayesian Hypocenter`, `Zero-MCMC Exoplanet`, `Arbitrary-Subset`) ;
   - **queue certifiée e⁻²⁸** pour O2 (`RADIANCE.md`) et **Neff** comme taille effective d'échantillon (`XENO-CAUSAL-RUNG3ANMORE`, `XENO-HEAR-THE-DRUM`, `XENO-SCHRÖDINGER-FLOW`).
2. **`tests_xpv4.py`** (job CI `fast`) : exactitude O1/O2 contre la force brute, pleine et masquée, clés négatives, requête et masque nuls.
3. **`xpv4_retrieval.py`** (job CI `models`) : 1M clés, 64D, 30 requêtes, exactitude contre la force brute, fractions de blocs ouvertes, Neff, et le régime OOD rapporté honnêtement (une requête lointaine ouvre tout : l'élagage est un phénomène « pas d'aiguille », pas une garantie).
4. **`transfer.procrustes`** : fixation de jauge canonique (`det(W) = +1`) quand la solution polaire est une réflexion. C'est la dégénérescence du noyau déjà constatée dans l'expérience `.xnt × Plato's Key`, et la recette de jauge de `XENO-HEAR-THE-DRUM` / quotient de phase de `XENO-KNOT-B3`.
5. **`kernel_local.py`** : kernel ridge local sur la frontière top-M *exacte* (`topk` par élagage, vérifié contre un tri force brute). Résultat négatif conservé : sur une spirale, le local perd contre le ridge global (0,25 vs 0,02 à M=128) car les plus proches voisins sont sur les deux bras ; l'argument du local reste qu'à 1M le système global fait 8 To et ne peut pas être formé. La source (`Zero-Epoch Local Kernel Ridge`) plafonnait à 256 candidats, donc son top-K n'était pas exact.
6. **`o2_bounds`** : encadrement certifié de `ln Z` par histogramme d'octets (exp monotone ⇒ bornes par bin). L'exact est toujours dans l'intervalle, largeur ≈ 0,107 à β=2, sous la borne théorique β·28/255.
7. **`plato_adjoint.py`** (port de `xpv4-plato-telepathy` / `xpv4-plato-d128`) : la clé de Plato appliquée par l'**adjoint** `<Q_B, sRK_A> = <sRᵀQ_B, K_A>`, qui interroge l'index du donneur *inchangé* (zéro reconstruction). Fit fidèle au C (`C = XᵀY`, `R = Σ V_i U_iᵀ` tronqué, `s = Σσ/‖X‖²`). À rang plein : `s = 1,8497` (vrai 1,85), R² = 0,9993, cosinus de valeur 0,99997 ; les contrôles `forward` (clé appliquée à l'envers) et `no_key` ratent le top-1. Détail mesuré : un fit par `Vb @ Vaᵀ` est instable quand des valeurs singulières sont proches, le Procrustes classique sur `AᵀB` ne l'est pas.
8. **`gibbs_pauli.py`** (port de `xpv4-quantum-d128`) : Gibbs et état fondamental sur les 2^q sommets Pauli-Z `±1` (padés à D=128), contre deux oracles indépendants (forme close `∏ 2cosh(βhᵢ)` et force brute logsumexp). Erreurs ≈ 1e-12, bornes certifiées toujours valides. Négatif honnête : à β=2 la queue certifiée couvre tout le spectre (100 % des blocs ouverts) ; l'élagage est un phénomène de basse température (β=8 : 14 %, β=16 : 4 %). Les sommets ±1 sont exacts en int8, donc la quantization du C est lossless pour cette famille de clés.
9. **`sparse_qsim.py`** (port de `xeno-quantum`) : le circuit #15 de `top20.c` reproduit exactement (128 amplitudes non nulles sur 2^20, norme 1, ~1,5 KiB contre 8 MiB), mais c'est UNE porte Hadamard sur un état déjà creux. Les deux limites que la démo ne montre pas : un mur de Hadamard rend l'état dense (ratio de compression 1,0), et le Grover 15 qubits élagué à 99,6 % garde l'état marqué avec une erreur d'amplitude **certifiée** ≤ 0,0036 (le vecteur élagué a pour norme √masse élaguée). Le rappel du C est empirique ; la borne est la garantie.

## Backlog classé (non intégré, avec raison)

| idée | source | pourquoi pas maintenant |
|---|---|---|
| softmax par histogramme d'octets (≤256 termes au lieu de 16 384 `exp`) | `Sub-11 ms Exact Retrieval…` | bon candidat kernel CPU, mais O2 est déjà exact via la queue certifiée ; gain à mesurer d'abord |
| OMP sur 1M neurones aléatoires + ridge exact | `Compact Random-Fourier NN` | nouveau modèle noyau complet, mérite son propre artefact |
| kernel ridge local sur la frontière top-M | `Zero-Epoch Local Kernel Ridge` | idem ; le cap 256 candidats rend le top-K inexact, à corriger avant |
| gradient analytique par covariance noyau (Δ en une passe) | `XENO-HESTON-COV` | utile au sweep d'abliteration, mais l'expérience actuelle n'en a pas besoin |
| R(D) comme critère codec (au-delà du ratio de bits) | `XENO-SHANNON-RD` | yardstick intéressant, le codec est déjà validé bit-exact |
| pruning masqué pour les dark memories | `Sub-Millisecond…`, `Zero-MCMC…` | dépend de l'item dark memories du backlog |

## Écarté

- `fablecustom.md` : prompt produit, aucun contenu de recherche (seul le format d'auto-check est réutilisable).
- `BASEFORRESEARCHPROMPT.md` : monographie collée sans résultats propres, uniquement une liste de directions.
- Validations circulaires : `Spectral Heat-Kernel Forensics` (anomalies injectées par les auteurs) ; `XENO-FMM-64D` affirme `r = 0.0000` exact pour 1M phases incohérentes, statistiquement invraisemblable sans vérification du fichier.
- Domaines hors d'atteinte de brainlab (protein loop inpainting, turbulence LES, CRISPR, exoplanètes, travaux publics…) : les *méthodes* sont réutilisées ci-dessus, pas les applications.

## Limite honnête

Tous les chiffres cités dans ce document et dans `docs/prompts-survey/` sont ceux des fichiers sources. Les seules mesures brainlab ajoutées par ce travail sont celles de `xpv4_retrieval.json` et des artefacts CI, produites par le code ci-dessus.
