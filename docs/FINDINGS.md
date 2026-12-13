# Ce qu'on a réellement établi (2026-12-13)

Chaque ligne renvoie à une mesure, pas à une intention. `V` = vérifié sur cette machine, `P` = chiffre publié par le dépôt, non re-couru ici.

## Résultats qui sortent du lot

1. **Gate d'éval certifiée** (`V`, #2/#35). Décision « A bat B » par certificat d'argmax exact sur marges entières
   (`omega-inference`), avec bootstrap apparié en repli. Calibration mesurée : certificat correct 100 % quand il
   se déclenche (1 erreur sur 800), abstention 25–40 % ; bootstrap sous-couvre à petit n (88,8 % à n=8 pour une
   cible de 95 %). Ce qui est nouveau : la combinaison, et le refus explicite de certifier le bruit.
2. **Puissance d'un échantillon de 8 prompts** (`V`, #36). Test exact de McNemar, 20 000 simulations :
   puissance 0,1 % pour un effet de 20 %, 1,1 % pour 30 %. À 40 prompts, 83,8 % pour 20 %. Une pratique
   très répandue (« benchmark sur 8 prompts ») n'a pas de pouvoir statistique.
3. **XENO_Q6 n'est pas un Q6** (`V`, audit). À budget de bits égal, erreur L2 relative : XENO_Q6 10,96 %
   (gaussien) / 35,80 % (outliers), 6 bits à échelle par bloc 2,19 % / 3,49 %, 4 bits naïf 9,70 %. Sur
   de vrais tenseurs (Jeeves-Small-95M) : XENO_Q6 11,4–21,7 %, 6 bits/bloc ~2,2 %. La cause est
   l'allocation des bits (4 exposant, 1 mantisse), pas l'escape path (0,02–0,07 % des poids seulement).
4. **Le kernel Q8 AVX2 branché était la version lente** (`V`, #9). `xeno_ggml_types.h` résolvait la LUT par
   `i32gather` alors que `ingemv.c` fait déjà `pshufb`. Porté et mesuré : 1,48× en intra-processus
   (0,66 → 0,98 Gweight/s), résultat bit-identique.
5. **Le sidecar ne mappe rien et re-hashe tout** (`V`, audit). Pas de `mmap`/`VirtualAlloc` : `fread` +
   `malloc`, et SHA-256 recalculé à chaque lecture, même en réutilisation. Aligner les blocs sur 64 B
   porterait Q6 à 16 bits/poids : le format disparaîtrait.
6. **Intégration llama.cpp déjà existante** (`P`). Dans `xeno-2765/integrations/llama.cpp`, pas dans
   `xeno-llamacpp` : 75,75 % de RAM, 169/169 tenseurs `memcmp == 0`, prefill 0,97×, décodage 0,41×.
   Le décodage est compute-bound à batch 1, donc réduire les octets n'aide presque pas.
7. **xeno-osfs sur Windows** (`V`, #41). Pas de driver : injection de DLL (`CreateRemoteThread`) et hook
   IAT de `CreateFileW`/`ReadFile`. Ça marche sous le lanceur (SHA-256 identiques), mais c'est le motif que
   les EDR signalent. Pas un montage, et pas une fondation pour un runtime.
8. **Hermes local** (`V`, doc officielle). Runtime llama.cpp mis à jour automatiquement par Hermes,
   déchargement après 15 min, serveur lié au process de l'app ; un type GGML maison ne survit pas.
9. **XL v0.1** (`V`, #40). 18/25 cas à tolérance relative stricte, 7 échecs ulp-level (gelu, tanh près de
   zéro) dus aux approximations fast-math. Fiable en absolu, pas en relatif près de zéro.
10. **Corpus de logs** (`V`). 20 conversations, 454 messages, 203 216 tokens ; 3 sessions = 62 % des
    tokens ; dédup ne rapporte que 0,44 %.

## Négatifs conservés

- **Ablation couche 23** (`V`) : poids réellement modifiés (Frobenius 2,88 % / 3,29 %), refus inchangé
  (0,875 → 0,875), ppl 4,6289 → 4,6260. La sélection par argmax du z-score choisit toujours la dernière
  couche ; corrigée en `--layer-range 8-20`, et n=40 prompts par défaut (table de puissance).

## Ce qui reste candidat à l'inédit (`N`), pas encore prouvé

- **Abliteration croisée par Plato's Key** (#1) : retirer du receveur une direction de refus calculée dans un
  autre modèle et transportée par la clé. Dépend du re-run en cours.
- **Transfert de direction 0.5B ↔ 95M** (#48).

Rien de tout ça n'est un « breakthrough » pour l'instant : ce sont des mesures propres, et deux négatifs
utiles. Le README ne doit rien prétendre de plus.
