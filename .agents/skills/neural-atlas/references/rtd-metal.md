# RTD sur Apple Silicon — cahier des charges scientifique et technique

## Sommaire

1. Objectif et limite de la première livraison
2. Ce qui a été vérifié dans les sources
3. Contrat mathématique à figer avant l'optimisation
4. Jeux de validation obligatoires
5. Chaîne CPU puis Metal
6. Benchmark de décision
7. RTD-AE : extension séparée
8. Interface et preuves à livrer
9. Provenance et références


État : préparation documentaire, 27 novembre 2026. Aucun résultat de calcul RTD, test MPS, benchmark ou portage n'a été exécuté pendant cette préparation. Les prescriptions ci-dessous sont des exigences de développement ; les capacités effectivement disponibles devront être établies sur le Mac cible.

## 1. Objectif et limite de la première livraison

Créer un module `rtd_metal` utilisable par Neural Atlas pour comparer des représentations appariées de réseaux neuronaux. La livraison doit fournir une définition mathématique versionnée, une référence CPU vérifiée et un chemin accéléré explicitement décrit. Un calcul des distances sur MPS suivi d'une persistance CPU doit être présenté comme **hybride distances-MPS/persistance-CPU**, jamais comme une homologie persistante exécutée sur GPU.

L'objectif de développement peut ensuite couvrir les noyaux Metal de persistance qui dominent réellement le temps mesuré. Cette extension reste soumise à la validation de ses résultats et à un gain mesuré sur les charges pertinentes. L'existence de la référence CPU n'autorise pas à déclarer achevée une implémentation de persistance Metal qui n'existe pas.

Ce travail porte sur la RTD de Barannikov et al. ; une distance de Bottleneck entre deux diagrammes indépendants n'en constitue pas une implémentation. Le résultat mesure une propriété des représentations échantillonnées. Il ne prouve ni conservation de la tâche forensique ni équivalence fonctionnelle des réseaux.

## 2. Ce qui a été vérifié dans les sources

### 2.1 Définition publiée

Le papier ICML 2022 compare deux nuages de même cardinalité et de dimensions éventuellement différentes, avec correspondance point à point. Sa construction passe par un graphe auxiliaire et un R-Cross-Barcode. La convention courante du score est la demi-somme des sommes de longueurs des intervalles de dimension 1 dans les deux directions. Le protocole publié normalise les distances par leur quantile 0,9 et répète le calcul sur des sous-échantillons appariés. Les valeurs suggérées de 500 observations et dix répétitions sont des paramètres expérimentaux, pas une condition mathématique ni une garantie de précision. La propriété théorique concernant tous les degrés suppose l'annulation des divergences dans **tous** les degrés requis, pas uniquement du score H1. [R1]

### 2.2 Différence entre présentation mathématique et code historique

Le fichier `rtd/barcodes.py`, figé au commit indiqué dans [R2], utilise par défaut une construction dense à 2n sommets, avec bloc supérieur gauche nul, blocs croisés issus de la première matrice et bloc inférieur droit égal au minimum élément par élément. L'option `fast` remplace une moitié triangulaire par l'infini. Le code normalise chaque matrice par le quantile calculé sur **tous** ses éléments, diagonale comprise, puis annule les poids inférieurs à `mean(Dx) × 10^-6`. `rtd1` symétrise ; `rtd` moyenne plusieurs tirages communs. Le calcul GPU des distances utilise explicitement du float64 et des appels CUDA. [R2]

**Prescription :** distinguer un mode `paper` d'un mode `legacy_repository`. Ne prétendre à leur équivalence qu'après un argument mathématique documenté et des comparaisons ciblées. Tester séparément les barcodes, le score H1 et, si demandé, les degrés supérieurs. Un accord sur un scalaire moyen ne valide pas tout le formalisme.

### 2.3 RTD-AE

Le dépôt RTD-AE fige un environnement ancien, incluant PyTorch CUDA et un fork `RipserZeros`. [R3] Son module de perte détache la matrice pour obtenir des appariements de simplexes, puis reconstruit les valeurs critiques à partir de tenseurs suivis par autograd. Il propose une troncature `card`, plusieurs modes et un routage de gradients via `immovable`. [R4] Ces choix doivent être distingués du score exact. L'article présente aussi des modifications de l'optimisation, dont le contournement du minimum et le lissage des gradients ; ces directions de mise à jour ne doivent pas être confondues avec le gradient ordinaire de la seule valeur numérique RTD. [R5]

### 2.4 Moteurs et Apple

Ripser.py accepte une matrice précalculée et expose des cocycles ; son API documentée ne fournit pas directement le contrat `pairs` attendu par RTD-AE. [R6] Giotto-PH expose désormais `return_generators=True`, avec les arêtes critiques des intervalles ; cette option exclut `collapse_edges=True`. Son interface convertit les poids transmis au moteur en float32. Il constitue donc un candidat CPU pour les indices critiques, avec un adaptateur à tester. [R7]

Ripser++ répartit déjà certaines opérations entre CPU et GPU ; sa dépendance CUDA n'est pas une nécessité mathématique de RTD. [R8] PyTorch MPS ne prend pas en charge float64. [R9] Les interfaces `torch.mps.compile_shader` et MLX `fast.metal_kernel` existent, mais leur présence sur le Mac et les opérations particulières à employer doivent être vérifiées. [R10–R11]

## 3. Contrat mathématique à figer avant l'optimisation

Créer `docs/MATHEMATICAL_SPEC.md` puis des fixtures correspondant exactement à ce contrat.

Pour lever toute ambiguïté d'implémentation, une convention triangulaire à vérifier est la suivante. Soient D et E les deux matrices après normalisation déclarée ; poser T(i,j)=D(i,j) pour i≤j et +∞ pour i>j. Construire M=[[0,Tᵀ],[T,min(D,E)]], avec diagonale nulle. Le bloc 0 désigne n×n zéros, et non une identité. La convention correspond au sens triangulaire de l'annexe B de [R5] et de l'option `fast` de [R2]. La présentation [R1] emploie aussi une convention d'ordre triangulaire à rapprocher explicitement de celle-ci. Dans le mode historique dense, remplacer T par D. Une troisième construction avec sommet cône n'est utile que comme contrôle de conformité.

Pour une direction et un ensemble de points fixé, s(D,E)=Σ(d−b) sur les intervalles H1 retenus par la définition. La symétrisation proposée est (s(D,E)+s(E,D))/2 ; sa moyenne sur les tirages utilise les mêmes indices appariés dans les deux directions. Sauvegarder les s directionnels avant toute agrégation. Les classes H0 de durée nulle peuvent être supprimées de l'affichage ; une classe H0 essentielle liée à l'homologie non réduite n'entre pas dans le score H1.

| Élément | Exigence |
|---|---|
| Observations | Deux ensembles d'identifiants strictement identiques et dans le même ordre ; dimensions de caractéristiques libres. |
| Distances | Euclidiennes par défaut ; séparer la distance de son carré. Une filtration sur les distances au carré change les longueurs des intervalles. |
| Prétraitement | Déclarer centrage, normalisation des canaux, réduction préalable et convention spatiale. Aucun prétraitement implicite. |
| Normalisation | Décrire le domaine du quantile, l'interpolation et son application par sous-échantillon. Le mode legacy inclut la diagonale ; tout autre choix a un identifiant distinct. |
| Zéros | Zéro structurel conservé. Une arête de poids zéro n'est pas une arête absente. |
| Infini | Absence d'arête à toute échelle finie. Ne pas remplacer par une constante arbitraire. |
| Filtration | Valeur du simplexe égale au maximum de ses arêtes ; conserver la règle faces avant cofaces en cas d'égalité. |
| Homologie | Coefficients F2 explicitement fixés pour la première version. |
| Dimensions | Calcul H1 principal et H0 diagnostic. H2 uniquement sur demande motivée et budget séparé. |
| Agrégation | Exporter les deux scores directionnels, leur convention de combinaison et les résultats par tirage. |
| Troncature | Une borne de filtration ou une sélection top-k doit être signalée comme approximation, sans emprunter le nom du score complet. |
| Classes essentielles | Exposer leur nombre et la politique adoptée. Ne jamais retirer toutes les classes infinies sans vérifier leur signification. |

La matrice auxiliaire n'est pas une matrice métrique ordinaire. **Ne pas lui appliquer une clôture par plus courts chemins** : les chemins de poids nul font partie de la construction. Un tel remplacement pourrait effacer la structure étudiée.

La normalisation par un quantile nul doit produire un état explicite `degenerate_scale`. Éviter une addition automatique d'epsilon qui introduirait une nouvelle convention non déclarée. Prévoir un mode non normalisé, distinct, pour les expériences de collapse et les exemples théoriques. Pour les nuages entièrement constants, la RTD normalisée n'est pas définie par le simple quotient historique.

## 4. Jeux de validation obligatoires

Toutes les fixtures sont générées localement avec graine et coordonnées sauvegardées ; aucune valeur attendue n'est inventée dans ce dossier.

1. **Identité :** même nuage irrégulier dans les deux entrées ; absence d'intervalles positifs selon la convention choisie, à tolérance explicitée.
2. **Isométries :** translation et transformation orthogonale ; invariance attendue des distances. Une permutation des colonnes est un cas particulier.
3. **Échelle :** dilatations isotropes indépendantes positives dans le mode normalisé ; vérifier séparément le comportement du mode brut.
4. **Permutation commune des lignes :** permuter simultanément les deux représentations, les identifiants et leurs groupes ; invariance du résultat, avec reconstruction correcte des indices critiques.
5. **Permutation d'une seule entrée :** utiliser un nuage irrégulier sans symétrie évidente ; vérifier que le protocole est sensible à la rupture de correspondance. Ne pas exiger un score positif pour toute permutation de tout nuage.
6. **Exemples topologiques :** points alignés, clusters, carré, cercle irrégulier et boucle déformée ; conserver les coordonnées, les distances et les barcodes directionnels.
7. **Collapse contrôlé :** représentation remplacée par un point, en mode sans normalisation ou avec une échelle définie explicitement ; confronter les propriétés théoriques aux conventions de persistance réduite/non réduite.
8. **Dégénérescences :** doublons, distances nulles, égalités, quasi-égalités, quelques points, nuage constant, quantile nul, valeurs NaN/inf dans les caractéristiques et entrée vide.
9. **Matrices non métriques :** vérifier le traitement d'une filtration de graphe précalculée ; préserver explicitement les arêtes de poids zéro dans les formats creux.
10. **Formulations :** comparer `paper`, `legacy_repository` et `fast` sur les mêmes observations ; documenter les accords, écarts et domaines où ils sont établis.
11. **Moteurs :** comparer deux moteurs indépendants lorsque possible sur de petites fixtures. Une référence CPU calculant en float64 les distances mais passant en float32 pour la persistance ne doit pas être étiquetée « float64 intégral ».
12. **Régressions spécifiques :** conserver tout contre-exemple trouvé pendant le portage. Un résultat négatif sur une invariance attendue doit bloquer le label de conformité concerné.

Sur les cas sans égalités, comparer les barcodes par appariement optimal avec une tolérance qui dérive de l'erreur sur les poids, plutôt que par ordre de sortie. Sur les cas avec égalités, les représentants et les paires peuvent varier tout en donnant le même diagramme. Tester séparément égalité du diagramme, adéquation des valeurs critiques et cohérence des gradients.

## 5. Chaîne CPU puis Metal

### Étape A — référence CPU minimale

Implémenter le contrat et les adaptateurs de backend. Préférer les moteurs établis aux réécritures improvisées de l'homologie persistante. Si un oracle indépendant double précision manque, utiliser un petit calcul explicite correctement borné ou un backend de validation déjà disponible, en conservant son identité et ses limites ; ne pas importer automatiquement une nouvelle pile lourde.

Séparer les tests de précision en trois comparaisons : distances CPU float64 contre CPU float32 ; distances CPU float32 contre MPS float32 ; persistance sur des matrices d'entrée identiques. Cette séparation permet de distinguer une erreur de calcul des distances d'une erreur de réduction topologique.

Inclure des points très proches après une grande translation commune. La formule
matricielle `||x||² + ||y||² − 2 x·y` peut subir une annulation numérique en float32 ;
un simple écrêtage des distances négatives à zéro ne rétablit pas les distances
perdues. Comparer à une référence par différences directes en précision suffisante,
vérifier la diagonale et les quasi-doublons, puis justifier toute stratégie de
centrage/calcul par blocs. Si un centrage commun est une optimisation numérique
préservant la distance exacte, enregistrer tout de même son implémentation et
ses erreurs mesurées. Ne pas transformer un seuil d'arrondi hérité du mode legacy
en une correction universelle silencieuse.

### Étape B — prototype hybride réellement chronométré

Garder les activations et les distances denses sur MPS lorsque cela aide. Mesurer les coûts de quantile, assemblage, conversion, synchronisation et persistance CPU. Conserver un retour CPU explicite si une opération n'est pas prise en charge. Chaque résultat doit indiquer les dispositifs utilisés par étape ; un repli silencieux invalide le benchmark GPU.

PyTorch est le premier candidat afin d'éviter des conversions supplémentaires avec TruFor. MLX est une alternative à comparer si une opération ou un noyau en bénéficie ; l'ajout d'un second framework n'est pas un objectif en soi. La mémoire unifiée ne dispense pas de mesurer les conversions et synchronisations imposées par les bibliothèques.

### Étape C — noyaux Metal de persistance, si le profil le justifie

Avant chaque noyau, écrire ses entrées, ses invariants, son ordre d'égalité et ses sorties. Candidats : construction implicite de filtration, recherche de paires apparentes, compactage et traitement par lots. Conserver la réduction résiduelle sur CPU si cela reste plus efficace. Ne pas reprendre comme prévision de performance les accélérations publiées sur NVIDIA.

Ne pas matérialiser systématiquement tous les triangles. Avec n=500 observations, la construction à 2n sommets compte 1000 sommets ; le graphe complet aurait 166 167 000 triangles. La matrice dense n'est donc pas la seule source de consommation mémoire. Ces valeurs sont une borne combinatoire illustrative, pas une estimation de la taille effectivement traitée par un moteur optimisé.

### Étape D — livraison déclarative

Fournir une matrice de capacités avec au moins : `cpu_reference`, `mps_distances`, `metal_filtration`, `metal_apparent_pairs`, `cpu_residual_reduction`, `differentiable_loss`. Chaque ligne porte `implemented`, `tested`, `unsupported`, `blocked` ou `not_implemented`, accompagnés de preuves. Une étape manquante reste visible.

## 6. Benchmark de décision

Débuter par n=32, 64, 128, puis 256 et 500 uniquement si la mémoire le permet. Croiser quelques dimensions de caractéristiques représentatives de TruFor, pas seulement des nuages 2D. Utiliser les mêmes indices pour tous les candidats. Mesurer plusieurs exécutions après échauffement et séparer temps de compilation, temps froid, temps chaud et temps complet.

Le chronométrage MPS doit synchroniser les opérations avant et après la zone mesurée. Enregistrer : modèle exact du Mac, RAM, macOS, versions, nombre de threads CPU, dtype par étape, échauffement, répétitions, médiane, dispersion, mémoire maximale observée et taille des données. Ne pas inclure une capture exhaustive des activations dans la latence d'inférence du modèle destiné au produit.

Choisir le backend automatique selon des seuils issus de ces mesures. Le choix reste reproductible et forçable. « GPU disponible » ne signifie pas « GPU le plus rapide ».

## 7. RTD-AE : extension séparée

Définir d'abord une perte différentiable exacte, à appariements localement stables, puis les variantes publiées d'optimisation sous des noms distincts. Le moteur de persistance peut retourner sur CPU les indices critiques ; les valeurs correspondantes sont ensuite rassemblées dans les tenseurs avec autograd. La différentiation ne nécessite pas que toute la réduction combinatoire soit réalisée sur GPU.

Pour Giotto-PH, traduire `gens` vers le contrat local, sans supposer que ses indices ont le même ordre que `pairs` de RipserZeros. Désactiver l'effondrement des arêtes lorsque les générateurs sont requis. Vérifier que les arêtes sélectionnées redonnent exactement les naissances et morts annoncées.

Tests supplémentaires : différences finies sur cas génériques sans égalités ; accumulation correcte quand plusieurs intervalles partagent une distance ; comportement explicite sur égalités ; teacher figé ; séparation du gradient par direction ; comparaison CPU/MPS ; effet de la troncature. Un contournement du minimum constitue un gradient modifié et ne doit pas être exigé de passer un test de gradient exact de la valeur avant modification.

Préciser également si le gradient traverse le centrage, le calcul de distances,
le quantile de normalisation et les opérations de minimum. Détacher les indices
combinatoires n'autorise pas à détacher toutes les valeurs de la perte. À l'inverse,
une normalisation volontairement traitée comme constante doit définir une variante
de gradient et être testée selon ce contrat, pas présentée comme la dérivée exacte
de la normalisation dépendant du student. Conserver les normalisations et valeurs
critiques utilisées par le test de différences finies.

Une projection après une couche large peut réduire la représentation stockée sans réduire le calcul de cette couche. L'intégration à la compression de TruFor devra démontrer la modification du graphe exécuté ou une distillation qui retire effectivement le calcul amont.

## 8. Interface et preuves à livrer

Proposer une API stable avant de coder les accélérations, par exemple `compare_representations(X, Y, sample_ids, config)`. Il s'agit d'un contrat à créer, pas d'une API existante.

Le résultat contient : version de définition, convention de normalisation, graine, indices exacts ou leur artefact, scores directionnels, barcodes, classes essentielles, dtypes, moteurs par étape, précision mesurée, limites, temps et mémoire. Les tenseurs restent dans des artefacts ; l'agent reçoit des chemins et des résumés bornés.

Livrables minimaux : `MATHEMATICAL_SPEC.md`, `BACKEND_STATUS.json`, fixtures immuables, rapport de conformité, benchmark machine, contrat API, tests exécutés, traces de toute erreur non résolue et dossier de transmission pour la phase Neural Atlas.

## 9. Provenance et références

Ne pas redistribuer de source provenant des dépôts RTD et RTD-AE tant qu'une licence applicable n'a pas été identifiée : les métadonnées GitHub consultées renvoient `license: null`. Cela n'est pas une conclusion juridique exhaustive ; le contrôle local devra rechercher les mentions pertinentes au commit retenu. Les articles et les fichiers peuvent être référencés. Giotto-PH annonce AGPLv3 ; séparer son statut de dépendance de recherche de toute décision de distribution du produit.

- **R1** — Barannikov et al., ICML 2022 : https://proceedings.mlr.press/v162/barannikov22a/barannikov22a.pdf (sections 2.2–2.4 et annexe A).
- **R2** — RTD, code de référence figé : https://github.com/IlyaTrofimov/RTD/blob/f47c99e4784173b8b43441b61f71f9d585f85d52/rtd/barcodes.py ; blob `d045703bc033c27e1ef4b57d076d6063ab9fd3d1`.
- **R3** — Dépendances RTD-AE : https://github.com/danchern97/RTD_AE/blob/714d1b78c6afa976229a08210e3870db4c69f794/requirements.txt.
- **R4** — Perte RTD-AE : https://github.com/danchern97/RTD_AE/blob/714d1b78c6afa976229a08210e3870db4c69f794/src/rtd.py ; blob `d73d712fbc632d5df1f15cae5032b96e8d705c27`.
- **R5** — Trofimov et al., ICLR 2023 : https://arxiv.org/pdf/2302.00136 ; version v2 datée du 15 février 2023, notamment section 4 et annexes B et I.
- **R6** — API Ripser.py : https://ripser.scikit-tda.org/en/latest/reference/stubs/ripser.ripser.html.
- **R7** — Interface Giotto-PH : https://github.com/giotto-ai/giotto-ph/blob/21397fcefe2164f3f95f2c34ed494d7946e31998/gph/python/ripser_interface.py ; blob consulté `87aefeb3a0a500cdb8b5fc2a376a0afeb74a2d59` ; licence https://github.com/giotto-ai/giotto-ph.
- **R8** — Ripser++ : https://github.com/simonzhang00/ripser-plusplus ; publication https://arxiv.org/abs/2003.07989.
- **R9** — PyTorch MPS et précision : https://docs.pytorch.org/docs/2.15/notes/mps.html.
- **R10** — Compilation Metal PyTorch : https://docs.pytorch.org/docs/2.15/generated/torch.mps.compile_shader.html.
- **R11** — Noyaux MLX : https://ml-explore.github.io/mlx/build/html/dev/custom_metal_kernels.html ; mémoire unifiée https://ml-explore.github.io/mlx/build/html/usage/unified_memory.html.

Les numéros de version visibles dans les documentations sont ceux consultés, pas une recommandation d'imposer ces versions à l'environnement de TruFor. Détecter les versions réellement installables, puis figer celles validées localement.
