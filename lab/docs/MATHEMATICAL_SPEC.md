# Representation Topology Divergence

## Entrées et échelle

On compare deux matrices de caractéristiques réelles finies, X de forme N × Cₓ et Y de forme N × Cᵧ, avec au moins deux lignes et au moins une caractéristique par matrice. Les deux listes d’identifiants doivent coïncider dans leur ordre et chaque identifiant doit être unique. Les répétitions utilisent les mêmes indices pour X et Y et pour les deux directions, tirés sans remise à chaque répétition par le générateur NumPy initialisé avec la graine indiquée. La couverture et les indices effectivement utilisés figurent dans le résultat.

On calcule les distances euclidiennes, avec la racine carrée. Chaque matrice de distances du tirage est divisée par son propre quantile 0,9 par défaut. Le quantile linéaire prend en compte tout le carré, diagonale et copies symétriques comprises. Un quantile nul donne `degenerate_scale` et un score JSON nul. Le mode `normalization="none"` utilise les distances brutes, dont le cas d’un nuage réduit à un point. Aucun epsilon ni prétraitement du réseau ne se substitue à ces conventions.

## Graphes directionnels

Soient D et E les distances après la normalisation déclarée et T la matrice D avec Tᵢⱼ = +∞ lorsque i > j.

| Mode | Sommets et poids |
| --- | --- |
| `paper` | 2N+1 sommets A, A′ et O. Le bloc A×A vaut D, A×A′ vaut T, A′×A′ vaut min(D,E). O est relié à chaque A par une arête de poids zéro. Les arêtes O×A′ sont absentes. La définition suit l’équation 1 et l’annexe A.2 de Barannikov et al. |
| `triangular` | 2N sommets. Par blocs, les poids sont [0, Tᵀ ; T, min(D,E)]. Le bloc nul est intégralement nul. La construction suit l’annexe B de Trofimov et al. |
| `legacy_repository` | 2N sommets. Dans le bloc croisé, on utilise D partout. La convention historique met ensuite à zéro les poids strictement inférieurs à la moyenne de D multipliée par 10⁻⁶, indépendamment du mode de normalisation choisi. Elle reproduit la construction et la coupure du dépôt historique. L’identité numérique avec son moteur CUDA n’a pas été testée. |

Le bloc réfléchi est la transposée du bloc croisé. La diagonale est nulle. Les arêtes de poids zéro participent à la filtration et les arêtes à +∞ sont absentes à tous les seuils finis. La filtration de cliques insère un simplexe au maximum des poids de ses arêtes. Elle conserve la précision de ses données, sous réserve de la conversion documentée en float32. Aucune clôture par plus courts chemins n’est appliquée.

Le moteur calcule l’homologie ordinaire H0 et H1 sur F₂. Il omet les intervalles de durée nulle, conserve les classes essentielles sous la forme `[naissance, null]` et n’emploie aucun plafond de filtration ni sélection d’intervalles. L’oracle indépendant traite faces puis cofaces à filtration égale et utilise ensuite l’ordre lexicographique. Les moteurs optimisés peuvent choisir d’autres représentants aux égalités. Les comparaisons de diagrammes portent sur l’appariement des bornes, et les vérifications de représentants sont séparées.

Par direction, la somme des longueurs H1 finies est calculée pour chaque tirage. Une classe H1 essentielle dans un graphe RTD complet produit l’état `failed`. La classe H0 essentielle sert de diagnostic. Le score est la moyenne des sommes directionnelles, puis des tirages. Le sous-échantillonnage indique sa couverture et le résultat est exact sur les poids numériques des observations tirées. Une RTD H1 faible décrit le graphe échantillonné. L’évaluation de la tâche forensique requiert ses propres mesures.

## Calcul numérique

- Le chemin CPU calcule les distances et la normalisation en float64. Ripser.py travaille sur des poids float32. Les arêtes finies sont stockées avec leurs indices COO explicites, y compris celles de poids zéro.
- Le chemin MPS standard emploie les différences directes de `torch.cdist`. Le noyau Metal calcule des différences directes avec accumulation FMA par voie SIMD, réduction SIMD et racine carrée. Une entrée CPU float64 est recentrée sur le premier point en float64 avant sa conversion. Les coordonnées déjà arrondies à l’entrée ne peuvent regagner la précision perdue. Les distances GPU et leurs transferts sont mesurés indépendamment du calcul de persistance.
- Le paramètre de distance `backend` et celui de persistance `persistence_backend` sont indépendants. Avec la persistance CPU par défaut, les distances MPS ou Metal passent par la normalisation et la construction NumPy, puis par Ripser.py. Le diagnostic des paires apparentes compare les appariements arête-triangle à l’oracle. Avec `--persistence metal`, le moteur de réduction exécute H₀ et H₁ sur le GPU. [Construction, bornes et contrôles du moteur Metal](TOPOLOGIE_LOCALE.md)
- La perte expérimentale Giotto-PH sélectionne sur CPU des paires finies H1 sur une filtration float32. Le raccord vérifie chaque paire d’arêtes en reconstruisant ses deux bornes. Autograd lit les valeurs dans le graphe différentiable et traverse les distances, le quantile et les minima. Le résultat est la dérivée de la branche locale lorsque l’ordre des poids et les paires restent stables. Aux égalités, PyTorch applique ses conventions de sous-gradient. L’option `freeze_x` détache uniquement la première représentation. L’expérience couvre les modes sans coupure de poids, jusqu’à 256 observations, et borne la matrice temporaire des différences MPS à 8 millions de coordonnées. Le score et la perte peuvent différer de l’arrondi entre le graphe d’autograd et la sélection float32.

## Sources

- Barannikov et al., ICML 2022, section 2 et annexe A.2. [Representation Topology Divergence](https://proceedings.mlr.press/v162/barannikov22a/barannikov22a.pdf)
- Trofimov et al., ICLR 2023, section 4 et annexe B. [Learning Topology-Preserving Data Representations](https://arxiv.org/abs/2302.00136v2)
- La comparaison au dépôt historique se fonde sur son commit `f47c99e4784173b8b43441b61f71f9d585f85d52`. Les arbres de RTD et de RTD-AE aux révisions du pack ne contiennent aucun fichier nommé LICENSE ou COPYING. L’implémentation est indépendante des sources de ces dépôts. [Référence RTD](https://github.com/IlyaTrofimov/RTD/blob/f47c99e4784173b8b43441b61f71f9d585f85d52/rtd/barcodes.py), [référence RTD-AE](https://github.com/danchern97/RTD_AE/tree/714d1b78c6afa976229a08210e3870db4c69f794)
- Les paires apparentes sont vérifiées selon leur définition algorithmique. [Zhang et al.](https://arxiv.org/abs/2003.07989)
- Giotto-PH est une dépendance locale facultative pour les arêtes critiques. [Interface](https://github.com/giotto-ai/giotto-ph/blob/v0.2.4/gph/python/ripser_interface.py), [licence AGPL-3.0](https://github.com/giotto-ai/giotto-ph/blob/v0.2.4/LICENSE)
