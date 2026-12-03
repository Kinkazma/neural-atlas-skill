# Mesures et interprétations

## Activité

Mesurer séparément amplitude (RMS, quantiles, valeurs extrêmes), fréquence
relative à un seuil documenté, variance, signe et répartition spatiale. Employer
des strates : authentiques, manipulées, petites régions, types d'opérations,
compression et cas limites. La sparsité de ReLU n'a pas la même interprétation
que la proximité de zéro de GELU ou d'une représentation normalisée.

Pour des unités reliées linéairement, multiplier une activation par une constante
et compenser dans le poids suivant peut laisser la fonction inchangée. Une
norme brute n'est donc pas un ordre universel d'importance. Contrôler les
normalisations, calculer des mesures relatives à la couche et vérifier par
intervention. Une fréquence faible sur le corpus ne signifie pas une utilité
faible sur une classe rare ou une distribution non représentée.

## Centralité

Définir le graphe avant la métrique. Pour un graphe d'architecture dense, de
nombreux canaux ont la même connectivité ; la centralité peut simplement
répliquer la place de la couche. Pour un graphe de similarité, une unité centrale
peut être un représentant d'un groupe redondant. Pour un graphe de sensibilité,
les poids dépendent de l'échelle et de la cible. Documenter le sens des arêtes,
le traitement des signes, la transformation poids→longueur et les composantes.

Évaluer la stabilité au rééchantillonnage et aux seuils. Comparer les classements
à l'activité, au degré et aux coûts. Une visualisation persuasive ne remplace
pas la validation des hypothèses portées par ses arêtes.

## Importance fonctionnelle et interventions

Captum fournit des algorithmes d'attribution ; NNsight facilite les interventions.
Une attribution dépend de sa cible, de son baseline et de ses hypothèses.
Compléter les gradients avec des perturbations lorsque saturation ou non-linéarité
les rendent insuffisants. Décrire la cible scalaire : perte masquée, score image,
agrégat spatial, sortie locale, classe de faux positifs, etc.

Conduire une ablation par groupe lorsque les dépendances structurelles le
nécessitent. Comparer suppression individuelle, suppression conjointe et
suppression conditionnelle après retrait d'un groupe corrélé. Employer des
groupes aléatoires appariés en taille/coût comme contrôles. Tracer le signe des
effets : une diminution des faux positifs avec perte de rappel n'est pas une
amélioration générale tant que l'objectif n'est pas fixé.

Le patching peut produire des états hors distribution. Préférer des témoins
appariés lorsque disponibles, comparer plusieurs remplacements et relever
l'écart de distribution. Un effet d'intervention décrit le comportement du
réseau manipulé ; il ne suffit pas à prouver une causalité dans la génération
des images ou une fonction sémantique universelle du canal.

## Poids, rang et géométrie

Étudier normes, spectres, rang effectif, conditionnement et compressibilité par
reconstruction sur développement. NetRep doit être configuré avec la classe
de transformations autorisées. Une mesure géométrique autorisant des rotations
n'implique pas l'interchangeabilité de canaux individuels pour un élagage.
Une projection de rang réduit peut préserver une représentation tout en
nécessitant une modification de graphe supplémentaire pour gagner du temps.

Neural Persistence et Deep Graph Persistence sont des diagnostics de graphes
pondérés. Les adapter aux convolutions, paramètres partagés, résidus et attention
exige une définition de graphe, pas seulement un reshape des poids. Comparer
aux statistiques de distribution et contrôles de permutation avant de conclure
à une information spécifique de topologie. Les signes et le contexte d'activation
peuvent disparaître dans une filtration par poids absolus.

## Topologie et RTD

Définir ce qui constitue un point : image, patch, position spatiale ou canal.
Les nuages « canaux comme points » et « positions comme points, canaux comme
coordonnées » répondent à des questions différentes. Après élagage de canaux,
la seconde construction préserve naturellement la correspondance des observations.
La première change le nombre de points et ne remplit pas directement le contrat RTD.

La persistance H0 est étroitement liée à la connectivité multiscalaire et au
single linkage ; mesurer ce que H1 ajoute face aux comparaisons simples. Une
longue barre est persistante relativement à une filtration donnée, sans garantie
de pertinence pour la tâche. La RTD n'est pas une perte forensique ni une mesure
de toute l'information du réseau. Les diagrammes indépendants peuvent être
identiques alors que les correspondances de points ont changé.

Pour Persim, traiter explicitement les classes infinies au lieu de laisser la
bibliothèque les ignorer silencieusement. Pour RTD, suivre la référence dédiée.
Ne pas standardiser les matrices candidates indépendamment sans préciser que
cela change les géométries comparées. Étudier la sensibilité aux conventions.

## Coût et décision

Mesurer coût du modèle et coût de l'analyse séparément. Le coût d'une suppression
est celui du graphe recompilé/exporté réellement exécuté. Un masque de zéros,
une baisse de paramètres ou de FLOPs ne prouve pas une réduction de latence.
Comparer latence complète, mémoire et qualité au backend visé, avec échauffement,
synchronisation et plusieurs répétitions. Rapporter les compromis et les
incertitudes plutôt qu'un score unique arbitrairement pondéré.
