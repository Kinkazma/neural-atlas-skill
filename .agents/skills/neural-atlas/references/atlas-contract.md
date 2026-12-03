# Contrat de l'atlas neuronal

## Sommaire

1. Objet et identité
2. Capture et appariement
3. Mesures
4. Graphes
5. Interventions
6. Présentation
7. Acceptation

## 1. Objet et identité

L'atlas est une interface d'accès aux mesures et aux expériences. Il n'est pas
une image exhaustive de « l'information qui circule ». Les scores et graphes
représentent des objets explicitement construits. L'absence d'une mesure doit
être affichée, sans lui attribuer la valeur zéro.

Chaque objet porte un identifiant stable et ses coordonnées dans le modèle :
`model_id`, `checkpoint_sha256`, `module_path`, `call_index`, `tensor_name`,
`axis`, `unit_index` ou `group_id`. Un canal n'est identifié par son seul numéro
qu'au sein d'un module, d'un tenseur, d'un appel et d'un checkpoint précis.

Un groupe structurel d'élagage référence tous ses axes dépendants. Un même
paramètre réutilisé doit rester identifiable à travers les instances d'appel.
Une tête d'attention, une dimension de résidu et une unité MLP ne sont pas des
canaux interchangeables. Un graphe à granularité module est affiché comme tel.

Les objets résultant d'une compression conservent une table de correspondance
avec l'enseignant ; une projection apprise peut avoir une correspondance
matricielle, pas un index de canal conservé fictif.

## 2. Capture et appariement

Conserver un manifeste d'échantillons indépendant des tenseurs : identité de
l'image et de sa source, split, stratum, transformation, taille originale,
coordonnées spatiales ou token, niveau de représentation, seed et indices.
Utiliser des identifiants opaques dans l'interface si le nom de fichier n'est
pas nécessaire. Ne pas inclure de secrets ni de données distantes implicites.

Pour comparer deux matrices `[N, C1]` et `[N, C2]`, vérifier explicitement que
leurs N observations sont les mêmes dans le même ordre. Le même nombre de
lignes ne suffit pas. Déclarer la politique d'alignement entre résolutions de
couches ; un redimensionnement peut modifier géométrie et topologie.

Enregistrer dtype, backend, mode `eval/train`, état des gradients, placement
avant/après normalisation/activation, masques, réduction spatiale, sélection
des images et prétraitement. Conserver séparément les valeurs brutes et les
normalisations propres aux méthodes, avec paramètres appris sur développement.

Préférer statistiques en flux et captures ciblées. Estimer le coût avant une
capture exhaustive. L'atlas peut inspecter toutes les unités inventoriées tout
en ne stockant qu'une sélection documentée de cartes complètes.

## 3. Mesures

Un enregistrement de mesure comprend : `metric_id`, `object_id`, `run_id`,
`name`, `definition`, `population_id`, `value`, `unit`, `direction`, `normalization`,
`uncertainty`, `evidence_ids` et `provenance`.

`direction` indique le sens interprétable d'un score uniquement s'il existe.
`uncertainty` indique méthode, unité de rééchantillonnage, niveau et intervalle.
Une mesure descriptive sans intervalle a une valeur null et une raison dans
le champ d'incertitude. Un scalaire ne devient pas un pourcentage par mise à
l'échelle visuelle. Ne pas agréger activité, centralité et utilité en note
unique sans objectif, normalisation et validation documentés.

Exemples de mesures séparées : RMS brute d'un canal, fréquence au-dessus d'un
seuil défini localement, centralité dans un graphe de similarité donné, changement
de perte après ablation, changement de rappel à FPR fixé, gain de latence d'un
candidat, différence RTD sur observations appariées.

Les cartes d'activation doivent utiliser une échelle explicite et afficher les
valeurs signées lorsque pertinent. Une normalisation par carte peut faciliter
l'inspection mais masquer des amplitudes très différentes ; proposer la même
échelle entre cartes comparées et signaler toute saturation/clipping.

## 4. Graphes

Chaque graphe déclare `graph_id`, `kind`, `directed`, `node_granularity`,
`construction`, `population_id`, `threshold_policy`, `signed`, `weight_meaning`,
`edge_artifact`, `node_artifact` et `evidence_ids`.

| kind | Arête | Interprétation permise |
|---|---|---|
| `architecture` | Dépendance dans le calcul | Liaison structurelle à la granularité représentée |
| `similarity` | Similarité ou distance estimée | Association sur la population observée |
| `sensitivity` | Dérivée ou réponse locale | Sensibilité locale pour une cible/perturbation donnée |
| `intervention` | Effet d'une intervention définie | Effet mesuré dans le modèle selon le protocole |

Conserver les arêtes négatives ou documenter leur traitement. Une métrique de
centralité pour poids positifs ne s'applique pas automatiquement à des poids
signés. Pour les chemins, ne pas traiter une similarité élevée comme une grande
longueur : définir et tester la transformation. Pour les graphes déconnectés,
indiquer le calcul par composante et la convention employée.

Comparer la robustesse aux seuils/k voisins et au rééchantillonnage ; éviter de
classer les canaux avec une centralité qui provient surtout de l'architecture
des couches. Comparer, si nécessaire, à des contrôles préservant degré/couche.
PageRank et intermédiarité ne sont pas obligatoires si leur hypothèse n'est pas
adaptée. Une forte centralité dans un graphe de corrélation peut indiquer une
famille redondante, pas un relais indispensable.

## 5. Interventions

Une intervention déclare cible, population, remplacement, amplitude, emplacement,
contrôles, état de modèle avant/après et métriques de conséquence. Les remplacements
peuvent être zéro, moyenne conditionnelle, valeur témoin appariée ou reconstruction
par les autres canaux ; chacun modifie différemment la distribution.

Ne pas confondre ablation temporaire d'une activation et élagage physique.
La première teste une hypothèse dans un graphe fixe ; le second modifie le graphe,
les coûts, parfois les normalisations et la compensation disponible. Retester
les performances après suppression structurée et après toute adaptation.

Afficher l'effet individuel et, si disponible, l'effet conditionnel ou de groupe.
Conserver les interactions : deux unités chacune dispensable ne sont pas
nécessairement dispensables ensemble. La confiance d'un effet dépend du nombre
d'images indépendantes et du protocole, pas du nombre de pixels affichés.

## 6. Présentation

- Navigation modèle → couche → groupe → canal → carte spatiale.
- Sélecteurs explicites du graphe, jeu, stratum, cible, score et checkpoint.
- Vue activité × centralité, avec utilité mesurée distincte et provenance accessible.
- Panneau de preuves : définition, échantillon, contrôles, incertitudes, commande.
- Comparaison des modèles par sorties, interventions et correspondances d'unités.
- Vues topologiques avec filtration, dimension, convention, sous-échantillon,
  barcodes, classes essentielles et moteur effectif.
- Filtre d'affichage sans mutation du modèle. Export d'une hypothèse d'ablation
  dans une configuration séparée ; aucune suppression par un clic de masquage.
- Résultats synthétiques marqués au niveau du run, du panneau et de la figure.
- Chargement progressif, limites de volume annoncées et export de tables exactes.

## 7. Acceptation

Le premier test utilise un réseau jouet et des observations synthétiques. Une
deuxième validation utilisera des captures TruFor effectives. La réussite de la
première ne valide pas la seconde. Vérifier IDs, valeurs, unités, liens de
preuve, séparation des graphes et absence de mutations cachées. Mesurer aussi
la taille de l'export et le temps de chargement sur une taille représentative.

Les schémas JSON fournis cadrent le premier format ; les faire évoluer avec
`schema_version` et une migration explicite, sans casser silencieusement les
exports existants. Les contraintes scientifiques restent plus fortes que la
simple validation syntaxique d'un JSON.
