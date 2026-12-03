# Routage des outils

Le registre `tools-registry.json` est documentaire. Le statut réellement utile
est celui du laboratoire dans `state/TOOLS_STATUS.json`, appuyé par des preuves.
Ne pas traiter une version citée comme une version installée ou compatible.

| Question | Première voie | Complément motivé |
|---|---|---|
| Quels tenseurs sont produits ? | PyTorch, TorchLens si validé | NNsight pour interventions |
| Quelle contribution à une cible ? | Captum, ablations contrôlées | NNsight pour patching complexe |
| Quelles représentations se ressemblent ? | Covariance, rang, NetRep | RTD pour structure appariée |
| Quelle structure topologique ? | Ripser/Persim CPU | Pulsar pour exploration ; RTD pour comparaison |
| Que suggèrent les poids ? | Spectres et normes | Neural/Deep Graph Persistence avec définition de graphe |
| Quelle géométrie avancée ? | Calcul indépendant simple | HolonomyLib, une hypothèse précise à la fois |
| Comment retirer les groupes ? | Torch-Pruning/DepGraph | Règles personnalisées et validation d'architecture |
| Comment réduire le rang ? | SVD, TensorLy | TensorLy-Torch pour couches factorisées |
| Comment examiner les résultats ? | Atlas commun, tables et cartes | Sigma/Graphology ; ChannelExplorer après qualification |
| Comment accéder aux APIs ? | Documentation primaire, Context7 | Sources de la version installée |
| Comment accélérer RTD ? | Profil CPU et MPS | Noyaux Metal ciblés ; MLX si gain concret |

NNsight et sa skill forment une famille ; Ripser et Persim une autre ; TensorLy
et TensorLy-Torch une autre. Les lignes distinctes du registre représentent
leurs dépendances et tests, pas une invitation à répéter toutes les analyses.

Pulsar courant doit être installé selon sa distribution actuelle, vérifiée.
Jupyter Server MCP expose des fonctions enregistrées ; vérifier séparément tout
accès à un kernel. Le MCP de provenance précédemment attribué à HolonomyLib
n'est pas attesté dans la version consultée. Ne pas l'inventer dans l'intégration.

Les anciens environnements RTD, RTD-AE et persistance des poids ne sont pas un
socle Python moderne prêt à installer. Conserver les références et développer
les adaptateurs nécessaires. Consulter les licences avant toute redistribution.

Tous les outils retenus restent traçables. Pour une campagne complète, chaque
famille pertinente produit une observation réelle ou une raison documentée de
report/inapplicabilité. Une bibliothèque en échec ne bloque pas les autres.
