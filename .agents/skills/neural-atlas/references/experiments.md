# Expériences pilotes — Neural Atlas

Ce catalogue complète la mission ; il ne rapporte aucune expérience exécutée. Les références de la skill sont `methodology.md`, `measurements.md` et `tools-registry.json`. Le pack de préparation contient aussi la mission complète dans `prompts/04_MISSION_TRUFOR_CODEX.txt`. Les références méthodologiques et statuts documentaires restent ceux du registre.

## Sommaire

- Contrat commun
- 1. Activité conditionnelle et unités rares
- 2. NP/DGP contre dispersion et permutations
- 3. NetRep et réduction de rang
- 4. Pulsar et communautés de réponses
- 5. Ripser/Persim et RTD appariée
- 6. Captum sur une cible régionale
- 7. NNsight et patching de donneurs
- 8. Holonomy : spectre d'un graphe défini
- 9. Ablations de groupes et interactions
- 10. Taylor puis chirurgie DepGraph
- 11. CP/Tucker sur une couche coûteuse
- 12. RTD-AE, branche conditionnelle

## Contrat commun

Exécuter sur le Mac cible, CPU puis MPS pour les opérations effectivement validées, sans CUDA, nouvelle bibliothèque ni installation. Vérifier les API locales avant usage. Une intégration absente reçoit un motif documenté ; les branches disponibles continuent. Chaque famille pertinente produit une analyse réelle ou une justification, sans répéter des calculs équivalents hors validation croisée.

Réutiliser modèles identifiés, prétraitement verrouillé, partitions groupées par source et activations tracées. Ajuster seuils, projections et classements sur développement ; réserver calibration et évaluation à leurs fonctions. Pour les méthodes différentiables, employer la copie en évaluation avec autograd actif, hors `inference_mode`, après vérification de parité.

Chaque preuve comprend configuration, identifiants des observations/unités, versions, backend, données brutes, incertitude et décision dans `runs/<run_id>/`. Comparer les effets de tâche par différences appariées et bootstrap des sources. Les nombres proposés ci-dessous sont des valeurs pilotes adaptables, jamais des contraintes utilisateur. Mesurer d'abord ressources et durée ; réduire ou arrêter si le coût dépasse le budget consigné. Les marges d'acceptation restent à définir avant sélection finale.

## 1. Activité conditionnelle et unités rares

**Question.** Les canaux peu actifs globalement protègent-ils certaines petites manipulations ou certains cas difficiles ?

**Entrées.** Activations d'un étage identifié, masques de développement, strates et groupes de sources.

**Pilote.** Accumuler RMS, quantiles, variance et fréquence au-dessus d'un seuil fixé sur développement. Comparer distributions globales et conditionnelles ; proposer douze canaux couvrant rareté globale, spécialisation et activité fréquente. Tester leur neutralisation sur les mêmes images, avec cible régionale et rappel par strate.

**Contrôle.** Canaux tirés dans la même couche ; intervention identité ; reparamétrisation compensée lorsqu'elle préserve effectivement la fonction. Interpréter zéros et signes selon la non-linéarité.

**Preuve.** Tableau canal × strate, effectifs indépendants, cartes exemplaires et effets signés des interventions.

**Décision/arrêt.** Protéger les candidats rares dont l'effet apparaît dans une strate reproductible. Suspendre toute conclusion de dispensabilité lorsque cette strate manque ou compte trop peu de sources.

## 2. NP/DGP contre dispersion et permutations

**Question.** La topologie des poids apporte-t-elle un classement utile après prise en compte de leur dispersion ?

**Entrées.** Poids signés, normalisations et graphe explicite d'un sous-réseau ; implémentations CPU déjà validées. DGP exige une adaptation établie aux dépendances considérées.

**Pilote.** Calculer NP et, si applicable, DGP sur les mêmes objets que normes, variance, quantiles et spectres. Comparer leurs associations aux effets d'ablations disponibles, à coût documenté.

**Contrôle.** Permuter les neurones avec réindexation cohérente des arêtes incidentes ; redistribuer les poids en conservant leur histogramme pour détruire leur organisation ; tester les rééchelles fonctionnellement compensées admissibles. Distinguer ces transformations.

**Preuve.** Définition du graphe et de la filtration, tableaux originaux/contrôles, signes conservés, gain prédictif hors des groupes de réglage.

**Décision/arrêt.** Retenir une information supplémentaire reproductible. Si la dispersion explique le signal, conserver ce résultat négatif ; sans adaptation valide, limiter explicitement la portée au sous-réseau admissible.

## 3. NetRep et réduction de rang

**Question.** Une représentation proche après alignement admet-elle une réduction exploitable ?

**Entrées.** Matrices partageant les mêmes observations, avant/après fusion ou entre modèles, avec dimensions et correspondances documentées.

**Pilote.** Ajuster sur développement une transformation autorisée par la métrique NetRep validée. Comparer sur observations tenues à part distance, spectre singulier et erreur de reconstruction pour quelques rangs proposés. Réinjecter les reconstructions dans le réseau pour mesurer leur conséquence en aval.

**Contrôle.** Projection aléatoire de dimension comparable ; identité ; comparaison sans alignement. Expliciter padding éventuel et normalisation commune. Un alignement rotatif ne fournit pas directement une liste de canaux interchangeables.

**Preuve.** Courbes rang/erreur/distance/effet forensique, séparation ajustement/mesure et coût de projection.

**Décision/arrêt.** Retenir un rang pour une modification architecturale ultérieure si sa fidélité se transfère. Arrêter si l'accord reste limité aux données d'ajustement ou masque une perte régionale importante.

## 4. Pulsar et communautés de réponses

**Question.** Des communautés stables font-elles apparaître des spécialisations ou des cas atypiques absents d'un classement d'amplitude ?

**Entrées.** Tableau de canaux décrits par réponses sur observations communes, normalisation déclarée et métadonnées de strates.

**Pilote.** Exécuter Ball Mapper dans Pulsar avec distance et recouvrement enregistrés. Proposition initiale : trois rayons et trois rééchantillonnages. Colorer par activité conditionnelle, faux positifs ou effet d'ablation déjà mesuré ; inspecter les exemples rattachés aux communautés.

**Contrôle.** Comparaison à corrélation/clustering simple ; permutation des couleurs, sans modifier la géométrie ; stabilité des appartenances aux paramètres.

**Preuve.** Exports du graphe, composition des communautés, exemples traçables et tableau de stabilité.

**Décision/arrêt.** Sélectionner quelques hypothèses d'ablations conjointes ou exemples à examiner. Si les communautés changent fortement entre réglages voisins, garder une exploration descriptive sans conclusion de supprimabilité.

## 5. Ripser/Persim et RTD appariée

**Question.** La topologie prédit-elle les conséquences d'une réduction mieux que les distances géométriques simples ?

**Entrées.** Observations identiques décrites par leurs canaux, avant/après projection ou intervention ; RTD conforme à son contrat validé.

**Pilote.** Proposer 128 observations et trois répétitions appariées. Calculer H0/H1 avec Ripser ; traiter les classes essentielles explicitement dans Persim. Calculer séparément les barcodes directionnels RTD. Comparer aux changements de distances, connectivité et effets forensiques ; identifier projection statique et nouvelle propagation.

**Contrôle.** Identité ; permutation simultanée des observations ; permutation d'une seule représentation, qui préserve ses diagrammes ordinaires mais modifie l'appariement. Confronter H0 au single linkage.

**Preuve.** Identifiants des points, matrices/conventions, barcodes, variabilité et apport prédictif de H1/RTD sur groupes distincts du réglage.

**Décision/arrêt.** Poursuivre si l'apport est stable et utile à coût comparable. Arrêter l'élargissement si cet apport disparaît ; aucune distance de diagrammes indépendants ne reçoit le nom RTD.

## 6. Captum sur une cible régionale

**Question.** Quels canaux influencent une petite manipulation ou une région de faux positifs, malgré un score image peu sensible ?

**Entrées.** Copie différentiable validée, couche choisie, région et cible scalaire explicites, référence d'activation issue du développement.

**Pilote.** Employer une attribution de couche disponible et validée dans Captum ; confronter son classement à une ablation de caractéristiques ciblée. Mesurer séparément cible régionale, score image et erreur supervisée.

**Contrôle.** Identité, remplacement par une autre référence admissible, perturbation finie des unités à gradient faible. Si la méthode intègre un chemin, examiner convergence et erreur d'intégration applicables.

**Preuve.** Attributions signées, cibles, références, paramètres numériques et correspondance avec les effets finis.

**Décision/arrêt.** Utiliser le classement pour des interventions supplémentaires si sa stabilité est suffisante. Abandonner une attribution dont le résultat dépend principalement du baseline ou de l'erreur numérique ; documenter les saturations.

## 7. NNsight et patching de donneurs

**Question.** Remplacer une activation ciblée transporte-t-il un effet local entre exemples comparables ?

**Entrées.** Donneur/receveur identifiés, régions correspondantes, site avant/après normalisation, résolution et groupe de canaux.

**Pilote.** Avec NNsight validé, capturer le donneur puis injecter les valeurs au site défini chez le receveur. Mesurer variation régionale, propagation spatiale et sortie globale. Répéter avec plusieurs couples de la même strate.

**Contrôle.** Patching identité, donneur de même régime, groupe aléatoire comparable, restauration complète ; comparer également remplacement moyen et zéro lorsque ce dernier convient au site.

**Preuve.** Matrice donneur/receveur, cartes de différences, distributions des activations injectées et journal des interventions.

**Décision/arrêt.** Retenir une hypothèse mécanistique limitée au modèle et aux couples testés. Arrêter si parité/restauration échoue ; qualifier les effets dominés par des activations hors distribution sans leur attribuer une fonction sémantique universelle.

## 8. Holonomy : spectre d'un graphe défini

**Question.** Des communautés spectrales d'activations proposent-elles des groupes d'ablation plus pertinents que les similarités locales ?

**Entrées.** Graphe symétrique pondéré de similarités non négatives entre canaux, sparsification et degrés documentés.

**Pilote.** Choisir une seule analyse spectrale disponible dans Holonomy. Définir le laplacien, par exemple $L=D-W$, puis examiner valeurs/vecteurs propres et stabilité des regroupements aux voisinages et rééchantillonnages.

**Contrôle.** Recalcul indépendant avec les primitives déjà disponibles sur un petit graphe ; vérifier sommets isolés et composantes. Comparer au degré, au clustering par corrélation et à une réassignation d'arêtes conservant les degrés.

**Preuve.** Matrice du graphe, convention du laplacien, spectres comparés et résultats d'ablations des groupes proposés.

**Décision/arrêt.** Retenir l'analyse si elle améliore la sélection hors réglage. Sinon, conserver son diagnostic descriptif. N'introduire ni holonomie ni courbure sans construction supplémentaire justifiée.

## 9. Ablations de groupes et interactions

**Question.** Deux groupes apparemment redondants deviennent-ils nécessaires lorsqu'ils sont retirés ensemble ?

**Entrées.** Groupes A/B proposés par les fiches précédentes, unité structurelle valide et perte définie.

**Pilote.** Mesurer référence, A, B et union ; calculer $I=\Delta L(A\cup B)-\Delta L(A)-\Delta L(B)$, avec $\Delta L(S)=L_S-L_{\mathrm{réf}}$. Examiner aussi rappel, faux positifs et effets par strate. Choisir les paires selon une hypothèse annoncée.

**Contrôle.** Groupes aléatoires appariés en taille/coût, intervention identité, zéro et moyenne conditionnelle appropriée. Préserver le même corpus et les mêmes seuils.

**Preuve.** Différences appariées, interaction avec incertitude groupée par source, cartes et cas de désaccord entre critères.

**Décision/arrêt.** Adapter les groupes candidats si une interaction reproductible invalide l'addition des effets individuels. Ne pas extrapoler aux combinaisons non testées ; arrêter l'exploration combinatoire quand elle ne tranche plus les hypothèses prioritaires.

## 10. Taylor puis chirurgie DepGraph

**Question.** Une sélection simple prédit-elle les suppressions tolérables et produit-elle un gain matériel ?

**Entrées.** Perte/cible de développement, portes de canaux, coûts profilés et graphe de dépendances validé.

**Pilote.** Définir précisément le score Taylor, par exemple moyenne des valeurs absolues des dérivées par porte à porte égale à un. Comparer classement et effets finis. Construire avec DepGraph, autograd actif, une copie physiquement réduite respectant les dépendances personnalisées.

**Contrôle.** Magnitude et sélection aléatoire à budget comparable ; graphe original ; comparaison à l'ablation masquée correspondante aux sites compatibles.

**Preuve.** Groupes de dépendances, correspondance des indices, reconstruction du candidat, formes, métriques forensiques et latences sans instrumentation.

**Décision/arrêt.** Retenir un candidat sur la frontière qualité/coût. Arrêter une chirurgie dont les dépendances ne sont pas vérifiées ; une réduction de paramètres sans gain mesuré reste rapportée comme telle.

## 11. CP/Tucker sur une couche coûteuse

**Question.** La factorisation d'une couche réellement coûteuse améliore-t-elle la latence complète ?

**Entrées.** Poids et activations d'une couche profilée, configuration convolutionnelle et TensorLy/TensorLy-Torch déjà opérationnels.

**Pilote.** Sur copie, proposer deux budgets de paramètres ; ajuster CP ou Tucker selon la structure compatible, d'abord sur CPU. Mesurer convergence, reconstruction des poids, erreur d'activation puis qualité de bout en bout sans récupération.

**Contrôle.** Couche originale et convolution dense utilisant les poids reconstruits depuis les facteurs ; ce dernier contrôle sépare approximation et exécution factorisée. Vérifier biais, padding, stride, dilation et groupes concernés.

**Preuve.** Rangs, initialisations, résidus de reconstruction, configuration restaurable et chronométrages complets incluant les couches supplémentaires.

**Décision/arrêt.** Retenir les facteurs qui apportent un compromis mesuré. Arrêter une décomposition instable ou plus lente ; n'ajouter une récupération par apprentissage qu'en la comparant à budget égal.

## 12. RTD-AE, branche conditionnelle

**Question.** Une contrainte RTD améliore-t-elle une réduction apprise à dimension et budget identiques ?

**Entrées.** RTD correcte, indices critiques disponibles, gradients vérifiés, données de développement et hypothèse d'intégration définie.

**Pilote.** Comparer le même autoencodeur avec et sans terme RTD, plus une projection linéaire de même dimension. Garder données, initialisations et budget d'apprentissage comparables. Mesurer reconstruction, RTD et effets forensiques sur observations tenues à part.

**Contrôle.** Différences finies hors égalités critiques ; traitement explicite des points non différentiables ; distinction entre gradient exact de la valeur et gradient modifié des auteurs.

**Preuve.** Qualification des gradients, courbes d'apprentissage, coefficients de perte, comparaison appariée et coût d'entraînement/inférence.

**Décision/arrêt.** Ouvrir cette branche seulement après validation des prérequis ; sinon consigner le blocage et poursuivre les autres fiches. Une projection ajoutée après une couche coûteuse n'en économise pas le calcul : exiger une intégration architecturale mesurée avant de conclure à une compression utile.
