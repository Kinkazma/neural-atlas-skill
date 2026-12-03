# Validation scientifique et décisions

## Sommaire

1. Cohortes et fuites
2. Métriques et incertitudes
3. Profiling
4. Compression
5. Couverture et transmission

## 7. Cohortes et prévention des fuites

Séparer au minimum développement de la méthode, sélection/calibration et évaluation réservée. Les donneurs, quasi-doublons, versions recompressées et images issues d'une même source restent dans le même groupe. Aucun masque ou score du test final ne pilote choix des canaux, rangs, seuils ou hyperparamètres.

Consigner les recouvrements entre apprentissage, développement et test. Un résultat sur des exemples déjà consultés reste rétrospectif.

Échantillonner les activations par image et par région, avec des strates manipulée/authentique/bordure et des cas difficiles. Utiliser les masques de développement pour l'analyse supervisée est admissible ; cette sélection doit être annoncée. Les pondérations de l'échantillonnage exploratoire ne doivent pas être prises pour la fréquence naturelle des situations.

## 8. Mesures forensiques et incertitude

Évaluer séparément : localisation pixel, détection image, accord enseignant/étudiant et coût. Conserver trois lignes de base : TruFor avec tête officielle, TruFor avec score commun, Mini avec score commun. Les deux dernières isolent davantage le changement de réseau à règle de décision identique ; la première renseigne sur le produit original.

Rapporter F1/IoU macro par image manipulée valide, micro complémentaire, rappel, faux positifs sur régions authentiques, AUROC/AP avec leurs conventions et rappel à FPR image fixé. Traiter explicitement cartes vides, masques ignorés, régions invalides et dénominateurs nuls. Une similarité Dice avec TruFor ne remplace pas l'exactitude contre annotation.

Choisir les seuils sur la calibration uniquement, puis les verrouiller pour l'évaluation. Évaluer la qualité de calibration séparément si un score est présenté comme une probabilité. Pour un faible FPR visé, rapporter le nombre d'images authentiques indépendantes et l'incertitude ; zéro faux positif observé ne prouve pas un risque nul. Ne pas promettre un FPR inférieur à la résolution statistique du corpus.

Le bootstrap est apparié entre modèles et groupé au niveau des sources connues, stratifié si pertinent par collection. Le bootstrap sur des millions de pixels donnerait une précision artificielle. Lorsque plusieurs hypothèses sont explorées, garder un registre et distinguer exploration de confirmation ; utiliser corrections ou test réservé pour les conclusions retenues.

Une phrase comme « 98 % des performances » est interdite sans numérateur, dénominateur, métrique, seuil et population. Ne pas reprendre le rapport « 6 % vers 60 % » comme effet causal de l'élagage. Les anciennes valeurs ne deviennent locales qu'après une mesure traçable.

## 9. Profiling et comparaison des systèmes

Trois contextes distincts : CPU de référence, laboratoire PyTorch/MPS et environnement réellement utilisé par SHERLOQ. Déterminer ce dernier en lisant le code local ; ne pas supposer WebGPU, ONNX ou un service Python particulier.

Séparer chargement, décodage, prétraitement, inférence, extraction, transfert et affichage. Synchroniser explicitement MPS autour des intervalles chronométrés. Retirer hooks, logging d'activations et outils d'attribution du benchmark de production. Noter précision, threads, dimensions, résolution, état thermique, alimentation, ordonnancement et concurrence.

Faire échauffement puis répétitions avec ordre alterné ou randomisé des modèles pour limiter les effets systématiques. Rapporter médiane et quantiles par catégorie de taille, mémoire et erreurs numériques ; enregistrer traces brutes. Une baisse des FLOPs ou des paramètres n'est pas une preuve de baisse de latence. Une différence de GPU, de backend ou de précision n'est pas attribuée à l'élagage seul.

## 10. Progression vers la compression

1. Répliquer et profiler les modèles gelés.
2. Cartographier les modules et collecter des statistiques bornées.
3. Produire hypothèses et contrôles par activité, géométrie, poids et topologie.
4. Vérifier ces hypothèses par interventions ciblées.
5. Construire des candidats de réduction à budget comparable : importance de Taylor, groupes redondants, stratégie topologique, factorisation de rang réduit.
6. Appliquer la chirurgie avec Torch-Pruning ou règles propres aux modules ; maintenir les dépendances résiduelles, têtes et normalisations.
7. Évaluer une version sans réentraînement puis, si nécessaire et autorisé par le budget, une récupération par distillation/ajustement sur développement seulement.
8. Comparer la frontière de Pareto performance/latence/mémoire et valider un petit nombre de candidats sur l'ensemble réservé.

Isoler autant que possible les facteurs : canaux, attention, fusion, tête de décision, précision et backend. Commencer par des ablations architecturales unitaires ; les combinaisons sont étudiées ensuite. Une amélioration provenant d'une recalibration doit être rapportée séparément de celle provenant du réseau.

## 11. Artefacts, couverture et critères d'arrêt

Tous les chemins de transmission sont relatifs à `ATLAS_ROOT`. L'état minimal comprend `state/SESSION_STATE.json`, `state/HANDOFF.md`, `state/TOOLS_STATUS.json` et `state/DECISIONS.md`. Une conversation reprend cet état, contrôle les empreintes puis continue la prochaine étape réalisable.

Chaque run possède : identifiant, hypothèse, commandes exactes, commit, environnement, identités du modèle et du corpus, graine, configuration, ressources utilisées, résultats, incertitude, durée, statut et prochaine décision. Le journal n'est pas réécrit pour éliminer un échec.

Chaque outil retenu reçoit un statut : installé et testé, intégré, utilisé sur un sous-problème réel, non applicable avec motif, indisponible, ou différé. Une famille scientifique doit être réellement explorée lorsqu'elle est disponible et pertinente. Répéter un calcul équivalent dans plusieurs bibliothèques n'est nécessaire que pour la validation ou la comparaison des implémentations.

Arrêter ou réduire une expérience si son coût dépasse le budget, si la mémoire sature, si l'estimation n'est pas stable, ou si deux essais raisonnables établissent une incompatibilité non résolue. Poursuivre les branches indépendantes. Un RTD CPU validé permet de progresser même si Metal reste indisponible.

La campagne aboutit à un atlas navigable relié aux preuves, un dossier de mécanismes observés et d'incertitudes, des résultats négatifs conservés et une stratégie de réduction justifiée. Une explication exhaustive de « toute l'intelligence » du modèle n'est pas une condition de succès scientifiquement vérifiable.

