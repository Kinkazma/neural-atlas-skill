# Transmission entre conversations indépendantes

## Première opération de chaque conversation

Lors de la reprise d’une expérience, localiser `ATLAS_ROOT` et lire les fichiers de suivi qu’elle a produits, dont `state/SESSION_STATE.json`, `state/HANDOFF.md`,
`state/TOOLS_STATUS.json`, puis les décisions et preuves citées. Inspecter les
fichiers réellement présents avant de croire un statut. Ne pas déduire l'état
du laboratoire d'une ancienne réponse de chat.

Pour démarrer une expérience, les modèles de fichiers de suivi figurent dans `assets/templates/` de cette skill. Dans la distribution, `lab/` contient le laboratoire et `SHERLOQ-Neural-Atlas/` contient les schémas et scripts de référence. Les termes `ATLAS_ROOT` et `PACK_ROOT` désignent ces deux racines. Enregistrer les deux dans le dossier de transmission.
Si le projet a été déplacé, résoudre les chemins des artefacts relativement
à l’`ATLAS_ROOT` retrouvé. `atlas_root_hint` et `pack_root_hint` sont des indices
de localisation, jamais des chemins à utiliser aveuglément après déplacement.
Les scripts fournis se trouvent sous `PACK_ROOT/scripts/` ; leur argument
`--root`, lorsqu’il est demandé, désigne `ATLAS_ROOT`. Ne pas explorer les autres
projets ou dossiers privés pour deviner des données manquantes.

## Fichiers obligatoires

| Fichier | Contenu |
|---|---|
| `state/SESSION_STATE.json` | Phase, statut, sources, artefacts, blocages, actions suivantes |
| `state/HANDOFF.md` | Résumé humain court, commandes exactes, résultats, limites et reprise |
| `state/TOOLS_STATUS.json` | Statut et preuve pour chaque outil retenu |
| `state/DECISIONS.md` | Arbitrages et hypothèses, avec raisons et références |
| `state/EXPERIMENTS.jsonl` | Index des essais ; un enregistrement par run |

Les modèles de départ sont dans `templates/`. Ils contiennent volontairement
des états `planned` et des valeurs nulles : ils ne sont pas des résultats.

## Un run autonome

Créer `runs/<run_id>/` avec la configuration, un manifeste, les métriques, un
journal et les figures utiles. Consigner :

- objectif et hypothèse ; statut exploratoire ou confirmatoire ;
- commit modèle/adaptateur, hash des poids et du manifeste de données ;
- split, identifiants appariés, seed, prétraitement, score et seuils ;
- matériel, versions, backend effectif, dtypes, gradients, instrumentation ;
- interventions ou paramètres de méthode ; budget et taille de l'échantillon ;
- observations, incertitudes, contrôles et fichiers de sortie ;
- durée réellement mesurée, pic mémoire si mesurable et interruptions.

Enregistrer les commandes exactes sans secrets. Si la commande dépend d'un
shell activé ou d'un noyau Jupyter, fournir aussi le chemin de l'interpréteur et
une méthode reproductible sans l'état caché du notebook.

## États

Phases : `installation`, `rtd`, `integration`, `research`.
Statuts de phase : `planned`, `running`, `passed`, `partial`, `blocked`, `failed`.
Statuts d'outil : `unverified`, `available`, `validated`, `reference_only`,
`deferred`, `blocked`, `excluded`.

`available` signifie accessible/importable. `validated` exige une exécution
pertinente et une preuve locale. `reference_only` n'est ni un échec ni une
installation. `excluded` requiert une décision motivée, sans effacer la ligne
de l'outil. Les références bibliographiques peuvent rester `reference_only`.

## Empreintes et preuves

Chaque artefact de preuve a un identifiant, un chemin relatif, son SHA-256,
sa nature (`observed`, `synthetic`, `reference`) et sa phase d'origine.
Les fichiers annoncés mais pas encore produits ne doivent pas figurer comme
preuves valides. Un résultat synthétique reste marqué dans son manifeste,
dans ses figures et dans l'atlas. Ne pas remplacer un fichier de preuve après
l'avoir référencé ; produire un nouveau run ou mettre à jour explicitement
l'empreinte et la décision dépendante.

## À chaque interruption

Sauvegarder une étape cohérente, indiquer ce qui tourne encore, ce qui peut être
repris et la prochaine commande. Ne pas annoncer une exécution en arrière-plan
si aucun processus réel n'est identifié. Les autorisations, temps et ressources
du client conditionnent la continuité ; aucun prompt ne garantit à lui seul
une recherche autonome illimitée.

## Passage d'une phase à l'autre

`acceptance_checks` contient les identifiants ci-dessous, leur statut et leurs
preuves. Le validateur exige tous les contrôles requis avec statut `passed`
pour une phase marquée `passed`. Si un contrôle indispensable reste bloqué,
employer `partial` ou `blocked` et poursuivre les branches indépendantes.

| Phase | Contrôles requis |
|---|---|
| `installation` | `environment_observed`, `core_smoke`, `tool_inventory_complete`, `handoff_reproducible` |
| `rtd` | `definition_frozen`, `cpu_reference_verified`, `backend_status_honest`, `benchmarks_recorded` |
| `integration` | `skill_load_verified`, `adapter_roundtrip`, `atlas_provenance`, `resume_verified` |
| `research` | `baseline_reproduced`, `data_scope_declared`, `family_coverage_documented`, `interventions_recorded`, `candidate_strategy_evidenced` |

La phase RTD peut être exploitable avec un backend hybride ; sa matrice de
capacités indique encore les noyaux GPU et la différentiation non achevés.
Les contrôles d'intégrité n'établissent pas la vérité d'une conclusion scientifique.

- Installation vers RTD : CPU utilisable, état MPS observé, sources et versions.
- RTD vers intégration : définition explicite, tests et backend(s) validés ;
  signaler les capacités GPU/gradient absentes sans bloquer les autres analyses.
- Intégration vers recherche : skill chargeable, formats cohérents, cas jouet
  traversant extraction → métriques → preuves → atlas, reprise vérifiée.
- Recherche vers optimisation : hypothèses soutenues, protocole d'évaluation
  verrouillé, candidatures justifiées. L'optimisation reste expérimentale.
