# Lecteur d’études appariées

Les sept onglets de l’atlas acceptent un dossier de mesures fourni séparément. Depuis le dossier `lab/`, la première commande relie l’étude à l’entrée « TruFor original » de l’accueil. La seconde crée un lecteur indépendant dans un dossier neuf. Les preuves JSON accompagnent la page HTML et le lecteur s’ouvre hors ligne.

```sh
./atlas-lab paired --study ../my-study
./atlas-lab paired --study ../my-study --output runs/my-paired-atlas
```

Le dossier d’entrée contient `cohort.json` avec un tableau `pairs`. Pour chaque paire, les champs minimaux sont `id`, `dataset`, `split` (`development` ou `check`), `shape` ([hauteur, largeur]), `mask.fraction` et `pixel_deltas`. Les résultats complémentaires sont recherchés sous `evidence/` aux emplacements énumérés par `source_files()` dans `build.py`. Les empreintes de cohorte et de représentations sont contrôlées lorsqu’elles sont présentes. La figure peut être reconstruite à partir du couple d’images et de ses cartes avec `--assets-root`. L’option `--require-complete` exige les preuves principales et la figure. Le dossier produit reprend les JSON de l’utilisateur. Examiner ses propres données avant toute diffusion de cet export.

Pour tout autre réseau, le lecteur générique de `lab/atlas/` accepte le contrat `ATLAS_EXPORT.json`. Son rendu relie les groupes, les canaux, les populations et les interventions à leurs preuves locales.
