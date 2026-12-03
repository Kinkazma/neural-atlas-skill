# RTD dans Neural Atlas

Depuis la racine du laboratoire, l’environnement de la phase installation fournit les dépendances CPU et GPU. Le CLI accepte un document UTF-8 avec `x`, `y`, `x_ids`, `y_ids`, `evidence_ids` et, si nécessaire, `config`. Les identifiants de preuve désignent les artefacts d’entrée conservés par le laboratoire.

```sh
.venv/bin/python -m rtd --input path/to/paired-representations.json --backend auto
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m unittest -v rtd.test_rtd
```

L’interface Python accueille aussi des tableaux NumPy et des tenseurs PyTorch.

```python
from rtd import RTDConfig, compare_representations

result = compare_representations(
    x, y, ids_x, ids_y,
    RTDConfig(backend="cpu", sample_size=64, repetitions=3, seed=26),
    evidence_ids=["export-activations"],
)
```

Le choix `auto` utilise le CPU pour les distances. Demander `mps` pour
`torch.cdist` ou `metal` pour le noyau personnalisé. Le moteur de réduction
se choisit séparément avec `--persistence metal` ou
`RTDConfig(persistence_backend="metal")`. Pour toutes les observations,
laisser `sample_size` à `None` et `repetitions` à 1.
[Guide des outils topologiques](../docs/TOPOLOGIE_LOCALE.md)

La [spécification de la phase CPU/hybride](../docs/MATHEMATICAL_SPEC.md) décrit
les formes du graphe, la normalisation et les conventions numériques. Le champ JSON `draws` expose les barcodes et indices de chaque tirage. Un quantile nul est signalé par `degenerate_scale`. Le mode brut `normalization="none"` accepte également une comparaison avec des représentations collapsées.

Pour la première API du laboratoire avec gradients et sélection CPU, importer `differentiable_rtd` depuis `rtd.gradient`. La fonction retourne la perte scalaire et les bornes critiques sélectionnées, sur CPU ou par autograd MPS avec sélection CPU. `freeze_x=True` fige l’enseignant.

Pour l’entraînement, la reprise et l’encodage avec génération H₁ sur CPU
ou Metal, voir [RTD-AE](../rtdae/README.md).
