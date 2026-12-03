# Outils topologiques de Neural Atlas

Dans Codex, ouvrir le projet choisi à l’installation et invoquer `$neural-atlas`.
Les commandes ci-dessous se lancent depuis le laboratoire
`lab`. Chacune fournit son aide avec `--help`.
L’installation construit la page `lab/atlas/topology.html` avec les résultats obtenus sur la machine.

## Homologie persistante H₀/H₁

```sh
./atlas-lab ph --input evidence/gpu-rtd-ae/square-points.json --backend metal --verify-cpu
```

Le fichier accepte `{"points": [[0,0],[1,0],[1,1],[0,1]]}` pour un nuage
euclidien ou `{"matrix": [[0,0,null],[0,0,2],[null,2,0]]}` pour une matrice
de filtration pondérée et symétrique. Les sommets entrent à zéro. Une arête
de poids zéro est valide. La valeur `null` dans la matrice indique une arête
absente. Une mort `null` dans les résultats indique une classe encore présente
à la fin de la filtration. L’option `--threshold` exclut les arêtes au-dessus
du poids donné. Écrire avec `--output` pour garder le JSON et l’empreinte de
l’entrée.

La réduction sur Metal couvre H₀ et H₁ sur F₂. Le processeur valide et ordonne
les poids IEEE float32, prépare les buffers et assemble les résultats. Le GPU
traite les fusions de composantes, établit la base des cycles et réduit les
colonnes de la frontière des triangles. Le résultat Metal expose les arêtes
critiques des intervalles H₁ finis. Les diagrammes ne dépendent pas de l’identité
des représentants en cas d’égalité. L’ordre des arêtes dans Metal fixe ses
propres représentants.

L’option `--verify-cpu` recalcule les diagrammes avec Ripser sur la même
filtration float32 et exige l’égalité exacte. Metal accepte jusqu’à
1 024 sommets. Le nombre de cycles résiduels détermine la mémoire nécessaire.
La limite du moteur vaut **512 Mio** pour ses buffers propres et
`--memory-mib` permet de la modifier pour la commande autonome. Le moteur
signale le dépassement ou une indisponibilité de Metal avant de rendre un
résultat. Ce plafond ne mesure pas le cache du pilote ni les allocations de
l’interpréteur.

L’API Python accepte aussi `weights=` avec `numpy.inf` pour les arêtes absentes.

```python
from ph import persistent_homology

result = persistent_homology(points=points, backend="metal", verify_cpu=True)
```

## Comparer deux représentations avec RTD

```sh
./atlas-lab rtd --input evidence/fixtures/digits-001/paired-representations.json \
  --backend metal --persistence metal
```

`--backend` choisit le calcul des distances. `--persistence` choisit la réduction
topologique et vaut `cpu` par défaut. La normalisation et l’assemblage de
R-Cross s’exécutent sur CPU dans le chemin intégré. Les deux choix effectifs
figurent dans le résultat, avec les scores par direction, les diagrammes et
le tirage exact. Les GPU demandés explicitement signalent les erreurs au lieu
de relancer le calcul sur CPU. Chaque ligne de `x` et de `y` doit correspondre
au même identifiant, dans le même ordre.

```python
from rtd import RTDConfig, compare_representations

result = compare_representations(
    x, y, ids, ids,
    RTDConfig(backend="metal", persistence_backend="metal"),
    evidence_ids=["paired-representations"],
)
```

Les conventions mathématiques sont dans [la spécification RTD](MATHEMATICAL_SPEC.md).

## Apprendre et exporter une représentation avec RTD-AE

```sh
./atlas-lab rtdae fit --dataset digits --device mps --generators metal \
  --epochs 4 --warmup-epochs 2 --batch-size 24 --gradient ordinary \
  --output runs/digits-rtdae.pt
./atlas-lab rtdae evaluate --checkpoint runs/digits-rtdae.pt
./atlas-lab rtdae resume --checkpoint runs/digits-rtdae.pt --epochs 2 \
  --output runs/digits-rtdae-resumed.pt
./atlas-lab rtdae encode --checkpoint runs/digits-rtdae-resumed.pt \
  --output runs/digits-rtdae-embedding.json
```

Le premier exemple prend les chiffres manuscrits de scikit-learn. Pour ses
propres données, `fit --dataset json --data features.json` attend les clés
`features`, `ids`, `train_ids`, `holdout_ids` et `provenance`. L’encodage de
nouveaux exemples accepte un JSON contenant `features` et `ids` avec
`--data`. `--reconstruct` demande aussi la sortie du décodeur.

L’entraînement combine erreur de reconstruction et pénalité topologique.
`--device` fixe le dispositif du réseau et d’autograd. `--generators`
sélectionne séparément le moteur des arêtes critiques H₁. La sélection est
discrète et le gradient est calculé à partir des poids critiques. Le signal
de référence est figé. Le journal identifie la construction, le moteur, les
éventuelles égalités, la troncature et la politique de gradient.

La politique `ordinary` suit la dérivée locale sur les appariements stables.
`repository` reprend le routage des bornes de l’implémentation de référence.
`paper-bypass` garde la valeur de la filtration minimum et modifie le
routage arrière selon l’annexe I. En cas d’égalité, deux moteurs peuvent
donner le même diagramme tout en choisissant des arêtes représentantes
différentes. Les contrôles distinguent donc les diagrammes, les bornes
critiques et les gradients.

[Article RTD-AE et annexe I](https://arxiv.org/html/2302.00136v2) ·
[Dépôt de référence RTD-AE épinglé](https://github.com/danchern97/RTD_AE/tree/714d1b78c6afa976229a08210e3870db4c69f794)
