# RTD-AE pour Neural Atlas

Le module entraîne un encodeur-décodeur local avec une perte de reconstruction MSE et une pénalité RTD en dimension 1. Le modèle encode les mêmes observations que celles du nuage de référence. Les identifiants doivent coïncider dans le même ordre et le nuage de référence reste gelé. La reconstruction utilise le latent brut. Si l’échelle apprise est activée, le facteur `s` règle les distances latentes et la sortie de la commande `encode`.

## Utilisation

Depuis le dossier du laboratoire, l'exécutable `atlas-lab` utilise le Python et les bibliothèques déjà qualifiés. Les sorties du CLI sont des fichiers neufs. Le JSON d’évaluation et d’encodage peut aussi aller sur la sortie standard.

```sh
./atlas-lab rtdae fit --dataset digits --device cpu --generators cpu \
  --gradient ordinary --epochs 8 --warmup-epochs 2 --batch-size 32 \
  --output evidence/rtdae/digits-replay.pt

./atlas-lab rtdae evaluate --checkpoint evidence/rtdae/digits-replay.pt
./atlas-lab rtdae resume --checkpoint evidence/rtdae/digits-replay.pt \
  --epochs 2 --output evidence/rtdae/digits-replay-plus2.pt
./atlas-lab rtdae encode --checkpoint evidence/rtdae/digits-replay.pt \
  --reconstruct --output evidence/rtdae/digits-embedding-replay.json
```

Avec `--dataset json --data fichier.json`, fournir `features` (matrice finie), `ids` (un identifiant unique par ligne), `train_ids` et `holdout_ids` (listes disjointes) et éventuellement `provenance` (`observed` ou `synthetic`). Les `--eval-examples` premières observations du lot réservé servent à la mesure topologique et l’ensemble de ce lot sert à la MSE. Pour les chiffres, un nombre d’observations divisible par dix forme un lot équilibré par classe. Pour encoder d’autres exemples avec `encode --data`, fournir seulement les deux champs `features` et `ids` dans le même espace d’entrée. En l’absence de `--data`, l’encodeur traite les observations de topologie du checkpoint.

L’encodage et la reconstruction sont traités par groupes de 128. Les sorties se joignent par identifiant. Le checkpoint contient la configuration, les poids, l’optimiseur, l’historique, les versions d’exécution et les empreintes des poids et des données avec leur partition. La reprise vérifie ces empreintes et emploie le même générateur d’indices déterminé par l’époque. `--epochs` signifie le nombre d’époques supplémentaires pour `resume`.

## Objectifs et gradients

Par direction et par filtration, les générateurs sélectionnent les arêtes de naissance et de mort des classes H1 finies. Le calcul retient les `--card` plus longues durées, ou toutes avec `--card all`. Le score est la moyenne des deux sommes directionnelles de `abs(mort - naissance)^p`. Le moteur choisit les arêtes sur les poids détachés en float32. L’autograd relit les valeurs d’arêtes dans les tenseurs actifs. Le JSON renvoie séparément le score des barres retenues et la valeur effectivement optimisée.

| Option | Calcul |
| --- | --- |
| `--gradient ordinary` | Gradient local à sélection H1 fixe, à travers distances euclidiennes, normalisation linéaire optionnelle et min/max. Une égalité min/max partage la dérivée. |
| `--gradient repository` | Règles de substitution des arêtes du commit amont. La variante minimum remplace les morts par la valeur issue de la matrice routée. La variante maximum remplace les naissances. Les termes substitués peuvent ainsi modifier la valeur optimisée. |
| `--gradient paper-bypass` | Minimum ordinaire au passage avant. Pour une arête du bloc minimum, la dérivée latente reçoit le gradient même si la référence fournit le minimum lorsque la dérivée agrégée de cette arête est négative. Ce choix suit l’inégalité de l’annexe I et constitue une direction de mise à jour modifiée. |
| `--smooth-neighbors K --smooth-beta B` | Adaptation du lissage de l’annexe I aux K voisins les plus proches du latent. La branche topologique mélange le gradient de chaque point, pondéré par B, avec la moyenne des gradients des voisins, pondérée par 1 − B. |

La construction `repository-dense` utilise les blocs du dépôt. La construction `paper-triangular` suit les annexes B et G. Le bloc inférieur droit de la variante maximum utilise la seconde matrice dans le dépôt et la première dans l’annexe G. Les deux conventions portent des identifiants distincts. `--filtration minmax` additionne les termes minimum et maximum avant la moyenne des directions. La sélection aux égalités appartient au moteur choisi, et la coupure `card` départage les durées égales par ordre d’arêtes. Des moteurs peuvent donc produire les mêmes barres avec des gradients différents aux égalités.

`--distance-scaling repository --learned-scale` reproduit l’échelonnage du notebook euclidien et de son `AutoEncoder` pour un lot de taille N. La référence est divisée par la racine de sa dimension et le latent reçoit `s / √N`. AdamW optimise la MSE moyenne et le terme `--topology-weight` sur les lots sélectionnés. `--warmup-epochs` et `--every-n-batches` choisissent quand appliquer RTD. Le projet emploie ses propres données de qualification, paramètres compacts et moteur de persistance.

## Backends et preuve

`--device cpu|mps` choisit le modèle et l’autograd. `--generators cpu|metal` choisit indépendamment la sélection H1. Le chemin CPU utilise Giotto-PH. Le chemin Metal exécute la réduction H0/H1 sur GPU, avec validation et ordre des arêtes sur l’hôte, puis un transfert des générateurs pour relire les valeurs actives. Les étapes effectives sont consignées. Les échecs du backend explicite remontent au CLI.

Les cas de vérification utilisent un cercle synthétique et les chiffres manuscrits de scikit-learn. Pour contrôler la reprise sur CPU, lancer depuis le dossier du laboratoire la commande suivante. Le test compare quatre époques suivies d’une reprise de quatre époques à huit époques continues. Il vérifie les poids, l’optimiseur, les identifiants et les coordonnées encodées.

```sh
./atlas-lab rtdae fit --dataset toy --device cpu --generators cpu --warmup-epochs 2 \
  --batch-size 24 --gradient repository --distance-scaling repository --learned-scale \
  --topology-weight 0.02 --epochs 8 --output runs/ring-continuous.pt
.venv/bin/python -B -m rtdae.qualify_roundtrip --continuous runs/ring-continuous.pt
```

Quand Metal est disponible, l’installation génère sur la machine le rapport `evidence/qualification/rtdae-cli.json`. Il présente les commandes et les contrôles de l’entraînement, de la reprise et de l’encodage.

[Article ICLR 2023](https://arxiv.org/html/2302.00136v2) · [Dépôt épinglé](https://github.com/danchern97/RTD_AE/tree/714d1b78c6afa976229a08210e3870db4c69f794) · [Perte amont](https://github.com/danchern97/RTD_AE/blob/714d1b78c6afa976229a08210e3870db4c69f794/src/rtd.py) · [AutoEncoder amont](https://github.com/danchern97/RTD_AE/blob/714d1b78c6afa976229a08210e3870db4c69f794/src/autoencoder.py)
