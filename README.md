# Régressions linéaires robustes et XGBoost sur DVF 2025

Le projet prédit le prix d'un logement vendu en France en 2025. Il compare les dix régressions linéaires du chapitre 7 du guide de machine learning à XGBoost, sur les mêmes variables.

## Résultats sur novembre et décembre 2025 (142 465 ventes)

| Modèle | Erreur absolue moyenne (log) | Erreur relative médiane | Ventes prédites à 20 % près |
| --- | --- | --- | --- |
| XGBoost, perte pseudo-Huber | 0,297 | 18,7 % | 52,8 % |
| XGBoost, perte absolue | 0,298 | 18,6 % | 52,9 % |
| XGBoost, perte quadratique | 0,304 | 19,5 % | 51,1 % |
| Huber | 0,319 | 20,7 % | 48,7 % |
| log-cosh | 0,319 | 20,7 % | 48,7 % |
| Cauchy | 0,319 | 20,7 % | 48,7 % |
| Welsch | 0,320 | 20,6 % | 48,8 % |
| L1 | 0,320 | 20,7 % | 48,7 % |
| Tukey | 0,320 | 20,6 % | 48,8 % |
| MM-estimateur | 0,320 | 20,6 % | 48,8 % |
| Moindres carrés | 0,321 | 21,0 % | 47,9 % |
| LTS | 0,327 | 20,8 % | 48,4 % |
| RANSAC | 0,329 | 21,8 % | 46,6 % |

L'écart entre le MM-estimateur et les moindres carrés vaut -0,0006, avec un intervalle à 95 % de -0,0011 à 0,0000. Sur les données réelles, le choix de la perte change donc peu l'erreur. Celui entre XGBoost (perte absolue) et le MM-estimateur vaut -0,0226, avec un intervalle de -0,0237 à -0,0216.

![Erreur sur le test](results/test_errors.png)

## Résistance aux données contaminées

On corrompt de 1 à 40 % de 60 000 ventes d'entraînement, trois fois, et on mesure l'erreur sur les ventes de septembre et octobre laissées intactes.

| 20 % de lignes corrompues | Prix à 1 € | Surface x 100 | Les deux |
| --- | --- | --- | --- |
| MM-estimateur | 0,327 | 0,346 | 0,347 |
| Tukey | 0,327 | 0,346 | 0,390 |
| Huber | 0,363 | 0,347 | 0,498 |
| Moindres carrés | 2,384 | 0,348 | 0,546 |
| XGBoost, perte absolue | 0,520 | 0,309 | 0,310 |

Le MM-estimateur est la régression linéaire la plus résistante. Quand les deux erreurs touchent les mêmes lignes, il tient jusqu'à 20 % et cède à 30 % (0,566). XGBoost résiste mieux aux surfaces fausses, mais il cède avant le MM-estimateur quand ce sont les prix qui sont faux.

![Données contaminées](results/stress_test.png)

## Installation et exécution

Il faut [uv](https://docs.astral.sh/uv/). Le fichier DVF compressé doit se trouver dans `data/raw/`, et son chemin se règle dans `params.toml`.

```bash
uv sync
uv run dvf-robust all
```

Chaque étape se lance aussi seule : `prepare`, `cv-linear`, `cv-boosting`, `stress`, `test`, `diagnostics`, `report`. L'ensemble demande une vingtaine de minutes sur 4 coeurs.

## Contrôles

```bash
uv run nox                  # format, lint, types, couches et tests
uv run pre-commit install   # mêmes contrôles rapides avant chaque commit
```

## Serveurs de Centrale (Ruche)

Le calcul tient sur un ordinateur portable, donc Ruche est facultatif. Remplacer `login` par son identifiant.

```bash
rsync -P -r --exclude .venv projet-dvf login@ruche.mesocentre.universite-paris-saclay.fr:/workdir/login
ssh login@ruche.mesocentre.universite-paris-saclay.fr
cd $WORKDIR/projet-dvf
curl -LsSf https://astral.sh/uv/install.sh | sh
~/.local/bin/uv sync --no-dev
sbatch slurm/ruche.sbatch
squeue -u $USER
```

Le script demande 20 coeurs et 40 Go sur `cpu_short`, dont la durée est limitée à une heure. Il n'a pas encore été exécuté sur Ruche. Documentation : [partitions](https://mesocentre.pages.centralesupelec.fr/user_doc/ruche/07_slurm_partitions_description/), [connexion](https://mesocentre.pages.centralesupelec.fr/user_doc/ruche/03_connection_and_file_transfer/).

## Organisation

| Module | Rôle |
| --- | --- |
| `data.py` | lecture du fichier brut, une ligne par vente |
| `features.py` | variables et encodage de la localisation |
| `losses.py`, `linear.py` | pertes robustes, IRLS, LTS, RANSAC, MM |
| `boosting.py` | XGBoost |
| `contamination.py`, `experiments.py` | expériences |
| `metrics.py`, `report.py` | mesures, tableaux et figures |

Les choix de modélisation et leurs limites sont dans [docs/adr](docs/adr/0001-choix-de-modelisation.md).
