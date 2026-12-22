# Guide : comprendre et défendre le projet

Pour un développeur qui débute en data science. Tous les chiffres viennent de `reports/metrics.json`.

## 1. Le raisonnement en une page

**La question.** À quel prix afficher ou négocier ce véhicule ? Se tromper de 1 lakh vers le haut ou
vers le bas coûte à peu près autant. La métrique principale est donc la **MAE**, l'écart moyen
entre prix prédit et prix réel, dans l'unité du prix.

**Le résultat.** Le modèle retenu tient en une ligne : `prix = prix neuf × (1 - 0,1095) ^ âge`. Sur
60 véhicules jamais vus, il se trompe en moyenne de 0,573 lakh, contre 3,564 si l'on
répond toujours le prix médian.

**La surprise.** Aucun modèle plus riche ne l'emporte assez nettement. Voyez cela comme un choix
d'architecture : à service rendu équivalent, on garde le composant le plus simple.

## 2. Les cinq idées propres à la data science

### Validation croisée
Un test unitaire dit vrai ou faux. Ici, un score dépend des lignes tirées au sort. On découpe donc
l'entraînement en 5 parts, on apprend sur 4, on mesure sur la 5e, et on recommence 25 fois avec
des découpages différents. On obtient une moyenne **et un écart-type**, c'est-à-dire le bruit de la mesure.

### Jeu de test
60 véhicules sont mis de côté dès le départ et servent une seule fois, à la fin. Si on les
regardait pour choisir le modèle, le score serait trop beau : on aurait optimisé pour eux.

### Fuite de données
C'est quand le modèle accède, à l'entraînement, à une information qu'il n'aura pas en production.
Trois protections ici :
- les 2 doublons exacts sont retirés avant la séparation, sinon une copie pourrait être des deux côtés ;
- tout ce qui s'apprend (moyennes, encodages) vit dans un `Pipeline`, réappris dans chaque part ;
- les graphiques d'exploration n'utilisent que l'entraînement.

### Incertitude
Un prix seul donne une fausse impression de précision. La **méthode conforme** est simple : on fait
prédire chaque véhicule d'entraînement par un modèle qui ne l'a pas vu, on note l'erreur relative,
et on prend la largeur qui couvre 80 % des cas. Résultat sur le test : 86,7 % des prix réels
tombent dans la fourchette. C'est un peu plus que 80 %, donc légèrement prudent.

### Règle de sélection écrite d'avance
Un modèle complexe doit battre le modèle simple de plus d'un écart-type. Écrite avant de voir les
scores, cette règle empêche de choisir après coup celui qui nous arrange.

## 3. Ce que disent les résultats

| Modèle | MAE, tirage aléatoire | MAE, modèle de véhicule inconnu |
|---|---|---|
| `dummy_median` | 3,257 ± 0,510 | 3,330 ± 0,738 |
| `depreciation_rule` | 0,593 ± 0,110 | 0,599 ± 0,210 |
| `linear` | 1,104 ± 0,192 | 1,154 ± 0,366 |
| `ridge` | 1,104 ± 0,205 | 1,141 ± 0,345 |
| `log_ridge` | 0,543 ± 0,094 | 0,572 ± 0,176 |
| `log_ridge_by_segment` | 0,581 ± 0,112 | 0,590 ± 0,155 |
| `random_forest` | 0,706 ± 0,253 | 0,907 ± 0,352 |
| `log_random_forest` | 0,676 ± 0,237 | 0,926 ± 0,400 |
| `log_gradient_boosting` | 0,630 ± 0,180 | 0,818 ± 0,328 |

- **La Ridge en log** (`log_ridge`) a la plus petite erreur et gagne 80 % des découpages. Mais l'écart
  avec la règle (0,049) est inférieur à l'écart-type (0,110). Elle n'est donc pas retenue.
- **Les forêts et le boosting** se dégradent nettement sur un modèle inconnu : ils ont en partie
  mémorisé les véhicules.
- **Le passage au logarithme** fait passer la Ridge de 1,104 à 0,543. Un véhicule perd un *pourcentage*
  par an, pas un montant fixe : le log transforme ce pourcentage en addition.

**Conséquence à assumer** : le kilométrage, le carburant, le vendeur, la boîte et le nombre de
propriétaires ne changent pas l'estimation. L'application le dit. Si vous préférez l'autre
arbitrage : `python -m car_price.train --model log_ridge`, puis mettez les documents à jour. Comme pour tout réentraînement, elle ne
remplace le modèle actuel que si elle fait au moins aussi bien sur les lignes de test communes.

**Critère manqué** : j'avais fixé « faire mieux que la règle de dépréciation ». Ce n'est pas atteint,
puisque la règle est le modèle retenu. Le README l'affiche.

## 4. Glossaire

| Terme | Sens |
|---|---|
| MAE | Écart moyen, en valeur absolue, entre prédiction et réalité |
| RMSE | Comme la MAE, mais les grosses erreurs pèsent plus |
| R² | Part des variations du prix expliquée ; 1 est parfait, 0 vaut la moyenne |
| Erreur relative médiane | La moitié des véhicules ont une erreur en % plus petite |
| Pli (*fold*) | Une des parts de la validation croisée |
| Ridge | Régression linéaire qui limite la taille des coefficients |
| Surapprentissage | Le modèle retient ses exemples au lieu d'une règle générale |
| Bootstrap | Retirer au sort dans l'échantillon pour mesurer l'incertitude d'un score |
| Couverture | Part des vraies valeurs qui tombent dans la fourchette |
| Importance par permutation | Hausse de l'erreur quand on mélange une colonne |
| PSI | Indice d'écart entre les données récentes et celles d'entraînement |

## 5. Quinze questions probables

1. **Pourquoi un modèle aussi simple ?**
   Aucun autre ne le bat de plus d'un écart-type en validation croisée. À performance équivalente,
   le plus simple est plus stable, plus explicable et plus facile à maintenir.

2. **Votre Ridge en log fait pourtant mieux ?**
   Oui : 0,543 contre 0,593, et 80 % des plis gagnés. L'avantage est probable mais petit devant le bruit.
   Ma règle était fixée d'avance, je l'applique. Avec plus de données, la Ridge l'emporterait peut-être.

3. **Est-ce encore du machine learning ?**
   Oui : le taux de 11,0 % par an est appris sur les données, validé et testé comme les autres modèles.
   Les huit autres candidats, dont trois à base d'arbres, ont suivi le même protocole.

4. **Pourquoi la MAE et pas la RMSE ?**
   Le coût d'une erreur est à peu près proportionnel à son montant. La RMSE serait dominée par
   quelques voitures chères. Je la publie aussi : 0,901.

5. **Un R² de 0,976, n'est-ce pas trop beau ?**
   Il est élevé parce que les prix vont de 0,1 à 35 et que le prix neuf explique l'essentiel. L'erreur
   relative médiane, 10,8 %, donne une idée plus juste de la précision.

6. **Comment évitez-vous la fuite de données ?**
   Doublons retirés avant la séparation, prétraitements dans un `Pipeline`, exploration sur
   l'entraînement, test utilisé une fois, fourchette calibrée sans le test.

7. **Pourquoi l'âge par rapport à 2018 et pas à aujourd'hui ?**
   2018 est l'année la plus récente du fichier. Avec la date du jour, tous les véhicules
   vieilliraient chaque année et les prix baisseraient sans réentraînement.

8. **Pourquoi ne pas utiliser le nom du véhicule ?**
   Il y a trop de noms rares. Je l'ai testé avec un encodage par la cible, calculé hors pli : la MAE passe de
   0,543 à 0,540, et sur un modèle inconnu de 0,572 à 0,596. Aucun gain utile.

9. **À quoi sert la validation groupée ?**
   Elle met toutes les lignes d'un même modèle dans la même part. Elle mesure donc l'erreur sur un
   modèle jamais vu. La règle passe de 0,593 à 0,599 : elle généralise bien.

10. **Pourquoi mélanger voitures et deux-roues ?**
    J'ai testé un modèle par type : 0,581 contre 0,543 pour un modèle commun. Séparer n'aide pas. En
    revanche, la fourchette est calibrée par type, car la dispersion diffère.

11. **Qu'avez-vous fait du scooter à 500 000 km ?**
    Je l'ai gardé : la valeur est douteuse, mais je n'ai pas de preuve d'erreur. Sans les 2 véhicules au-delà
    de 200 000 km, la MAE est de 0,595 au lieu de 0,593. Le résultat n'en dépend pas.

12. **Comment lire la fourchette à 80 % ?**
    Environ 8 véhicules sur 10, semblables à ceux du fichier, se vendent dedans. Ce n'est pas une
    garantie pour un véhicule précis. Sur le test, la couverture est de 86,7 %.

13. **Où le modèle se trompe-t-il le plus ?**
    Sur les voitures chères. Trois des quatre plus grosses erreurs sont des Corolla Altis, surestimées :
    ce modèle semble perdre sa valeur plus vite que la moyenne.

14. **Le sujet parlait de réputation de marque et de puissance ?**
    Ces colonnes n'existent pas dans le fichier. Les inventer aurait faussé le projet.

15. **Peut-on l'utiliser demain dans une concession ?**
    Non. Il faut des ventes locales et récentes, plusieurs milliers de lignes, un réentraînement, une
    validation sur ce marché, puis un pilote avec un humain qui garde la décision. Le logiciel est
    prêt pour cela : même schéma, comparaison avec le modèle actuel, suivi de la dérive.
