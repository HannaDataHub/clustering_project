<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js" onload="renderMathInElement(document.body, { delimiters: [{left: '$$', right: '$$', display: true}, {left: '$', right: '$', display: false}] });"></script>

<!-- PAGE DE GARDE -->
<div style="text-align: center; font-family: 'Segoe UI', Arial, sans-serif; padding-top: 20px;">

  <img src="images/logo_fac.jpg" alt="Logo Université" style="max-height: 110px; margin-bottom: 20px;">

  <p style="font-size: 16px; color: #555; margin: 0; text-transform: uppercase; letter-spacing: 1px;">
    Université Paris Cité
  </p>
  <p style="font-size: 14px; color: #666; margin-top: 5px;">
    UFR de Mathématiques et Informatique • Master MLSD (2026–2027)
  </p>

  <hr style="width: 60%; border: 0; border-top: 1px solid #ccc; margin: 50px auto;">

  <p style="font-size: 14px; font-weight: bold; color: #2c3e50; text-transform: uppercase; letter-spacing: 1.5px;">
    Rapport de Projet • Classification Automatique
  </p>

  <h1 style="font-size: 28px; color: #1a1a1a; margin: 20px 0; line-height: 1.3;">
    Clustering sous contrainte d'ordre
  </h1>

  <p style="font-size: 16px; color: #444; font-style: italic; margin-bottom: 60px;">
    Implémentation et évaluation de l'algorithme de programmation dynamique de Fisher
  </p>

  <hr style="width: 60%; border: 0; border-top: 1px solid #ccc; margin: 40px auto;">

  <table style="width: 85%; margin: 40px auto; border-collapse: collapse; text-align: left; font-size: 14px; border: none;">
    <tr>
      <td style="width: 50%; vertical-align: top; padding: 10px; border: none;">
        <strong style="color: #2c3e50;">Réalisé par :</strong><br>
        Eva BERTRAND<br>
        Hanna SYSOIEVA<br>
        <span style="color: #666; font-size: 13px;">Parcours : Formation en alternance</span>
      </td>
      <td style="width: 50%; vertical-align: top; padding: 10px; border: none; text-align: right;">
        <strong style="color: #2c3e50;">Date de rendu :</strong><br>
        04/12/2026
      </td>
    </tr>
  </table>

</div>

<div style="page-break-after: always;"></div>

> Les passages `[À COMPLÉTER]` sont à remplacer par vos résultats. Les notes de rédaction en fin de document sont à supprimer avant le rendu.

---

## 1. Introduction

De nombreuses données sont naturellement ordonnées dans le temps ou dans l'espace : signaux audio, mesures de capteurs, séries financières. Dans ces cas, on cherche souvent à les découper en segments homogènes, par exemple pour détecter des ruptures ou attribuer des intervalles de temps à des locuteurs différents. Un algorithme de clustering classique comme le k-means ne tient pas compte de l'ordre des observations : une même classe peut regrouper des points très éloignés dans la séquence, ce qui ne correspond pas à une segmentation.

La section 2 présente l'algorithme de Fisher et son implémentation. La section 3 traite les données simulées. La section 4 traite les données réelles. La section 5 discute les résultats et la section 6 conclut.

<div style="page-break-after: always;"></div>

## 2. Méthode : programmation dynamique de Fisher

### 2.1 Problème

On dispose d'une séquence ordonnée de $n$ observations $(x_1, \dots, x_n)$, avec $x_i \in \mathbb{R}^p$. On cherche à la découper en $K$ segments consécutifs $[1 ; t_1 - 1], [t_1 ; t_2 - 1], \dots, [t_{K-1} ; n]$, en choisissant les $K-1$ instants de rupture $(t_1, \dots, t_{K-1})$. Contrairement à un clustering classique, la contrainte d'ordre impose que chaque classe soit un intervalle de temps.

Le critère à minimiser est l'inertie intra-classe totale. Pour $K \geq 3$ :

$$C(t_1, \dots, t_{K-1}) = D(1, t_1 - 1) + \sum_{k=2}^{K-1} D(t_{k-1}, t_k - 1) + D(t_{K-1}, n),$$

avec $C(t_1) = D(1, t_1 - 1) + D(t_1, n)$ pour $K = 2$ et $C = D(1, n)$ pour $K = 1$. Ici $D(a, b)$ est l'inertie du segment $[a ; b]$, c'est-à-dire la somme des carrés des écarts à la moyenne du segment :

$$D(a, b) = \sum_{i=a}^{b} \sum_{j=1}^{p} \left(x_i^j - \mu_{ab}^j\right)^2, \qquad \mu_{ab}^j = \frac{1}{b - a + 1} \sum_{i=a}^{b} x_i^j .$$

### 2.2 Principe de l'algorithme

Le nombre de partitions possibles en $K$ segments est $\binom{n-1}{K-1}$. Ce nombre croît très vite : pour $n = 160$ et $K = 10$, il est de l'ordre de $10^{14}$, ce qui exclut une recherche exhaustive. L'algorithme de Fisher exploite le principe d'optimalité de Bellman : toute sous-partition d'une partition optimale est elle-même optimale.

On définit $M[i, k]$ comme le coût minimal pour découper les $i$ premières observations en $k$ segments. Il vérifie la récurrence :

$$M[i, 1] = D(1, i), \qquad M[i, k] = \min_{t = k, \dots, i} \bigl\{ M[t-1, k-1] + D(t, i) \bigr\} \quad (k \geq 2).$$

Ici $t$ est le début du dernier segment : il coûte $D(t, i)$, et les $t-1$ premières observations sont découpées de façon optimale en $k-1$ segments, ce qui coûte $M[t-1, k-1]$, valeur déjà calculée. Donc, pour chaque $(i, k)$ on essaie toutes les positions possibles du dernier segment et on réutilise les meilleures découpes déjà obtenues pour le début de la séquence. La borne $t \geq k$ garantit que chaque segment est non vide. Le minimum global est $C = M[n, K]$. On stocke aussi $A[i, k]$, la valeur de $t$ qui réalise le minimum, afin de reconstruire la solution.

### 2.3 Déroulement

L'algorithme se déroule en quatre étapes :

1. calcul de la matrice triangulaire supérieure $D$ des coûts de tous les segments $[a ; b]$ ;
2. remplissage de $M$ et $A$, pour $k = 1, \dots, K$ ;
3. retour en arrière : $A[n, K]$ donne la dernière rupture $t_{K-1}$, puis $A[t_{K-1} - 1, K-1]$ donne $t_{K-2}$, et ainsi de suite jusqu'à $t_1$ ;
4. construction des labels à partir des points de rupture.

Car l'ensemble des partitions admissibles est parcouru implicitement, la solution est un optimum global du critère $C$ sous contrainte d'ordre, contrairement au k-means qui converge vers un optimum local.

### 2.4 Complexité

Le remplissage de $M$ et $A$ demande $O(K n^2)$ opérations ($Kn$ cases, chacune nécessitant un minimum sur au plus $n$ candidats). Le calcul de $D$ coûte $O(n^3 p)$ avec notre implémentation directe, car chaque diamètre est recalculé, et pourrait être ramené à $O(n^2 p)$ grâce à des sommes cumulées. La mémoire nécessaire est de $O(n^2)$ pour $D$ et $O(nK)$ pour $M$ et $A$. Pour nos données ($n \leq 160$, $p \leq 552$), le temps de calcul reste de l'ordre de la seconde.

### 2.5 Implémentation et validation

L'algorithme est implémenté en Python dans deux fonctions : diam(X, a, b), qui calcule $D(a, b)$, et clustfisher(X, K), qui renvoie les points de rupture, les labels, le critère $C$ et la matrice $M$. Cette dernière donne, en un seul appel, le critère $C$ pour tout $K \leq K_{\max}$, ce qui permet de tracer la courbe du coude. Les indices suivent la convention du sujet (à partir de 1).

L'implémentation a été validée par quatre tests automatiques (cf. test_fisher.py) :

- un calcul de $D$ sur un exemple vérifiable à la main ;
- le cas $K = 1$, où $C = D(1, n)$ ;
- une comparaison avec une recherche exhaustive sur un petit jeu de données ($n = 10$, $K = 3$) ;
- des données à paliers dont les ruptures sont connues.

### 2.6 Méthodes de comparaison

Nous comparons Fisher à deux méthodes étudiées en cours, utilisées avec le même nombre de classes $K$ : le k-means et la classification ascendante hiérarchique (CAH) avec critère de Ward. Ces deux méthodes ne tiennent pas compte de l'ordre des observations.

Les partitions sont comparées par :

- **l'inertie intra-classe**, qui est le critère minimisé par Fisher ;
- **l'indice de Rand ajusté (ARI)**, qui mesure l'accord entre deux partitions indépendamment de la numérotation des classes (1 pour deux partitions identiques, proche de 0 pour deux partitions sans lien) ;
- **la position des points de rupture** et, pour les données réelles, **la matrice de confusion** avec la vraie partition ;
- **l'erreur de classement**, c'est-à-dire la proportion d'observations dont la classe estimée diffère de la vraie classe, une fois les classes estimées appariées aux vraies classes ;
- **le temps de calcul** de chaque méthode.

<div style="page-break-after: always;"></div>

## 3. Application aux données simulées

### 3.1 Données

La séquence $sequencesimu$ contient $n = 160$ observations en dimension $p = 2$ (variables 1 et 2). La [figure 1](#fig-1) montre chaque variable en fonction de l'ordre des données. On y distingue visuellement quatre blocs consécutifs :

- environ 1 à 50 : les deux variables oscillent autour de 0 ;
- environ 51 à 80 : la variable 2 monte autour de 3 à 4 ;
- environ 81 à 130 : retour autour de $(0, 0)$ ;
- environ 131 à 160 : la variable 1 monte autour de 4.

Le bloc 1 et le bloc 3 ont donc des niveaux moyens très proches, mais ils ne sont pas consécutifs. C'est un cas où la contrainte d'ordre est importante. Un algorithme sans contrainte peut être tenté de les regrouper.

<a id="fig-1"></a>
<div style="text-align: center; margin: 10px 0;">
  <img src="images/donnees_simu.png" alt="Figure 1" style="width: 72%;">
  <p style="font-style: italic; font-size: 0.9em; margin-top: 4px;">Figure 1 : données brutes <code>sequencesimu</code> (variables 1 et 2 en fonction de l'ordre des données).</p>
</div>

### 3.2 Choix du nombre de segments

Nous appliquons l'algorithme de Fisher une seule fois avec $K_{\max} = 8$. La matrice $M$ donne alors le critère $C$ pour tout $K \leq 8$, car $C(K) = M[n, K]$. Le [tableau 1](#tab-1) et la [figure 2](#fig-2) montrent les valeurs obtenues.

<a id="tab-1"></a>

| $K$ | Critère $C$ | Gain par rapport à $K-1$ |
|---|---|---|
| 1 | 884,1 | |
| 2 | 503,6 | 380,6 (43,0 %) |
| 3 | 462,0 | 41,6 (8,3 %) |
| 4 | **300,6** | **161,4 (34,9 %)** |
| 5 | 292,4 | 8,2 (2,7 %) |
| 6 | 285,5 | 6,9 (2,4 %) |
| 7 | 277,6 | 7,9 (2,8 %) |
| 8 | 270,7 | 6,9 (2,5 %) |

*Tableau 1 : critère $C$ en fonction du nombre de segments $K$.*

Le critère $C$ diminue toujours quand $K$ augmente, il ne peut donc pas servir à choisir $K$ en le minimisant. On utilise la méthode du coude - on cherche le point à partir duquel le gain devient faible. Ici, le gain passe de 43,0 % (de $K=1$ à $K=2$) à 8,3 % (de $K=2$ à $K=3$), puis remonte à 34,9 % de $K=3$ à $K=4$, avant de rester compris entre 2,4 % et 2,8 % pour $K \geq 5$. Le dernier gain important a lieu à $K = 4$. Au-delà, un segment supplémentaire n'améliore presque plus le critère. Nous retenons donc **$K = 4$**, ce qui correspond aux quatre blocs visibles sur les données brutes. Avec $K = 3$, les ruptures sont placées en 81 et 131 et les deux premiers blocs restent regroupés dans un même segment, la rupture supplémentaire apportée par $K = 4$ (en 51) explique le gain important observé.

<a id="fig-2"></a>
<div style="text-align: center; margin: 10px 0;">
  <img src="images/coude_simule.png" alt="Figure 2" style="width: 72%;">
  <p style="font-style: italic; font-size: 0.9em; margin-top: 4px;">Figure 2 : courbe du coude, critère $C$ en fonction de $K$ (Fisher, $K_{\max} = 8$).</p>
</div>

### 3.3 Segmentation par l'algorithme de Fisher

Avec $K = 4$, l'algorithme renvoie trois points de rupture, notés $t = (51, 81, 131)$ (début des segments 2, 3 et 4). Les quatre segments sont donc $[1 ; 50]$, $[51 ; 80]$, $[81 ; 130]$ et $[131 ; 160]$, d'effectifs 50, 30, 50 et 30, et le critère vaut $C = 300{,}6$.

Ces ruptures coïncident avec les changements de niveau visibles sur les données brutes (cf. [figures 1](#fig-1) et [3](#fig-3)). Le segment 1 et le segment 3 ont des niveaux moyens proches, mais ils sont séparés par le segment 2, la contrainte d'ordre les empêche d'être regroupés.

<a id="fig-3"></a>
<div style="text-align: center; margin: 10px 0;">
  <img src="images/fisher_simu.png" alt="Figure 3" style="width: 72%;">
  <p style="font-style: italic; font-size: 0.9em; margin-top: 4px;">Figure 3 : segmentation de Fisher avec $K = 4$ ; les points sont colorés par segment et les ruptures sont marquées par des traits pointillés.</p>
</div>

### 3.4 Comparaison avec k-means et CAH

<!-- Images déjà disponibles pour cette section : images/simu_fisher_B.png, images/simu_kmeans.png, images/simu_cah.png, images/coude_autres.png -->

<a id="fig-4"></a>
**[Figure 4 : trois partitions côte à côte (Fisher, k-means, CAH).]**

<a id="tab-comparaison-simu"></a>

| Méthode | Inertie intra-classe | ARI avec Fisher | Segments contigus ? |
|---|---|---|---|
| Fisher | 300,6 | 1 | oui |
| k-means | [ ] | [ ] | [oui / non] |
| CAH (Ward) | [ ] | [ ] | [oui / non] |

[À COMMENTER : les classes des autres méthodes sont-elles des intervalles ? Où se situent les différences (zones de transition, classes mélangées dans le temps) ?]

*Note : sans contrainte d'ordre, k-means et la CAH peuvent obtenir une inertie plus faible que Fisher, car ils ont plus de liberté (la contrainte restreint l'ensemble des partitions admissibles). Une inertie plus basse ne signifie donc pas une meilleure segmentation.*

<div style="page-break-after: always;"></div>

## 4. Application aux données réelles Aiguillage

### 4.1 Données et protocole

Les données comportent 140 observations dans $\mathbb{R}^{552}$ (une observation est un vecteur de 552 mesures), accompagnées d'une vraie partition en 4 classes (553e colonne). Les classes forment quatre blocs consécutifs d'effectifs 35, 40, 45 et 20, avec des ruptures aux positions 36, 76 et 121. Douze observations sont des doublons exacts d'une observation précédente du fichier ; cela ne gêne pas les algorithmes utilisés. Nous segmentons la séquence en $K = 4$ classes avec Fisher, k-means et la CAH, et nous comparons chaque partition à la vraie partition (ARI, erreur de classement, matrice de confusion, position des ruptures, temps de calcul).

### 4.2 Résultats

<a id="tab-2"></a>

| Méthode | ARI avec la vraie partition | Erreur de classement | Ruptures trouvées | Temps de calcul |
|---|---|---|---|---|
| Vraie partition | 1 | 0 | 36, 76, 121 | n.a. |
| Fisher | 1,000 | 0 % | 36, 76, 121 | 2,12 s |
| k-means | [ ] | [ ] | [ ] | [ ] s |
| CAH (Ward) | [ ] | [ ] | [ ] | [ ] s |

*Tableau 2 : comparaison des méthodes sur les données `aiguillage` ($K = 4$).*

Pour Fisher, le critère vaut $C = 10\,457\,794{,}8$, valeur identique à l'inertie intra-classe de la vraie partition. Sa matrice de confusion est diagonale (cf. [tableau 3](#tab-3) en annexe) et les ruptures coïncident exactement avec la vraie partition (cf. [figure 5](#fig-5) en annexe). Les résultats détaillés pour k-means et la CAH sont présentés en annexe ([figure 6](#fig-6) et [tableau 4](#tab-confusion-autres)).

### 4.3 Analyse

Avec $K = 4$, l'algorithme de Fisher retrouve exactement la vraie partition : les trois ruptures sont identiques (36, 76, 121), sans aucune observation d'écart, la matrice de confusion est diagonale (erreur de classement nulle) et l'ARI vaut 1. L'inertie obtenue ($C = 10\,457\,794{,}8$) est égale à celle de la vraie partition ; comme Fisher fournit l'optimum global du critère, cela signifie que, pour ce jeu de données, la vraie partition est l'optimum du critère sous contrainte d'ordre. Ce résultat s'explique par la structure des données : chaque classe est un bloc consécutif, ce qui correspond exactement à l'hypothèse de la méthode.

La dimension élevée ($p = 552$) ne pose pas de difficulté pour le critère, qui additionne simplement les carrés des écarts sur toutes les variables ; elle se voit surtout sur le temps de calcul (2,12 s), qui s'explique principalement par le calcul de la matrice $D$, de coût $O(n^3 p)$.

[À COMPLÉTER (B) : k-means et CAH retrouvent-ils les vraies classes ? Leurs classes sont-elles contiguës ? Écart de leurs ruptures avec les vraies ruptures, erreur de classement et temps de calcul.]

<div style="page-break-after: always;"></div>

## 5. Discussion

- **Optimalité.** Fisher fournit l'optimum global du critère $C$ sous contrainte d'ordre, alors que k-means ne garantit qu'un optimum local qui dépend de l'initialisation. Sur `aiguillage`, cet optimum coïncide avec la vraie partition.
- **Rôle de la contrainte d'ordre.** Sur `sequencesimu`, les blocs 1 et 3 ont des niveaux moyens proches mais sont séparés dans le temps ; Fisher les garde distincts par construction, alors qu'un clustering sans contrainte peut les regrouper. [B : confirmer avec les résultats de k-means et de la CAH.]
- **Choix de $K$.** La méthode du coude est subjective : le critère $C$ diminue toujours avec $K$. Sur `sequencesimu`, le coude est net à $K = 4$ (gain de 34,9 % de $K=3$ à $K=4$, puis moins de 3 % par segment ajouté). Sur `aiguillage`, $K = 4$ est imposé par l'énoncé.
- **Temps de calcul.** 2,12 s sur `aiguillage` ($n = 140$, $p = 552$). La récurrence coûte $O(K n^2)$ ; le calcul naïf de la matrice $D$ coûte $O(n^3 p)$ et pourrait être ramené à $O(n^2 p)$ avec des sommes cumulées. Le temps dépend de la machine et n'a de sens que pour comparer les méthodes entre elles.
- **Limites.** Le critère (inertie intra-classe) suppose des segments homogènes en moyenne ; il détecte mal des changements de variance ou de dynamique sans changement de moyenne. Les données ne sont pas standardisées : une variable de grande échelle pèse davantage dans le critère. Le coût en mémoire est en $O(n^2)$, ce qui limite la méthode aux séquences de taille raisonnable.
- **Comparaison avec les autres méthodes.** [À COMPLÉTER (B) : synthèse des résultats de k-means et de la CAH sur les deux jeux de données.]

---

## 6. Conclusion

[À COMPLÉTER : rappel de ce qui a été fait (implémentation et validation de l'algorithme de Fisher, deux applications), des principaux résultats chiffrés (ARI, ruptures retrouvées), de l'apport de la contrainte d'ordre, et d'une ou deux perspectives, par exemple des sommes cumulées pour accélérer le calcul de $D$, ou un critère de sélection de $K$ tel que BIC ou un critère pénalisé.]

<div style="page-break-after: always;"></div>

## Annexe

### A.1 Matrices de confusion et graphiques complémentaires (`aiguillage`)

<a id="tab-3"></a>

| vraie \ estimée | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| 1 | 35 | 0 | 0 | 0 |
| 2 | 0 | 40 | 0 | 0 |
| 3 | 0 | 0 | 45 | 0 |
| 4 | 0 | 0 | 0 | 20 |

*Tableau 3 : matrice de confusion de Fisher sur `aiguillage` (lignes : vraie classe, colonnes : classe estimée).*

<a id="tab-confusion-autres"></a>
**[Tableau 4 : matrices de confusion de k-means et de la CAH.]** Attention : les numéros de classes sont arbitraires pour k-means et la CAH, il faut apparier les classes avant de calculer une erreur de classement.

<a id="fig-5"></a>
<div style="text-align: center; margin: 10px 0;">
  <img src="images/fisher_aiguillage.png" alt="Figure 5" style="width: 72%;">
  <p style="font-style: italic; font-size: 0.9em; margin-top: 4px;">Figure 5 : vraie partition (haut) et partition de Fisher (bas) pour $K = 4$ ; les paliers et les ruptures coïncident.</p>
</div>

<!-- Images déjà disponibles pour la comparaison : images/aiguillage_labels.png -->
<a id="fig-6"></a>
**[Figure 6 : séquence colorée par la vraie partition et par chaque méthode (Fisher, k-means, CAH).]**

### A.2 Code source

Le code Python complet (`fisher.py`, `utils.py`, `autres_algos.py`, `test_fisher.py`, `main.py`) est fourni avec ce rapport. *[Ne pas recopier le code dans le rapport, pour respecter la limite de 10 pages.]*

---

## Notes de rédaction (à supprimer avant le rendu)

**Budget de pages (10 maximum)**

| Section | Pages | Responsable |
|---|---|---|
| 1. Introduction | 0,5 | B |
| 2. Méthode | 2 | A |
| 3. Données simulées | 2,5 | A (rédaction), B (comparaison) |
| 4. Données réelles | 2,5 | B |
| 5. Discussion | 1,5 | A et B |
| 6. Conclusion | 0,5 | A et B |

**Checklist avant rendu**

- [ ] Chaque figure est numérotée, légendée et citée dans le texte.
- [ ] Les chiffres du texte sont identiques à ceux produits par le code.
- [ ] Les deux autres méthodes sont les mêmes pour les deux jeux de données.
- [ ] Le nombre de pages est inférieur ou égal à 10 après export PDF.
- [ ] Tous les `[À COMPLÉTER]` ont été remplacés ou supprimés.
- [ ] Les images sont dans le dossier `images/` à côté du fichier markdown.