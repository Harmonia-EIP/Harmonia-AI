# Limites de l'entraînement : comment savoir ce qui manque

Ce document explique comment savoir ce qui limite Harmonia avant d'investir : plus de données, une machine plus puissante, un meilleur moteur ou plus d'écoutes ([#49](https://github.com/Harmonia-EIP/Harmonia-AI/issues/49)). L'outil est `scripts/v3/learning_curves.py` ; on le relance après chaque nouveau lot de données ou chaque nouvelle recette. Les résultats datés sont plus bas.

## Le modèle en quatre étages

Chaque étage a son propre plafond. Améliorer un étage ne sert à rien quand l'étage d'en dessous plafonne déjà.

1. **Texte → son visé.** L'encodeur de texte (élève de CLAP) puis le *prior* transforment la description en un point de l'espace sonore de CLAP : « le son qu'on veut ».
2. **Son visé → preset.** Un générateur par moteur (analogique avec instruments enregistrés, DX7) tire des presets qui devraient sonner comme ce point.
3. **Preset → son.** Le moteur joue le preset. Aucune IA ne peut sortir un son que le moteur ne sait pas faire.
4. **Choisir et juger.** CLAP écoute les tirages et garde le plus proche. Ensuite, deux arbitres : le juge automatique (MS-CLAP, un autre modèle que celui qui a servi à entraîner) et l'oreille (écoutes à l'aveugle).

## Les mesures

Toutes les mesures se font sur des données que le modèle n'a jamais apprises.

| Commande | Ce qu'elle mesure | Durée sur le M4 Pro |
|---|---|---|
| `learning_curves.py generator` | Le générateur analogique réentraîné 16 fois : ¼, ½ ou la totalité des imitations ou des presets, plus petit ou plus grand, de 5 000 à 180 000 étapes, 3 graines | ~1 h 30 |
| `learning_curves.py prior` | Le prior réentraîné 10 fois : ⅛ à la totalité des paires texte-son, plus petit ou plus grand, plus long, 3 graines | ~20 min |
| `learning_curves.py engine` | Chaque imitation trouvée par la recherche, comparée à d'autres vrais enregistrements de la même classe | 1 min |
| `learning_curves.py inventory` | Ce que le modèle a appris, et les enregistrements libres de FSD50K jamais imités | 10 s |
| `learning_curves.py ear --key … --ratings …` | L'accord entre le juge et une écoute à l'aveugle, et le plus petit écart qu'une manche détecte | 1 s, après le juge |
| `learning_curves.py report` | Les verdicts, dans `data/limits/report.json` | 1 s |

Pour `ear`, on lance d'abord le juge sur les sons de la manche (`benchmark_judge_v3.py p6-v4 p6-s1 …`), puis on exporte les notes de la page dans un dossier (un fichier JSON par son).

### Ce que mesure le générateur

- **Perte sur les enregistrements tenus à l'écart**, et sur autant d'enregistrements appris. L'écart entre les deux dit si le modèle apprend par cœur.
- **Son tiré** : pour chaque enregistrement tenu à l'écart, 8 presets tirés, joués, écoutés par CLAP. On garde le meilleur cosinus avec l'enregistrement.
- **Plafond** : le même cosinus pour l'imitation que la recherche avait trouvée, en plusieurs minutes de calcul par son. Le générateur, lui, répond en une fraction de seconde.
- **Instrument** : sur 229 titres d'enregistrements d'instruments de la partie *eval* de FSD50K, la part des tirages qui jouent un instrument de la bonne famille. On mesure à partir du son de l'enregistrement (le générateur seul) et à partir de son titre (avec le prior).

## Comment lire les verdicts

Le rapport compare chaque changement à l'écart entre 3 graines, c'est-à-dire au même entraînement relancé avec un autre hasard. Un changement n'« aide » que s'il bouge la mesure de plus de deux fois cet écart. Sinon, c'est du bruit.

| Ce qu'on voit | Ce que ça veut dire | Quoi faire |
|---|---|---|
| Le passage de la moitié à la totalité des données aide encore | La courbe de données monte toujours | Plus de données du même genre (voir l'inventaire) |
| La moitié des données fait aussi bien que la totalité | La courbe est plate | Plus de données du même genre ne servira à rien ; il faut d'autres données (autres instruments, autres textes) ou un autre étage |
| Un modèle plus grand fait mieux | La taille du modèle limite | Plus grand modèle, donc plus de calcul |
| Un modèle plus grand fait pareil | La taille ne limite pas | Une machine plus puissante ne changera rien |
| Plus d'étapes d'entraînement aide | Entraînement trop court | Entraîner plus longtemps (quelques minutes de plus) |
| Perte apprise bien plus basse que perte tenue à l'écart | Le modèle apprend par cœur | Plus de données, ou un modèle plus petit |
| Le son tiré reste loin du plafond | Le générateur ne retrouve pas ce que le moteur sait faire | Travail sur le générateur |
| Le plafond reste loin des vrais enregistrements | Le moteur ne sait pas faire ce son | Travail sur le moteur (nouvelle source, échantillons) |
| Le juge et l'oreille ne sont pas d'accord | Les mesures automatiques trompent sur ce point | Décider à l'oreille, et noter plus de sons |

## Résultats du 30 novembre et du 1er décembre 2026 (recette s2)

Machine : MacBook M4 Pro, 14 cœurs, 24 Go. Le « ± » est l'écart entre 3 entraînements de la même recette (3 graines).

### Générateur analogique

1 278 imitations d'enregistrements apprises et 225 tenues à l'écart, plus 2 117 presets de banque. Un entraînement prend 1,4 min.

| Variante | Son tiré (meilleur de 8) | Instrument, d'après le son | Instrument, d'après le titre | Durée |
|---|---|---|---|---|
| Recette s2 (3 graines) | 0,534 ± 0,004 | 73 % ± 1 | 52 % ± 1 | 1,4 min |
| Sans imitations | 0,394 | 0 % | 0 % | 1,4 min |
| ¼ des imitations | 0,522 | 64 % | 43 % | 1,4 min |
| ½ des imitations | 0,535 | 68 % | 48 % | 1,4 min |
| ¼ des presets de banque | 0,536 | 73 % | 54 % | 1,4 min |
| Modèle 4× plus petit (largeur 256) | 0,485 | 65 % | 46 % | 1,4 min |
| Modèle 4× plus gros (largeur 1024) | 0,546 | 76 % | 54 % | 3,5 min |
| 2× plus profond | 0,535 | 72 % | 51 % | 2,1 min |
| 3× moins long (5 000 étapes) | 0,441 | 46 % | 34 % | 0,4 min |
| 3× plus long (45 000 étapes) | 0,559 | 74 % | 53 % | 3,9 min |
| 6× plus long (90 000 étapes) | **0,590** | 75 % | 52 % | 7,9 min |
| 12× plus long (180 000 étapes) | 0,591 | **63 %** | **43 %** | ~16 min * |
| 4× plus gros et 3× plus long (largeur 1024, 45 000 étapes) | 0,596 | 73 % | 53 % | 10,1 min |
| Plafond : les imitations de la recherche | 0,666 | | | plusieurs min par son |

\* 16 min de calcul au rythme des 130 000 premières étapes. Le run a mis 46 min parce qu'il a été ralenti vers la fin.

Ce qu'on en tire :

- **Les imitations d'instruments restent la donnée utile.** À chaque doublement, le bon instrument progresse encore de 4 à 5 points, que la visée vienne du son ou du titre. La courbe n'a pas fini de monter.
- **La ressemblance globale du son ne profite plus de nouvelles données** au-delà de la moitié des imitations. Elle profite d'un entraînement plus long, jusqu'à 90 000 étapes : +0,025 à 45 000, +0,056 à 90 000 (0,590). Au-delà, plus rien (+0,001 à 180 000).
- **Trop entraîner fait oublier les instruments.** À 180 000 étapes, le bon instrument perd 12 points d'après le son et 9 d'après le titre, bien au-delà de l'écart entre graines (±1). Le modèle a appris par cœur ses 1 278 imitations et généralise moins bien. Le son tiré est le plus proche autour de 90 000 étapes (8 min sur ce Mac), mais ce gain vient des bruitages et pas des instruments : voir « La recette s3 ».
- **Les presets de banque ne servent plus** au générateur analogique : avec un quart d'entre eux, on obtient le même résultat.
- **La taille compte peu.** Un modèle 4 fois plus gros gagne 2 à 3 points d'instrument et rien en son. Entraîné 45 000 étapes, il arrive à 0,596, comme le modèle actuel à 90 000 étapes, en 10 min au lieu de 8 : il apprend plus vite par étape, mais ne va pas plus loin. Un modèle 2 fois plus profond ne gagne rien. Un modèle 4 fois plus petit perd beaucoup : la taille actuelle est juste ce qu'il faut.
- **La perte d'entraînement trompe ici.** Sur les enregistrements appris, elle est 4 fois plus basse que sur les autres : le modèle apprend par cœur. Mais les modèles plus petits ou moins entraînés ont une meilleure perte et des sons pires, parce qu'ils visent une moyenne entre les presets possibles. Entre 15 000 et 90 000 étapes, la perte tenue à l'écart double (0,42 → 0,90) alors que le son tiré s'améliore. Les verdicts reposent donc sur le son tiré et l'instrument, jamais sur la perte.
- **Le générateur atteint 80 % du plafond avec la recette s2, 89 % à 90 000 étapes.** La recherche trouve des imitations à 0,666 en plusieurs minutes par son ; le générateur atteint 0,534 à 0,596 en une fraction de seconde.

### Prior (texte → son visé)

97 555 paires apprises et 8 482 tenues à l'écart. Le découpage se fait par son : les textes tenus à l'écart parlent de 5 047 enregistrements ou presets que le prior n'a jamais entendus. Un entraînement prend 10 s.

| Variante | Cosinus au meilleur moment | Rappel@10 sur 2 000 | Cosinus sur les paires apprises | Durée |
|---|---|---|---|---|
| Recette (3 graines) | 0,625 ± 0,003 | 0,620 ± 0,004 | 0,69 | 10 s |
| ⅛ des paires | 0,570 | 0,495 | 0,79 | 10 s |
| ¼ des paires | 0,589 | 0,541 | 0,76 | 10 s |
| ½ des paires | 0,603 | 0,589 | 0,73 | 10 s |
| 2× plus petit (largeur 512) | 0,620 | 0,621 | 0,67 | 6 s |
| 2× plus large (2048) | 0,628 | 0,625 | 0,71 | 15 s |
| 2× plus profond | 0,628 | 0,622 | 0,71 | 17 s |
| 3× plus long (36 passages) | 0,628 | 0,622 | 0,74 | 28 s |

Le rappel@10 compte la part des textes tenus à l'écart dont le vrai son est parmi les 10 plus proches de la visée, sur 2 000 sons.

- **Le prior manque de données, pas de puissance.** Chaque doublement des paires fait gagner 3,5 à 4,8 points de rappel et 0,014 à 0,026 de cosinus, sans ralentir. Plus large, plus profond ou plus long : rien au-delà de l'écart entre graines.
- **Sa visée moyenne se dégrade après 3 à 7 passages, mais son rappel monte jusqu'à 12.** Arrêté plus tôt, le prior vise plus près en moyenne (+0,01 à 0,02 de cosinus), mais il distingue moins bien les sons (jusqu'à 2 points de rappel en moins) : il vise une moyenne, comme un générateur peu entraîné. Essayé dans s3e (7 passages au lieu de 12), ce n'est pas un gain : voir « La recette s3 ». On garde 12 passages.
- **FSD50K est épuisé côté textes** : tous ses titres, classes et descriptions libres sont déjà appris. D'autres paires humaines demanderaient une autre source. On peut penser aux titres et descriptions de Freesound hors FSD50K (CC0 / CC BY) ou aux noms et qualités des notes de NSynth (#39). Il faut un téléchargement, donc l'accord de Malo.
- La part de bons instruments d'après le titre bouge trop d'une graine à l'autre ici (±2 points). Le générateur de s2 a appris les visées du prior names5, pas celles de ces priors réentraînés. Cette mesure ne sert donc pas à juger le prior seul.

### Moteur

D'après CLAP, l'imitation trouvée par la recherche est-elle au moins aussi proche de l'enregistrement qu'un autre enregistrement réel typique de la même classe ?

| | Enregistrements | Recherche | Un réel typique | Le réel le plus proche | Imitation au moins aussi proche |
|---|---|---|---|---|---|
| Instruments | 739 | 0,774 | 0,606 | 0,949 | 77 % |
| Autres sons | 1 252 | 0,568 | 0,532 | 0,878 | 58 % |

- Avec les instruments enregistrés, **le moteur sait faire les instruments** : piano, orgue, marimba et cloches battent un enregistrement réel typique 100 % du temps, les cordes frottées 87 %. Le glockenspiel (16 %) et la trompette (32 %) restent en retrait. Leurs enregistrements se ressemblent tous entre eux, et la barre est donc haute.
- **Les bruitages sont la vraie limite du moteur.** Une chasse d'eau (0,39 contre 0,80 pour un réel typique), un corbeau, un liquide qu'on verse, l'écriture, les applaudissements, les chats, les poules, un clavier d'ordinateur : aucun réglage du moteur n'en approche. Aucune donnée ni aucune puissance n'y changera rien. Il faudrait une autre source sonore (des bruitages enregistrés, comme on l'a fait pour les instruments).
- Prudence : la recherche optimise directement le cosinus de CLAP. C'est une estimation haute de ce que le moteur sait faire, pas une preuve que ça sonne juste à l'oreille.

### Oreille

Manche p6 : 111 sons notés par Malo, 37 descriptions, 3 versions (v4, s1, s2). Le juge a noté les mêmes sons.

- Entre deux sons d'une même description que Malo a notés différemment, **le juge préfère le même que lui 74 % du temps** (le hasard ferait 50 %). Sur les descriptions de Malo, c'est 79 %. Sur les 7 descriptions ajoutées par l'assistant, 64 % (11 paires seulement). Corrélation des rangs : +0,45.
- Le juge est donc un bon filtre pour écarter ce qui est clairement moins bien, mais pas un arbitre final. Sur les 18 descriptions de Malo, il voit s2 au niveau de la v4 (+0,000), alors que Malo l'a trouvée bien meilleure : le juge reconnaît la catégorie du son, pas son réalisme.
- **Une manche ne détecte que les gros écarts.** D'une description à l'autre, l'écart de note entre deux versions varie de ±1,56 point. Avec 37 descriptions, une manche détecte un écart moyen de 0,72 point ou plus. Pour voir 0,5 point, il faut 77 descriptions ; pour 0,3 point, 213.

### Inventaire des données

- Générateur : 27 414 voix DX7 ; 8 488 lignes analogiques (2 117 presets, 1 504 imitations gardées sur 1 998, vues comme imitation, comme enregistrement et par leurs textes).
- Prior : 106 037 paires texte-son (titres 23 307, classes 34 976, descriptions 12 575, noms de presets 29 519, noms d'instruments 5 660).
- **Données réelles encore inutilisées, sans rien télécharger** : 32 978 enregistrements libres (CC0 / CC BY) de FSD50K n'ont jamais été imités. Côté instruments, il reste par exemple 1 569 cordes frottées, 2 289 bois, 604 pianos et 519 trompettes. La recherche prend environ 7,6 s par enregistrement sur ce Mac : 1 000 imitations de plus, c'est environ 2 h de calcul.

## Verdict : puissance, données, moteur ou écoute ?

### La puissance de calcul n'est pas la limite

- Le générateur s'entraîne en 1,4 min avec la recette s2 et en 8 min à sa meilleure durée. Plus gros ou plus profond, il ne fait pas mieux, et l'entraîner plus de 90 000 étapes lui nuit.
- Le prior s'entraîne en 10 s. Plus grand ou plus long, il ne fait pas mieux.
- Une machine plus puissante ne ferait qu'aller plus vite. Le M4 Pro suffit.
- Entraîner le générateur 90 000 étapes au lieu de 15 000 rapproche le son tiré (+0,056), mais ce gain vient des bruitages : sur les instruments, s3 recule un peu au juge et ne fait pas mieux à l'oreille. Arrêter le prior plus tôt n'aide pas non plus (essayé dans s3e).
- À revoir quand les données auront été multipliées par 4 ou plus : un modèle plus gros peut alors redevenir utile.

### Les données sont la vraie limite, de deux sortes

- **Imitations d'instruments, pour le générateur.** Chaque doublement fait encore gagner 4 à 5 points de bon instrument, et la courbe monte toujours. La source est déjà sur le disque : 32 978 enregistrements libres de FSD50K jamais imités, à 7,6 s l'imitation. C'est la donnée la moins chère.
- **Paires texte-son, pour le prior.** Chaque doublement fait gagner 3,5 à 4,8 points de rappel. FSD50K est épuisé côté textes : il faut une autre source (Freesound, NSynth), donc un téléchargement.
- Les presets de banque ne servent plus au générateur analogique.

### Le moteur limite les bruitages, pas les instruments

Pour une chasse d'eau, des oiseaux, un liquide ou des applaudissements, aucune donnée ni aucune puissance n'y fera rien. Il faudrait des bruitages enregistrés dans le moteur, comme pour les instruments. C'est un chantier de moteur, pas d'entraînement.

### L'écoute limite la décision

Le juge écarte bien ce qui est clairement moins bon (74 % d'accord avec l'oreille), mais il ne distingue pas un son réaliste d'un son seulement de la bonne catégorie. Une manche de 37 descriptions ne voit que les écarts de 0,72 point ou plus. Les prochains gains seront sans doute plus petits : pour les voir, il faudra des manches plus longues (77 descriptions pour 0,5 point), ou accepter de ne décider que sur les gros écarts.

### Dans quel ordre, du moins cher au plus cher

1. **Recette s3** : générateur à 90 000 étapes. Environ 10 min de calcul, aucune nouvelle donnée. Faite et écoutée le 1er et le 2 décembre : elle aide les bruitages, pas les instruments (voir plus bas).
2. **Plus d'imitations d'instruments** prises dans FSD50K : 1 000 imitations, c'est environ 2 h de calcul, et une nuit en donne 4 000 à 5 000. Ensuite, relancer `learning_curves.py generator` pour voir si la courbe monte encore.
3. **Nouvelles paires texte-son** (Freesound, NSynth). Il faut un téléchargement, donc l'accord de Malo.
4. **Bruitages enregistrés** dans le moteur.
5. **Une machine plus puissante** : pas tant que les courbes ci-dessus restent les mêmes.

### Revérifier après chaque changement

Après un nouveau lot de données ou une nouvelle recette, relancer `generator`, `prior` puis `report` (`--force` pour mesurer de nouveau les runs déjà faits), et relire les verdicts :

- si « ½ → totalité des imitations » devient « sans effet » pour l'instrument, imiter davantage ne sert plus ;
- si « largeur 512 → 1024 » devient « aide » pour le son tiré, la taille limite, et la puissance aussi ;
- si le passage au nombre d'étapes suivant devient « nuit », la recette est entraînée trop longtemps pour la quantité de données.

## La recette s3 (1er décembre 2026)

s3, c'est s2 avec le générateur analogique entraîné 90 000 étapes au lieu de 15 000, sur toutes les imitations (1 503). Le prior names5 ne change pas. s3e est la même recette avec un prior arrêté à 7 passages au lieu de 12. Le choix de l'instrument enregistré (marge 0,10) est actif pour les trois. Script : `data/samples/run_s3.sh`.

| Modèle | Bonne famille d'instrument (229 titres) | Tirages avec un instrument enregistré | Similarité CLAP au banc | DX7 choisi (sur 383) | Durée par description |
|---|---|---|---|---|---|
| s2r | 52 % | 70 % | 0,461 | 59 | 2,2 s |
| **s3** | 51 % | 69 % | **0,483** | 43 | 2,2 s |
| s3e | 48 % | 62 % | 0,482 | 43 | 2,1 s |

Le juge (MS-CLAP), sur les 383 descriptions :

- **s3 bat s2r** : +0,010 sur tous les textes (intervalle de confiance +0,001 à +0,019), +0,019 sur les classes FSD, en texte comme en enregistrements réels. Sur les 18 descriptions de Malo : +0,027, sans être significatif (−0,002 à +0,057).
- **s3 bat la v4** : +0,022 sur tous les textes (+0,011 à +0,033).
- **s3e ne fait pas mieux que s3** sur l'ensemble (−0,001), et fait moins bien sur les descriptions de Malo (−0,050, de −0,099 à −0,007). Il choisit aussi moins bien l'instrument. Il est écarté.

D'où vient le gain ? En séparant les 165 classes FSD du banc, s3 contre s2r :

| Classes FSD | Nombre | Juge, texte | Juge, proche des vrais enregistrements |
|---|---|---|---|
| Instruments à hauteur (piano, cordes, cuivres, cloches…) | 25 | −0,004 (−0,035 à +0,030) | **−0,041 (−0,077 à −0,007)** |
| Batterie et percussions | 11 | +0,021 (−0,028 à +0,074) | +0,027 (−0,046 à +0,104) |
| Autres sons (bruitages, animaux, machines…) | 129 | **+0,024 (+0,007 à +0,039)** | **+0,030 (+0,010 à +0,050)** |

**Le gain de s3 vient des bruitages. Sur les instruments, il recule** : ses sons ressemblent moins aux vrais enregistrements de l'instrument. C'est l'inverse de ce que cherche cette branche.

### Écoute p7 : s2r contre s3

Manche à l'aveugle notée par Malo le 2 décembre : les 29 descriptions de p6 où s2r et s3 ne donnent pas le même preset, 58 sons. Les 4 descriptions ajoutées par l'assistant sont comptées à part.

| Descriptions | Nombre | s2r | s3 | s3 − s2r (intervalle de confiance) | s3 gagne / perd / égalité |
|---|---|---|---|---|---|
| De Malo | 15 | 3,13 | 3,33 | +0,20 (−0,53 à +1,00) | 6 / 6 / 3 |
| Classes d'instruments FSD | 10 | 4,20 | 3,70 | −0,50 (−1,10 à +0,10) | 2 / 5 / 3 |
| Les deux | 25 | 3,56 | 3,48 | −0,08 (−0,64 à +0,48) | 8 / 11 / 6 |
| Ajoutées par l'assistant | 4 | 1,75 | 2,0 (2 notes) | | |

- **L'oreille ne départage pas s2r et s3.** Aucun écart n'est significatif. La manche voit 0,73 point ou plus, et les écarts mesurés sont plus petits.
- Les tendances suivent le juge. Sur les descriptions de Malo, s3 fait un peu mieux : les pads sont moins « acid et granuleux » (Soft Pad Atmospheric 2 → 5, Soft Pad 1 → 3), et la porte qui claque passe de 1 à 4. Sur les instruments, s3 fait un peu moins bien : Piano 5 → 3, « Piano in a big room » 4 → 2 (« on dirait un clavecin »), cloche d'église 5 → 3. Les deux fois où s3 a pris le DX7 (cuivres 3 → 2, cordes pincées 3 → 1), la note baisse, comme dans p6.
- Le juge préfère le même son que Malo 65 % du temps (20 paires) : 86 % sur les instruments FSD, 50 % sur ses descriptions.

**Verdict : s3 ne remplace pas s2r.** Entraîner plus longtemps rapproche les bruitages, qui sont la limite du moteur, et éloigne un peu les instruments, qui sont le but des échantillons. Le « son tiré » des courbes d'apprentissage mélange les deux : il faudra le mesurer à part pour les instruments avant de changer encore la durée d'entraînement.

## Le modèle est-il prêt ?

**Côté IA, oui pour une préversion.**

- À l'oreille, sur les 30 descriptions de Malo et des classes FSD de la manche p6, s2 a battu la v4 de +0,87 point (intervalle de confiance +0,37 à +1,40). Les instruments FSD passent de 1,92 à 3,50.
- Le juge ne voit aucun recul par rapport à la v4.
- Une description prend environ 2,3 s.
- La préférence pour les instruments enregistrés (s2r) n'est validée que par le juge. Les notes de la mini-manche p6b n'ont pas été enregistrées : elle est à refaire.
- Ce qui reste faux : certains mots visent mal (violon → harmonica, harpe → claviers, flûte → cuivres), et certaines basses sonnent une octave trop haut (#48).

**Côté produit, pas encore.**

- Le plugin ignore les réglages qu'il ne connaît pas, et il faut pouvoir régler tous les paramètres (App #59).
- Les échantillons (`samples-1.0.0`) ne sont pas publiés.
- Le serveur n'a pas encore le pack d'écoute dans son image Docker.
- La page de téléchargement n'est pas faite (Web #20).

s3 a été essayé et ne fait pas mieux à l'oreille (manche p7). Il est meilleur sur les bruitages, moins bon sur les instruments. **s2r reste le candidat pour la préversion.**
