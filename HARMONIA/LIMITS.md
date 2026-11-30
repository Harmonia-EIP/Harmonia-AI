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
| `learning_curves.py generator` | Le générateur analogique réentraîné 13 fois : ¼, ½ ou la totalité des imitations ou des presets, plus petit ou plus grand, plus court ou plus long, 3 graines | ~45 min |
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

## Résultats du 30 novembre 2026 (recette s2)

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
| Plafond : les imitations de la recherche | 0,666 | | | plusieurs min par son |

Ce qu'on en tire :

- **Les imitations d'instruments restent la donnée utile.** À chaque doublement, le bon instrument progresse encore de 4 à 5 points, que la visée vienne du son ou du titre. La courbe n'a pas fini de monter.
- **La ressemblance globale du son ne profite plus de nouvelles données** au-delà de la moitié des imitations. Elle profite d'un entraînement plus long (+0,025 à 45 000 étapes).
- **Les presets de banque ne servent plus** au générateur analogique : avec un quart d'entre eux, on obtient le même résultat.
- **La taille compte peu.** Un modèle 4 fois plus gros gagne 2 à 3 points d'instrument et rien en son. Un modèle 2 fois plus profond ne gagne rien. Un modèle 4 fois plus petit perd beaucoup : la taille actuelle est juste ce qu'il faut.
- **La perte d'entraînement trompe ici.** Sur les enregistrements appris, elle est 4 fois plus basse que sur les autres : le modèle apprend par cœur. Mais les modèles plus petits ou moins entraînés ont une meilleure perte et des sons pires, parce qu'ils visent une moyenne entre les presets possibles. Les verdicts reposent donc sur le son tiré et l'instrument, jamais sur la perte.
- **Le générateur atteint 80 à 84 % du plafond.** La recherche trouve des imitations à 0,666 en plusieurs minutes par son ; le générateur atteint 0,534 à 0,559 en une fraction de seconde.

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
- **Il apprend par cœur au bout de 3 à 7 passages**, puis il se dégrade un peu. S'arrêter à son meilleur moment (en gardant le meilleur état sur les paires tenues à l'écart) gagne 0,01 à 0,02 de cosinus, gratuitement.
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
