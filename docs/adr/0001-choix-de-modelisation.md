# ADR 1 : choix de modélisation

Date : 24 décembre 2026. Statut : accepté.

## Contexte

DVF ne donne ni identifiant de vente ni surface pondérée. Le prix affiché est le total de la vente, répété sur chaque ligne. Le fichier 2025 compte 3 793 113 lignes.

## Décisions

1. Une vente est reconstituée par sa date, son prix, sa commune et son numéro de disposition. On garde les ventes ordinaires qui contiennent un seul logement et aucun local d'activité.
2. Aucun prix n'est écarté à l'entraînement. Les ventes à 1 € restent dans les données parce que la résistance à ces points est la question posée.
3. La cible est le logarithme du prix.
4. La localisation passe par un encodage du prix au m² par département, commune et section cadastrale. Chaque niveau est ramené vers le précédent avec un poids de 10 ventes. L'encodage d'une ligne d'entraînement est calculé sans son propre prix.
5. La validation est chronologique. Les modèles sont choisis sur juillet à octobre et le test (novembre et décembre) sert une seule fois.
6. Les constantes des pertes robustes sont celles du guide (définition 7.12). Elles ne sont pas réglées.
7. La régression linéaire retenue est celle dont l'erreur moyenne est la plus basse sur les données contaminées de l'expérience `stress`. C'est le MM-estimateur.

## Conséquences

- Deux ventes distinctes le même jour, dans la même commune et au même prix sont confondues, puis écartées si elles contiennent deux logements.
- Une vente à cheval sur deux communes est coupée en deux et chaque partie porte le prix total.
- L'encodage est écrêté à 3 écarts-types robustes, donc la régression par moindres carrés profite aussi d'une protection partielle.
- La recherche d'arbres s'arrête à 2 000. La perte absolue atteint ce plafond sur la dernière période de validation, donc un gain marginal reste possible avec plus d'arbres.
