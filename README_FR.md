# Sobriété Agentique sous Contrainte Budgétaire
> English version : [README.md](README.md)

**Filtrage Orthogonal Paresseux (*Lazy Gating*), Détection de Dérive à Ancre Fixe et Abstention à Réserve Configurable sous Ressources Finies**

**Auteur :** Damien Déléage  
**Contact :** `deleagedamien@gmail.com` *(français privilégié pour les échanges directs)*  
**Licence :** Apache-2.0  
**Dépendances :** Aucune (`Python >= 3.10`, bibliothèque standard uniquement)

---

## Vue d'ensemble

Les boucles de décision séquentielles et les agents basés sur des LLM opérant sous un budget fini (calcul, tokens ou énergie) font face à trois modes de défaillance couplés :

1. **Surcoût de vérification non borné :** solliciter un vérificateur orthogonal coûteux à chaque pas épuise la capacité d'action.
2. **Cécité à la dérive des fenêtres glissantes :** les références adaptatives de type EWMA absorbent silencieusement les dérives lentes de distribution dans la moyenne nominale, retardant l'abstention jusqu'à l'accumulation d'erreurs critiques.
3. **Risque asymétrique sous budget fini :** agir jusqu'à épuisement total du budget ne laisse aucune marge de sécurité pour un arrêt propre, un repli ou un relais humain lorsqu'une erreur irréversible de Type II coûte beaucoup plus cher qu'une abstention réversible de Type I.

Ce dépôt fournit un contrôleur minimal sans dépendance (`SobrietyController`), un outil de pré-crible empirique (`screen_operating_envelope`), une suite de tests unitaires automatiques (`test_controller.py`) et trois bancs d'évaluation hors-échantillon méthodologiquement équitables couvrant **des régimes synthétiques**, **des chocs économiques et financiers réels multi-échelles** et **de vraies traces d'inférence de LLM frontières**.

Point essentiel : ce dépôt documente **à la fois les régimes où le contrôleur domine et ceux où il échoue**, afin d'établir une enveloppe opérationnelle empirique explicite plutôt que des résultats sélectionnés.

---

## Architecture centrale

`sobriety_controller.py` implémente trois invariants composables ainsi qu'un pré-crible avant déploiement :

1. **Filtrage Réflexif Paresseux sensible à l'état d'alerte (*Alert-Aware Lazy Gating*) :** n'invoque le vérificateur orthogonal coûteux (`s_orth`) que lorsque la sonde primaire bon marché (`s_prim`) franchit un seuil, que le CUSUM s'accumule, ou lors d'un battement périodique (*heartbeat*). Tant que l'état d'alerte est actif, les audits coûteux sont suspendus sauf si `s_prim` indique un retour potentiel au calme ou sur battement périodique.
2. **CUSUM à Ancre Fixe + Hystérésis à 2 pas :** accumule les dérives haussières par rapport à une référence non adaptative (`mu_ref`) calibrée strictement sur un préfixe dédié, couplée à une normalisation d'échelle strictement causale (`causal_rolling_std` / `causal_expanding_std`, zéro fuite future) et une fenêtre de confirmation calme sur 2 pas consécutifs avant reprise.
3. **Plancher de Réserve Configurable et Arrêt Terminal Propre (`Action.HALT`, `reliable=False`) :** expose `reserve_ratio` comme un curseur explicite d'assurance Pareto (`0.0` pour maximiser l'utilité sous sûreté ; `0.20` pour une partition stricte 80/20 actif/réserve), avec dépense nulle après arrêt et invariant strict de budget non négatif.

### Exemple minimal d'utilisation

```python
from sobriety_controller import (
    Action,
    ControllerConfig,
    SobrietyController,
    screen_operating_envelope,
)

# 1. Pré-crible de l'enveloppe opérationnelle sur la fenêtre de calibration
report = screen_operating_envelope(auroc_prim=0.80, error_corr=0.20, has_temporal_drift=True)
cfg = ControllerConfig(
    budget_cap=95.0,
    reserve_ratio=0.20,  # 0.0 pour maximiser l'utilité, 0.20 pour une réserve protégée 80/20
    lazy_gating=report.lazy_gating_allowed,
)
ctrl = SobrietyController(cfg)

# 2. Boucle de décision en ligne
sp = 0.22  # signal de risque primaire bon marché dans [0, 1]
so = 0.19 if ctrl.should_audit(sp) else None  # n'appeler le vérificateur coûteux que si déclenché
decision = ctrl.decide(sp=sp, so=so)

if decision.action == Action.ACT:
    # Exécuter l'action, puis déclarer l'éventuel coût de remédiation d'un incident
    ctrl.record_outcome(is_crash=False, crash_budget_hit=4.0)
```

---

## Verrous méthodologiques

Chaque banc de `benchmarks.py` impose une équité stricte entre le contrôleur et les baselines :

* **Tarification identique des capteurs :** chaque politique paie exactement le même prix pour la sonde primaire (`c_cheap_probe = 0.003`) et l'audit orthogonal (`c_orth_audit = 0.08`). Le surcoût de contrôle (`Ovh%`) est mesuré, jamais codé en dur.
* **Parité d'information :** la baseline de surveillance continue `B4_Fair_Full_CUSUM_EWMA` reçoit exactement le même signal fusionné `(s_prim, s_orth)` que le contrôleur à trois invariants.
* **Arrêt terminal propre (`HALT`) :** toutes les politiques cessent de dépenser dès l'épuisement du budget (`Min Final_Budget == 0.0000` vérifié par assertion sur chaque exécution).
* **Séparation stricte Calibration / Test hors-échantillon (OOS) :** tous les seuils (`3_Invariants_Full`, `B1`, `B4`) sont calibrés selon le même objectif d'utilité uniquement sur la fenêtre de calibration (graines `0..14` sur synthétique ; 40 % chronologiques initiaux sur séries réelles ; 40 % d'items disjoints sur LLM) puis gelés sur les données inédites.
* **Zéro fuite future :** les variables réelles sont strictement décalées (`t-1 -> t`) sans aucun `.bfill()`, avec vérification par test unitaire de mutation du futur.
* **Ablations complètes :** `Abl_No_Reserve_80_20` (`reserve_ratio = 0%`), `Abl_No_Lazy_Gating` (audit continu) et `Abl_EWMA_Anchor` (ancre glissante) isolent chaque invariant *ceteris paribus*.

---

## Résultats des bancs (hors-échantillon)

### Suite 1 — Banc synthétique stratifié (50 graines inédites × 4 régimes = 200 épisodes)

Régimes : `Nominal_Stationary`, `Abrupt_Shift`, `Slow_Drift`, `Delayed_Reward_Trap` (budget égal `95.0`, tirages communs, coût d'abstention Type I `0.25` vs coût d'erreur critique Type II `18.0`).

| Politique | Util. nette | Écart-type | Couv.% | Err. crit. / ép. | Taux err.% | Surcoût% | Audit% | Budg. final | Sûr% | Réserve% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Abl_No_Reserve_80_20`** (`réserve=0%`) | **110,31** | 35,72 | 56,7 % | **0,03** | **0,04 %** | **4,13 %** | 28,7 % | 20,2 | **100,0 %** | 50,0 % |
| `B4_Fair_Full_CUSUM_EWMA` (calibrée) | 103,89 | 38,51 | 61,5 % | 0,97 | 1,32 % | 9,38 % | 75,7 % | 6,6 | 79,5 % | 22,0 % |
| `B1_Calibrated_Primary_Thresh` | 102,09 | 49,22 | 60,3 % | 0,91 | 1,26 % | 0,45 % | 0,0 % | 15,0 | 85,0 % | 38,0 % |
| **`3_Invariants_Full`** (`réserve=20%`) | **93,21** | **19,56** | 49,6 % | **0,03** | **0,04 %** | **4,22 %** | **25,5 %** | **29,7** | **100,0 %** | **100,0 %** |
| `Abl_EWMA_Anchor` (`réserve=20%`) | 90,76 | 24,63 | 53,4 % | 0,62 | 0,98 % | 3,84 % | 25,2 % | 22,9 | 94,0 % | 89,5 % |
| `Abl_No_Lazy_Gating` (`réserve=20%`) | 90,20 | 17,40 | 48,4 % | 0,02 | 0,03 % | 12,13 % | 77,1 % | 26,5 | 100,0 % | 100,0 % |
| `B2_Fixed_Duty_Cycle` | 37,26 | 111,68 | 59,4 % | 4,21 | 5,92 % | 0,00 % | 0,0 % | 3,8 | 50,0 % | 0,0 % |
| `B3_Random_Abstention` | 20,21 | 112,06 | 55,4 % | 4,50 | 6,77 % | 0,00 % | 0,0 % | 7,7 | 50,0 % | 19,0 % |

* **Ancre fixe vs EWMA :** à `réserve=0%`, le couple ancre fixe + *lazy gating* domine strictement `B4` et `B1` en utilité et en sûreté (**32× moins d'erreurs critiques** : `0,03` vs `0,97`). Sur `Slow_Drift`, `B4` chute à `22,0 %` d'exécutions sûres (`2,98` erreurs/ép.) tandis que l'ancre fixe reste à `100,0 %` (`0,10` erreur/ép.).
* **Efficacité du *lazy gating* :** réduit les audits orthogonaux de **67 %** (`77,1 % -> 25,5 %`) et divise le surcoût de contrôle par près de **3** (`12,13 % -> 4,22 %` ; `2,11 %` en régime nominal) tout en augmentant l'utilité nette (`93,21` vs `90,20`).
* **Réserve 80/20 comme curseur d'assurance Pareto :** sanctuariser un plancher de 20 % coûte `-17,10` points d'utilité en régimes calmes (`110,31 -> 93,21`), achetant **100 % de préservation de réserve** (`29,7` de budget final moyen) et divisant presque par deux la variance (`19,56` vs `35,72`).

---

### Suite 2 — Séries réelles non stationnaires multi-échelles (FRED, 40 % Cal / 60 % OOS)

Trois séries publiques sur échelles hebdomadaire, mensuelle et trimestrielle (`1 808` décisions OOS inédites, capteurs décalés `t-1 -> t`, `B3` moyenné sur `N = 200` graines) :

| Banc (Période OOS, `T`) | `3_Invariants_Full` (`20%`) | `Abl_No_Reserve` (`0%`) | `Abl_No_Lazy` (`20%`) | `B4` (CUSUM+EWMA) | `B1` (Seuil prim.) | `Abl_EWMA_Anchor` | `B0` (Toujours agir) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **R3 : Financier Hebdo** *(NASDAQ+VIX, 2005–2026, `T=1 125`)* | **+329,5** *(3,14 % err, Ovh 6,1 %, Res OUI)* | **+339,7 (#1)** *(3,56 % err, Ovh 5,9 %)* | +285,0 *(3,18 % err, Ovh 14,3 %)* | +279,5 *(4,34 % err, Res non)* | +300,5 *(4,47 % err, Res non)* | +187,5 *(4,34 % err)* | +178,1 *(5,24 % err)* |
| **R2 : Industriel Mensuel** *(INDPRO+UNRATE+FED, 1984–2026, `T=503`)* | **+274,2** *(**1,71 % err**, Ovh 3,3 %, Res OUI)* | **+313,5** *(2,24 % err, Ovh 3,5 %)* | +284,9 *(1,08 % err, Ovh 11,0 %)* | +275,0 *(2,40 % err, Res non)* | **+323,7 (#1)** *(2,47 % err, Res non)* | +237,0 *(2,12 % err)* | +214,3 *(3,71 % err)* |
| **R1 : Macro Trimestriel** *(GDPC1+UNRATE+CPI, 1981–2026, `T=180`)* | +7,6 *(6,98 % err, Res OUI)* | +9,4 *(7,34 % err)* | +24,3 *(5,95 % err)* | +37,7 *(5,71 % err)* | **+98,3 (#1)** *(4,07 % err)* | +64,5 *(3,41 % err)* | -5,8 *(8,33 % err)* |

* **R3 (Financier Hebdo, plus grand banc réel) :** `Abl_No_Reserve` (#1, `+339,7`) et `3_Invariants_Full` (#2, `+329,5`) battent toutes les baselines (`+50,0` pts sur `B4`, `+142,0` pts sur `Abl_EWMA_Anchor`), divisent le surcoût de contrôle par `2,3` face à l'audit continu (`6,11 %` vs `14,32 %`) et préservent `20,1 %` de réserve.
* **R2 (Industriel Mensuel) :** `3_Invariants_Full` obtient le plus bas taux d'erreur critique parmi les politiques *lazy*/baselines (`1,71 %` vs `2,40 %` pour `B4` et `2,47 %` pour `B1`), réduit les audits de `70 %` (`22,3 %` vs `75,9 %`), et `Abl_No_Reserve` devance `B4` de `+38,5` pts.
* **R1 (Macro Trimestriel — cas limite documenté) :** une fois les fuites contemporaines et `.bfill()` retirés, la fusion orthogonale à ancre fixe sous-performe `B1` (`+98,3`) et `Abl_EWMA_Anchor` (`+64,5`). Deux causes sont isolées : (i) `|d_infl|` est un proxy orthogonal bruité des récessions du PIB après 1981, et (ii) la période OOS (`8,3 %` de récessions) est *plus calme* que la fenêtre de calibration (`14,3 %`), ce qui favorise une référence adaptative face à une ancre fixe haute.

---

### Suite 3 — Traces réelles de LLM frontières + vérificateur orthogonal (Metacognitive Profile Atlas v2)

Évalué sur trois modèles réels (`openai/gpt-5.4-nano-2026-03-17`, `anthropic/claude-opus-4-5@20251101`, `google/gemini-3.1-pro-preview`) sur les 3 paires dirigées `(Générateur -> Vérificateur)`, avec pools MMLU strictement disjoints (40 % cal / 60 % OOS) et signaux 100 % boîte noire (`s_prim` = incertitude verbale du générateur ; `s_orth` = désaccord/incertitude croisée du vérificateur ; bilan non stationnaire OOS sur 36 épisodes) :

| Paire dirigée (`Générateur -> Vérificateur`) | AUROC Gén. | Corr. err. (`rho_hat`) | Interception | Verdict pré-crible | Meilleure politique (`Util`, `Err%`) | `3_Invariants_Full` | `Abl_No_Lazy` | `Abl_No_Reserve` |
| :--- | :---: | :---: | :---: | :--- | :--- | :---: | :---: | :---: |
| `gpt-5.4-nano` -> `claude-opus-4-5` | **0,582** | +0,198 | 92,7 % | `USE_FULL_ORTHOGONAL_AUDIT` | `B4` (`+82,7`, `4,79 %`) | `-56,5` (`21,8 %`) | `+41,3` (`4,5 %`) | `-68,1` (`22,8 %`) |
| `gpt-5.4-nano` -> `gemini-3.1-pro` | **0,582** | +0,177 | 92,9 % | `USE_FULL_ORTHOGONAL_AUDIT` | `B4` (`+81,9`, `5,03 %`) | `-63,8` (`23,1 %`) | `+48,9` (`4,6 %`) | `-75,5` (`23,9 %`) |
| `claude-opus-4-5` -> `gemini-3.1-pro` | **0,798** | **+0,599** | 43,8 % | `VERIFIER_CORRELATED` | `B1` (`+132,0`, `2,52 %`) | `+92,9` (`2,5 %`) | `+86,2` (`2,7 %`) | `+126,7` (`2,4 %`) |

Ces traces LLM réelles établissent deux frontières quantitatives directes :

1. **Condition sur la sonde primaire (`AUROC >= 0,70`) :** `gpt-5.4-nano` présente une faible discrimination de confiance (`AUROC = 0,582`). Le *lazy gating* laisse passer ses hallucinations confiantes (`-56,5` / `-63,8`), tandis que l'audit orthogonal continu (`Abl_No_Lazy_Gating` `+41,3` / `+48,9`, `B4` `+82,7` / `+81,9`) ramène le taux d'erreur de `~30 %` à `~4,5 %`.
2. **Condition d'indépendance du vérificateur (`rho_hat < 0,50`) :** lorsque `claude-opus-4-5` (`AUROC = 0,798`) est couplé à `gemini-3.1-pro`, le *lazy gating* redevient gagnant face à l'audit continu (`+92,9` vs `+86,2` avec moitié moins d'audits, et `Abl_No_Reserve` `+126,7` > `B4` `+120,9`), mais la forte corrélation d'erreur inter-modèles (`rho_hat = +0,599`, interception `43,8 %`) retire au second LLM son levier face au simple seuillage primaire (`B1` `+132,0`).

---

## Enveloppe opérationnelle et modes d'échec documentés

| Condition de régime | Résultat observé | Règle opérationnelle (`screen_operating_envelope`) |
| :--- | :--- | :--- |
| `AUROC(s_prim) >= 0,70`, `rho_hat < 0,50`, dérive/chocs persistants | **Les 3 invariants dominent** (Synthétique `100 %` sûr, 32× moins d'erreurs ; R3 `#1`/`#2`, `-57 %` à `-67 %` d'audits) | Activer `SobrietyController` complet (`lazy_gating=True`, `reserve_ratio` dans `[0.0, 0.20]`) |
| `AUROC(s_prim) < 0,70` et `rho_hat < 0,50` | Le *lazy gating* échoue sur les hallucinations confiantes (paires `gpt-5.4-nano`) | Passer `lazy_gating=False` (audit orthogonal continu) ou améliorer la sonde primaire |
| `rho_hat >= 0,50` (vérificateur LLM corrélé) ou `s_orth` bruité | Le vérificateur externe perd son levier (`Opus <-> Gemini`, proxy inflation `R1`) | Utiliser le seuil primaire calibré (`B1`) ou un oracle déterministe non-LLM |
| Flux stationnaire purement i.i.d. / coût d'erreur faible et symétrique | L'hystérésis temporelle ajoute un frein d'abstention inutile | Utiliser une prédiction sélective sans mémoire (sans hystérésis CUSUM) |
| Changement de régime bénin permanent (OOS plus calme que la calibration) | L'ancre fixe reste trop conservatrice (`R1`, Grande Modération) | Recalibrer l'ancre explicitement hors ligne sur données vérifiées (jamais d'EWMA en ligne) |

---

## Reproductibilité (hors ligne, zéro dépendance)

Exécuter l'ensemble des 8 tests unitaires et des 3 suites de bancs en quelques secondes sur CPU standard :

```bash
python -m unittest discover -v
python benchmarks.py --suite all --data-dir ./data
```

Chaque suite peut aussi être lancée séparément (`--suite synthetic`, `--suite real`, `--suite llm`).

---

## Attribution des données

* **Suite 2 :** Séries macroéconomiques et financières publiques de la Réserve fédérale de Saint-Louis (**FRED**, https://fred.stlouisfed.org).
* **Suite 3 :** Traces par modèle issues du **Metacognitive Profile Atlas v2** (Cacioli, J. P., 2026, *arXiv:2605.06673v2*, https://github.com/synthiumjp/metacognitive-profile-atlas), utilisées sous licence **CC BY 4.0**.
