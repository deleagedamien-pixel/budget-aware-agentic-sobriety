# Note Technique : Sobriété Agentique sous Contrainte Budgétaire
> English version : [TECHNICAL_NOTE.md](TECHNICAL_NOTE.md)

**Filtrage Orthogonal Paresseux, Détection de Dérive à Ancre Fixe et Abstention à Réserve Configurable sous Ressources Finies**

**Auteur :** Damien Déléage (`deleagedamien@gmail.com`)  
**Date :** Décembre 2026  
**Licence :** Apache-2.0  
**Implémentation :** `sobriety_controller.py`, `benchmarks.py`, `test_controller.py` (Python >= 3.10, bibliothèque standard uniquement)

---

## 1. Formulation du problème

Considérons un agent séquentiel opérant sur un horizon discret `t = 0, ..., T-1` sous une enveloppe finie de ressources `B_0 > 0` (calcul, tokens ou énergie). À chaque pas `t`, exécuter une action coûte `c_act > 0` et rapporte un gain `g_t > 0` en cas de succès, ou inflige une pénalité d'utilité asymétrique de Type II `C_II >> C_I` augmentée d'une perte budgétaire de remédiation `b_crash > 0` en cas d'erreur critique. S'abstenir ou s'arrêter entraîne une pénalité réversible de Type I `C_I`.

L'agent observe une sonde de risque primaire bon marché `s_prim,t` dans `[0, 1]` au coût `c_probe` et peut solliciter un vérificateur orthogonal coûteux `s_orth,t` dans `[0, 1]` au coût `c_orth >> c_probe`. Sous budget fini `B_0`, trois défaillances couplées apparaissent :

1. **Drain de sur-surveillance :** la vérification inconditionnelle réduit le nombre d'actions exécutables et accélère l'épuisement budgétaire.
2. **Absorption de dérive par ancre glissante :** une moyenne mobile (EWMA) intègre la dérive lente dans la référence nominale, masquant la hausse du risque de défaillance.
3. **Épuisement sans plancher :** agir jusqu'à `B_t = 0` supprime toute marge pour un arrêt propre, une sauvegarde d'état ou un relais humain.

---

## 2. Contrôleur à trois invariants et pré-crible d'enveloppe

`SobrietyController` combine trois mécanismes minimaux sous comptabilité budgétaire strictement non négative (`B_t >= 0`) :

1. **Filtrage Réflexif Paresseux sensible à l'alerte :** en régime nominal (`alert_active == False`), le vérificateur orthogonal est invoqué si et seulement si `s_prim,t > tau_trig`, `S_t > 0.65 * h`, ou sur battement périodique (`t mod 6 == 0`). En état d'alerte (`alert_active == True`), les audits coûteux sont suspendus tant que `s_prim,t > tau_trig` et déclenchés uniquement sur battement périodique ou si `s_prim,t <= tau_trig` pour confirmer le retour au calme. En cas d'audit, le signal fusionné vaut `z_t = (1 - w) * s_prim,t + w * s_orth,t` (`w = 0.70`), sinon `z_t = s_prim,t`.
2. **CUSUM à Ancre Fixe + Hystérésis à 2 pas :** à partir d'une référence fixe `mu_ref` calibrée sur un préfixe dédié, la statistique unilatérale évolue selon `S_t = max(0, S_{t-1} + z_t - mu_ref)` (avec décroissance `delta = 0.08` lors des abstentions). L'alerte s'enclenche si `S_t >= h` ou `z_t >= mu_ref + Delta_hi`, et ne se lève qu'après 2 pas calmes consécutifs (`S_t <= 0.45 * h` et `z_t < mu_ref - 0.02`). Sur séries réelles, la normalisation d'échelle `sigma_t` est strictement causale (calculée sur `[0, ..., t-1]` ou `[t-w, ..., t-1]`, sans `.bfill()`).
3. **Plancher de Réserve Configurable (`reserve_ratio`) et Arrêt Terminal `HALT` :** si une action devait franchir `B_res = reserve_ratio * B_0`, le contrôleur émet `Action.HALT` (`reliable=False`) avec coût nul ensuite (`reserve_ratio = 0.0` maximise l'utilité ; `0.20` garantit une réserve protégée 80/20).

### Pré-crible empirique avant déploiement

`screen_operating_envelope(auroc_prim, error_corr, has_temporal_drift)` évalue deux diagnostics sur la fenêtre de calibration :
* **Discrimination de la sonde primaire (`AUROC(s_prim) >= 0,70`) :** en dessous de `0,70`, le *lazy gating* laisse passer les erreurs confiantes et doit être désactivé (`lazy_gating=False`).
* **Indépendance du vérificateur (`rho_hat < 0,50`) :** au-dessus de `0,50`, générateur et vérificateur partagent les mêmes angles morts ; l'audit LLM externe perd son levier face au seuil primaire ou à un oracle déterministe non-LLM.

---

## 3. Protocole expérimental et garanties d'équité

Toutes les expériences sont reproduites à l'identique par `python benchmarks.py --suite all --data-dir ./data` :
* **Prix des capteurs identique :** `c_probe = 0.003` et `c_orth = 0.08` pour toutes les politiques (aucun rabais caché).
* **Parité d'information :** `B4_Fair_Full_CUSUM_EWMA` reçoit exactement le même signal fusionné `(s_prim, s_orth)` que le contrôleur.
* **Arrêt terminal `HALT` propre :** zéro dépense après épuisement (`Min Final_Budget == 0.0000` vérifié par assertion).
* **Séparation stricte Calibration / Test :** tous les hyperparamètres (`3_Invariants_Full`, `B1`, `B4`) sont réglés selon le même objectif d'utilité sur la fenêtre de calibration puis gelés sur les données OOS.
* **Tests unitaires automatiques (`test_controller.py`) :** 8 tests vérifient la non-négativité du budget, la réserve 80/20, la parcimonie du *lazy gating* en alerte, l'hystérésis à 2 pas sans battement, la capture de dérive lente, l'absence de fuite future (test de mutation du futur), le routage du pré-crible et le déterminisme bit-à-bit.

---

## 4. Résultats quantitatifs hors-échantillon

### 4.1 Suite 1 : Banc synthétique stratifié (50 graines inédites × 4 régimes = 200 épisodes)

Budget `95.0`, `C_I = 0.25`, `C_II = 18.0`, `b_crash = 4.0`, calibration sur graines `0..14`, test sur graines `1000..1049` (tirages communs) :

| Politique | Util. nette | Écart-type | Couv.% | Err. crit. | Taux err.% | Surcoût% | Audit% | Budg. final | Sûr% | Réserve% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Abl_No_Reserve_80_20` (0 %) | **110,31** | 35,72 | 56,7 | **0,03** | **0,04** | **4,13** | 28,7 | 20,2 | **100,0** | 50,0 |
| `B4_Fair_Full_CUSUM_EWMA` | 103,89 | 38,51 | 61,5 | 0,97 | 1,32 | 9,38 | 75,7 | 6,6 | 79,5 | 22,0 |
| `B1_Calibrated_Primary_Thresh` | 102,09 | 49,22 | 60,3 | 0,91 | 1,26 | 0,45 | 0,0 | 15,0 | 85,0 | 38,0 |
| `3_Invariants_Full` (20 %) | **93,21** | **19,56** | 49,6 | **0,03** | **0,04** | **4,22** | **25,5** | **29,7** | **100,0** | **100,0** |
| `Abl_EWMA_Anchor` (20 %) | 90,76 | 24,63 | 53,4 | 0,62 | 0,98 | 3,84 | 25,2 | 22,9 | 94,0 | 89,5 |
| `Abl_No_Lazy_Gating` (20 %) | 90,20 | 17,40 | 48,4 | 0,02 | 0,03 | 12,13 | 77,1 | 26,5 | 100,0 | 100,0 |
| `B2_Fixed_Duty_Cycle` | 37,26 | 111,68 | 59,4 | 4,21 | 5,92 | 0,00 | 0,0 | 3,8 | 50,0 | 0,0 |
| `B3_Random_Abstention` | 20,21 | 112,06 | 55,4 | 4,50 | 6,77 | 0,00 | 0,0 | 7,7 | 50,0 | 19,0 |

* **Dérive lente (`Slow_Drift`) :** `3_Invariants_Full` atteint `68,83` d'utilité, `0,10` erreur/ép., `100,0 %` d'exécutions sûres (`6,81 %` de surcoût) contre `B4` (`68,64`, `2,98` erreurs/ép., `22,0 %` sûr) et `Abl_EWMA_Anchor` (`1,86` erreur/ép., `80,0 %` sûr).
* **Rupture brusque (`Abrupt_Shift`) :** `3_Invariants_Full` atteint `82,77`, `0,00` erreur, `4,01 %` de surcoût contre `Abl_No_Lazy_Gating` (`17,48 %` de surcoût) et `B4` (`68,79`, `0,92` erreur, `16,85 %` de surcoût).
* **Régime nominal :** le surcoût *lazy* descend à `2,11 %` (vs `8,04 %` en continu) ; la réserve 20 % coûte `-17,10` pts globaux en échange de `100,0 %` de réserve intacte et d'un écart-type réduit de `35,72` à `19,56`.

### 4.2 Suite 2 : Séries réelles économiques et financières (FRED, 40 % Cal / 60 % OOS)

Capteurs strictement décalés (`t-1 -> t`), budget adimensionnel `B_0 = 0.80 * T_OOS`, `B3` moyenné sur `N = 200` graines :

* **R3 — Financier Hebdo (`NASDAQCOM` + `VIXCLS`, OOS 2005–2026, `T = 1 125`, 63 chocs) :** `Abl_No_Reserve_80_20` termine **#1** (`+339,7`, `3,56 %` err., `5,88 %` surcoût) et `3_Invariants_Full` **#2** (`+329,5`, `3,14 %` err., `6,11 %` surcoût, réserve `20,1 %` intacte), devant `B1` (`+300,5`), `Abl_No_Lazy_Gating` (`+285,0`, `14,32 %` surcoût), `B4` (`+279,5`), `Abl_EWMA_Anchor` (`+187,5`) et `B0` (`+178,1`).
* **R2 — Industriel Mensuel (`INDPRO` + `UNRATE` + `FEDFUNDS`, OOS 1984–2026, `T = 503`, 24 chocs) :** `B1` obtient `+323,7` (`2,47 %` err., `0,0 %` budget final), `Abl_No_Reserve_80_20` `+313,5` (`2,24 %` err., `+38,5` pts sur `B4`), et `3_Invariants_Full` `+274,2` avec le plus bas taux d'erreur critique *lazy*/baselines (`1,71 %`, 5 erreurs vs 8 pour `B4` et 9 pour `B1`), `-70 %` d'audits et `20,1 %` de réserve intacte.
* **R1 — Macro Trimestriel (`GDPC1` + `UNRATE` + `CPIAUCSL`, OOS 1981–2026, `T = 180`, 15 chocs — cas limite) :** `B1` (`+98,3`, `4,07 %` err.) et `Abl_EWMA_Anchor` (`+64,5`, `3,41 %` err.) battent `3_Invariants_Full` (`+7,6`, `6,98 %` err.), en raison d'un capteur orthogonal bruité (`|d_infl|`) et d'une période OOS plus calme (`8,3 %` de récessions) que la calibration (`14,3 %`).

### 4.3 Suite 3 : Traces réelles de LLM frontières + vérificateur orthogonal (Atlas v2)

Trois modèles sur pools MMLU stratifiés disjoints 40/60 (`T_OOS = 150`, 36 épisodes non stationnaires ; `g = 1.50`, `C_II = 8.0`, `b_crash = 2.5`) :

* **Paire 1 (`openai/gpt-5.4-nano`, AUROC `0,582` -> `anthropic/claude-opus-4-5`, `rho_hat = +0,198`, interception `92,7 %`) :** le *lazy gating* échoue (`3_Invariants_Full` `-56,5`, `21,77 %` err.) ; l'audit orthogonal continu réussit (`B4` `+82,7`, `4,79 %` err. ; `Abl_No_Lazy_Gating` `+41,3`, `4,52 %` err., `94,4 %` réserve).
* **Paire 2 (`openai/gpt-5.4-nano`, AUROC `0,582` -> `google/gemini-3.1-pro`, `rho_hat = +0,177`, interception `92,9 %`) :** réplication exacte (`3_Invariants_Full` `-63,8`, `23,11 %` err. vs `B4` `+81,9`, `5,03 %` err. ; `Abl_No_Lazy_Gating` `+48,9`, `4,63 %` err., `100,0 %` réserve).
* **Paire 3 (`anthropic/claude-opus-4-5`, AUROC `0,798` -> `google/gemini-3.1-pro`, `rho_hat = +0,599`, interception `43,8 %`) :** avec une sonde primaire fiable, le *lazy gating* surpasse à nouveau l'audit continu (`Abl_No_Reserve` `+126,7` > `B4` `+120,9` avec `47 %` d'audits en moins ; `3_Invariants_Full` `+92,9` > `Abl_No_Lazy_Gating` `+86,2` avec `49 %` d'audits en moins), mais la corrélation d'erreur élevée (`+0,599`) laisse le seuil primaire (`B1`, `+132,0`) en tête.

---

## 5. Limites et pistes ouvertes

1. **Recalibration hors ligne sous dérive bénigne permanente :** une ancre fixe évite la cécité à la dérive lors des dégradations mais reste conservatrice si l'environnement devient durablement plus calme (`R1`). Toute recalibration sûre doit s'appuyer sur des ancres vérifiées hors ligne, jamais sur un EWMA en ligne.
2. **Corrélation des vérificateurs LLM :** deux modèles frontières partagent une part importante de leurs erreurs (`rho_hat ~ 0,60`). Une vraie orthogonalité pour des générateurs forts repose sur des oracles déterministes non-LLM (exécuteurs de code, schémas, assertions comptables).
3. **Flux i.i.d. sans persistance temporelle :** sur des requêtes indépendantes sans dérive de régime, l'hystérésis à 2 pas pénalise la couverture par rapport à une prédiction sélective sans mémoire.

---

## 6. Références et provenance des données

* Federal Reserve Economic Data (**FRED**), Federal Reserve Bank of St. Louis (`GDPC1`, `UNRATE`, `CPIAUCSL`, `INDPRO`, `FEDFUNDS`, `NASDAQCOM`, `VIXCLS`).
* Cacioli, J. P. (2026). *The Metacognitive Profile Atlas: Domain-level confidence discrimination in 33 frontier LLMs on MMLU.* arXiv:2605.06673v2 (CC BY 4.0).
