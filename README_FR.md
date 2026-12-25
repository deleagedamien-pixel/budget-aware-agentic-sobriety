# Sobriété Agentique sous Contrainte Budgétaire

> English version: [README.md](README.md)

**Un contrôleur Python sans dépendance externe qui décide quand un agent IA doit agir, solliciter un second vérificateur, s'abstenir ou s'arrêter proprement pour protéger un budget fini.**

**Auteur :** Damien Déléage (`deleagedamien@gmail.com`) | **Licence :** Apache-2.0 | **Prérequis :** Python >= 3.10 (bibliothèque standard uniquement)

---

## 1. Le problème en 3 phrases

Un agent autonome opérant sous un budget fini (tokens, dollars d'API, calcul ou énergie) doit décider à chaque **pas** (`step` : une requête, une tâche ou un appel d'outil) s'il exécute l'**action** ou s'il s'abstient. Appeler un second contrôleur indépendant (**vérificateur orthogonal**) à chaque pas épuise le budget, tandis que ne pas contrôler pendant une dégradation du modèle provoque des défaillances coûteuses (**crashs** : appel d'outil erroné, mauvaise décision métier ou hallucination confiante). `SobrietyController` se place devant votre boucle d'agent pour n'appeler le vérificateur coûteux qu'en cas de doute, suspendre l'action en cas de dérive persistante et s'arrêter proprement avant d'entamer une réserve budgétaire protégée.

### Lexique simple (sans jargon)
* **Pas (`step`) / Action / Crash :** Une tâche entrante (`step`). L'exécuter (`Action.ACT`) rapporte un gain si elle réussit, ou cause un `crash` (forte pénalité + perte budgétaire de remédiation `crash_budget_hit`) si elle échoue. `Action.ABSTAIN` saute l'exécution pour un petit coût réversible.
* **Sonde primaire (`sp`) vs Vérificateur orthogonal (`so`) :** Deux scores de risque dans `[0, 1]` (`0` = sûr, `1` = risqué). `sp` est peu coûteux et évalué à chaque pas (ex. `1 - confiance_générateur`). `so` est coûteux et appelé uniquement quand le contrôleur le demande (ex. un second modèle, un validateur de schéma ou un capteur indépendant).
* **CUSUM borné (ancre fixe) :** Un compteur qui cumule les hausses de risque au-dessus d'une référence fixe calibrée (`mu_ref`), plafonné à `cusum_max` pour que la reprise reste rapide après une longue crise.
* **Plancher de réserve (`reserve_ratio`) :** Une part du budget total (ex. `0.20` = 20 %) sanctuarisée pour un arrêt propre, une sauvegarde ou un relais humain.

---

## 2. Quand l'utiliser — et quand NE PAS l'utiliser

Avant le déploiement, lancez `screen_operating_envelope()` (ou laissez `calibrate_controller()` le faire) sur un historique étiqueté de calibration :

| Votre situation | Comportement observé | Recommandation de `screen_operating_envelope` |
| :--- | :--- | :--- |
| Sonde primaire discriminante (`AUROC >= 0,70`), vérificateur peu corrélé (`rho < 0,50`) et dérive/chocs persistants | **Zone optimale :** le filtrage paresseux réduit les audits de ~55–68 % tout en protégeant sûreté et réserve | Contrôleur complet (`use_orthogonal_verifier=True`, `lazy_gating=True`, `use_temporal_cusum=True`) |
| Sonde primaire faible (`AUROC < 0,70`), vérificateur indépendant (`rho < 0,50`) | Le filtrage paresseux laisse passer les erreurs confiantes (observé sur `gpt-5.4-nano`) | Désactiver le filtrage paresseux (`lazy_gating=False`) pour auditer à chaque pas, ou améliorer la sonde primaire |
| Le vérificateur fait les mêmes erreurs que le générateur (`rho >= 0,50`) | L'audit par un second LLM gaspille le budget (observé sur `Claude Opus 4.5 -> Gemini 3.1 Pro`) | Couper l'audit LLM externe (`use_orthogonal_verifier=False`) ; utiliser le signal primaire seul ou un oracle déterministe non-LLM (exécuteur de code, parseur, règles) |
| Flux purement i.i.d. sans persistance temporelle, ou erreurs peu coûteuses et symétriques | La mémoire temporelle ajoute un frein d'abstention inutile | Prédiction sélective sans mémoire (`use_temporal_cusum=False`) |
| L'environnement devient durablement plus calme que la période de calibration | Une ancre fixe reste trop conservatrice (observé sur FRED `R1`) | Recalibrer explicitement hors ligne sur des données récentes vérifiées (ne pas adapter silencieusement en ligne) |

---

## 3. Démarrage rapide et exemple complet exécutable

### Installation
Aucun `pip install` nécessaire — Python >= 3.10 standard uniquement :

```bash
git clone [https://github.com/deleagedamien-pixel/budget-aware-agentic-sobriety](https://github.com/deleagedamien-pixel/budget-aware-agentic-sobriety).git
cd budget-aware-agentic-sobriety
python example_agent.py
python -m unittest discover -v
```

Pour l'intégrer à votre projet, copiez simplement `sobriety_controller.py`.

### Boucle d'agent minimale (de bout en bout)

```python
from sobriety_controller import (
    Action,
    ControllerConfig,
    SobrietyController,
    llm_risk_signals,
)

cfg = ControllerConfig(
    budget_cap=45.0,          # Budget total de la session
    reserve_ratio=0.20,       # Sanctuarise 20 % (= 9.0) comme plancher intouchable
    c_action=1.0,             # Coût d'exécution d'une action
    c_cheap_probe=0.003,      # Coût de lecture de la sonde primaire
    c_orth_audit=0.08,        # Coût d'appel du vérificateur orthogonal
    max_crash_budget_hit=2.5, # Perte budgétaire max d'un crash (provisionnée avant ACT)
    mu_ref=0.25,              # Référence nominale calibrée (voir Section 4)
    cusum_hi=0.45,            # Seuil d'alerte de dérive calibré
)
ctrl = SobrietyController(cfg)

for task in incoming_tasks:
    # 1. Exécuter votre générateur (renvoie réponse + confiance dans [0, 1] ou [0, 100])
    gen_ans, gen_conf = run_generator(task)
    sp, _ = llm_risk_signals(gen_conf)

    # 2. N'appeler le vérificateur coûteux que si le contrôleur le demande
    so = None
    if ctrl.should_audit(sp):
        ver_ans, ver_conf = run_verifier(task)
        _, so = llm_risk_signals(gen_conf, gen_ans, ver_ans, ver_conf)

    # 3. Demander la décision : ACT, ABSTAIN ou HALT
    decision = ctrl.decide(sp=sp, so=so)

    if decision.action == Action.HALT:
        # HALT est définitif tant que ctrl.reset() n'est pas appelé
        trigger_safe_handoff(budget_left=decision.budget_remaining)
        break
    elif decision.action == Action.ABSTAIN:
        defer_to_human_or_fallback(task, reason=decision.reason)
    else:
        crashed = execute_action(gen_ans)
        if crashed:
            ctrl.record_outcome(is_crash=True, crash_budget_hit=2.5)

# À l'ouverture d'une nouvelle fenêtre budgétaire :
ctrl.reset()
```

Consultez [`example_agent.py`](example_agent.py) pour une démonstration autonome exécutable illustrant calibration, abstention en crise, reprise en 2 pas, arrêt `HALT` sur le plancher de réserve et `reset()`.

---

## 4. Calibrer sur vos propres données

Les valeurs par défaut (`mu_ref=0.36`, `cusum_hi=0.60`) viennent du banc synthétique et **ne doivent pas** être reprises aveuglément en production. Utilisez `calibrate_controller()` sur un historique étiqueté (strictement séparé de la production) :

```python
from sobriety_controller import (
    ControllerConfig,
    calibrate_controller,
    compute_auroc,
    compute_error_correlation,
    llm_risk_signals,
)

cal_sp, cal_so = [], []
for gen_conf, gen_ans, _, ver_ans, ver_conf, _ in calibration_logs:
    sp, so = llm_risk_signals(gen_conf, gen_ans, ver_ans, ver_conf)
    cal_sp.append(sp)
    cal_so.append(so)

gen_ok = [row[2] for row in calibration_logs]
ver_ok = [row[5] for row in calibration_logs]

# Optionnel : inspecter directement les diagnostics
auroc = compute_auroc(gen_ok, [1.0 - s for s in cal_sp])
rho = compute_error_correlation(gen_ok, ver_ok)

# Calibre les seuils ET câble automatiquement les drapeaux du pré-crible
cal = calibrate_controller(
    s_prim=cal_sp,
    is_crash=[not ok for ok in gen_ok],
    s_orth=cal_so,
    ver_correct=ver_ok,
    base_config=ControllerConfig(budget_cap=95.0, reserve_ratio=0.20, max_crash_budget_hit=2.5),
    gain=1.5,
    c_type1_abstain=0.25,
    c_type2_crash=10.0,
    crash_budget_hit=2.5,
    has_temporal_drift=True,
)
ctrl = SobrietyController(cal.config)  # Prêt à l'emploi
```

---

## 5. Référence API (`sobriety_controller.py`)

* **`ControllerConfig(...)`** : configuration immuable (`budget_cap`, `reserve_ratio`, `c_action`, `c_cheap_probe`, `c_orth_audit`, `max_crash_budget_hit`, `mu_ref`, `cusum_hi`, `cusum_max` anti-windup par défaut égal à `cusum_hi`, `hyst_steps=2`, `use_orthogonal_verifier`, `lazy_gating`, `use_temporal_cusum`).
* **`SobrietyController(cfg)`** :
  * `should_audit(sp) -> bool` : indique s'il faut solliciter le vérificateur orthogonal (toujours `False` si arrêté ou si `use_orthogonal_verifier=False`).
  * `decide(sp, so=None, act_cost=None) -> Decision` : met à jour l'état et renvoie un `Decision`. **`Action.HALT` est définitif** (coût nul ensuite) jusqu'à `reset()`.
  * `record_outcome(is_crash, crash_budget_hit=0.0)` : impute la perte budgétaire d'un crash sans jamais passer sous `0.0` ; signale `reserve_breached = True` et arrête si un crash imprévu dépasse `max_crash_budget_hit`.
  * `status() -> dict` / `reset() -> None` : inspection d'état ou réinitialisation pour un nouveau budget.
* **`Decision`** : `action` (`ACT`/`ABSTAIN`/`HALT`), `reliable` (`True` uniquement sur `ACT`), `did_audit`, `ctrl_cost`, `signal`, `cusum`, `budget_remaining`, `reason`.
* **`llm_risk_signals(...)`**, **`screen_operating_envelope(...)`** (avec `.controller_flags()`), **`compute_auroc(...)`**, **`compute_error_correlation(...)`**, **`calibrate_controller(...)`**, **`causal_rolling_std(...)`**, **`causal_expanding_std(...)`**.

---

## 6. Résumé des benchmarks (v3, comparaison à réserve égale)

Tous les chiffres sont reproductibles hors ligne par `python benchmarks.py --suite all --data-dir ./data`. Toutes les politiques à réserve 20 % atteignent **100,0 % d'intégrité de réserve (0 rupture)**. Les tableaux complets des 11 politiques et la sensibilité au coût du vérificateur (`c_orth` dans `0.08 / 0.50 / 1.00`) figurent dans **[`BENCHMARKS_FR.md`](BENCHMARKS_FR.md)**.

| Banc (Hors-échantillon) | `3_Invariants_Full` (rés. 20 %) | `B1_With_Reserve_20` (rés. 20 %) | `B4_With_Reserve_20` (rés. 20 %) | `Abl_No_Reserve` (rés. 0 %) | Meilleure baseline 0 % | Verdict synthétique |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Suite 1 : Synthétique** *(200 ép.)* | **+88,58** *(0,04 % err, 24,8 % aud, 100 % sûr)* | +85,33 *(1,09 % err, 90,5 % sûr)* | +82,48 *(1,09 % err, 54,6 % aud, 99 % sûr)* | **+110,35 (#1)** *(0,04 % err, 100 % sûr)* | `B1` +102,09 *(1,26 % err, 85 % sûr)* | Vainqueur à 0 % comme à 20 % ; la réserve 20 % échange `-21,8` pts d'utilité contre 100 % de plancher garanti et une variance divisée par 2 (`15,6` vs `35,8`) |
| **Suite 2 / R3 : Financier Hebdo** *(T=1 125)* | **+264,1** *(3,64 % err, 24,2 % aud)* | +182,7 *(4,46 % err)* | +128,2 *(4,62 % err, 53,6 % aud)* | **+371,6 (#1)** *(3,85 % err, 31,0 % aud)* | `B1` +300,5 *(4,47 % err)* | Net #1 à 0 % (`+71` vs `B1`) et à 20 % (`+81` vs `B1_Res`, `+136` vs `B4_Res`) |
| **Suite 2 / R2 : Industriel Mensuel** *(T=503)* | +289,8 *(1,37 % err, 23,3 % aud)* | **+341,1** *(0,99 % err)* | +322,9 *(0,71 % err, 68,6 % aud)* | +293,6 *(2,54 % err)* | `B4` **+371,4** *(1,42 % err)* | **Sous-performe** `B1_Res` et `B4` calibrés ; bat `B0` (+214,3) et `Abl_No_Lazy` (+283,2) avec 69 % d'audits en moins |
| **Suite 2 / R1 : Macro Trimestriel** *(T=180)* | +24,9 *(5,75 % err)* | **+90,1** *(3,06 % err)* | +47,6 *(4,71 % err)* | +35,5 *(6,14 % err)* | `B1` **+98,3** *(4,07 % err)* | **Cas limite :** proxy inflation bruité + période OOS plus calme que la calibration |
| **Suite 3 : `gpt-5.4-nano` -> `Opus 4.5`** *(AUROC 0,582)* | -54,3 *(21,4 % err)* | -64,4 *(26,9 % err)* | **+64,6** *(4,31 % err, 73,2 % aud)* | -66,9 *(22,6 % err)* | `B4` **+92,7** *(4,23 % err)* | **Pré-crible : `USE_FULL_ORTHOGONAL_AUDIT`** (`Abl_No_Lazy` atteint `+48,0`, `4,45 %` err) |
| **Suite 3 : `gpt-5.4-nano` -> `Gemini 3.1 Pro`** *(AUROC 0,582)* | -62,3 *(22,9 % err)* | -51,7 *(20,9 % err)* | **+66,6** *(4,10 % err, 73,3 % aud)* | -75,0 *(23,8 % err)* | `B4` **+92,6** *(4,32 % err)* | Réplication identique (`Abl_No_Lazy` atteint `+50,6`, `4,72 %` err) |
| **Suite 3 : `Opus 4.5` -> `Gemini 3.1 Pro`** *(rho +0,599)* | +88,9 *(2,58 % err, 28,8 % aud)* | **+99,7** *(1,88 % err)* | +80,8 *(2,94 % err, 55,2 % aud)* | +127,2 *(2,39 % err)* | `B1` **+132,0** *(2,52 % err)* | **Pré-crible : `VERIFIER_CORRELATED`** ; `B0_Always_Act` (`+107,7`) bat aussi `3_Invariants_Full` (`+88,9`), confirmant qu'il faut couper l'audit LLM ici |

*Définitions :* `Safe%` = part des épisodes avec `<= 2` erreurs critiques et aucune faillite. `Ovh%` = `100 * coût_total_contrôle / coût_total_actions`.

---

## 7. Limites connues et nuances honnêtes

1. **Garantie de réserve conditionnée à `max_crash_budget_hit` :** `decide()` provisionne `max_crash_budget_hit` avant chaque `ACT` et protège le plancher avant chaque `ABSTAIN`. Tant qu'un crash reste `<= max_crash_budget_hit`, le plancher est mathématiquement inviolable. Si un crash externe imprévu dépasse ce plafond, `record_outcome()` impute la perte réelle, passe `reserve_breached = True` et arrête le contrôleur.
2. **Vitesse de reprise et `cusum_max` :** Avec le plafond anti-windup par défaut (`cusum_max = cusum_hi`), la reprise après une crise arbitrairement longue s'effectue en `hyst_steps` (2) pas calmes consécutifs dès que le signal redescend sous `mu_ref - sig_lo_delta`.
3. **Séries FRED statiques révisées :** La Suite 2 impose un décalage strict `t-1 -> t` sans `.bfill()` (vérifié par test unitaire de mutation du futur), mais les CSV FRED fournis contiennent les séries révisées a posteriori, et non des millésimes temps réel ALFRED avec délais de publication.
4. **Vérificateur synthétique favorable :** Dans la Suite 1, `s_orth` est le risque latent bruité (`std=0.10`), soit un vérificateur proche de l'idéal. La Suite 3 éprouve volontairement le cas opposé sur de vraies traces LLM bruitées ou corrélées.
5. **Coût réaliste d'un vérificateur LLM :** Le ratio de base `c_orth_audit = 0.08` contre `c_action = 1.0` modélise un vérificateur léger ou une action métier coûteuse. Si le vérificateur est un second LLM frontière facturé `0.50` ou `1.00`, le surcoût de l'audit continu grimpe à `103 %–210 %` du coût d'action (voir les tableaux de sensibilité dans [`BENCHMARKS_FR.md`](BENCHMARKS_FR.md)).
6. **Traces LLM hors ligne mono-tour :** La Suite 3 rejoue des items MMLU réels (Cacioli, 2026) sous régimes non stationnaires simulés, pas encore une boucle d'agent multi-tours avec appels d'outils en production.

---

## Attribution des données
* **Suite 2 :** Federal Reserve Economic Data (**FRED**, Federal Reserve Bank of St. Louis, https://fred.stlouisfed.org).
* **Suite 3 :** **Metacognitive Profile Atlas v2** (Cacioli, J. P., 2026, *arXiv:2605.06673v2*, https://github.com/synthiumjp/metacognitive-profile-atlas), CC BY 4.0.
