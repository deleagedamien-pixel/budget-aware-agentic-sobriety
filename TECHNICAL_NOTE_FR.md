# Note Technique : Sobriété Agentique sous Contrainte Budgétaire (v3)

> English version: [TECHNICAL_NOTE.md](TECHNICAL_NOTE.md) | PDF (EN): [TECHNICAL_NOTE.pdf](TECHNICAL_NOTE.pdf)

**Filtrage Orthogonal Paresseux, Détection de Dérive à Ancre Fixe Bornée et Abstention à Réserve Garantie sous Ressources Finies**

**Auteur :** Damien Déléage (`deleagedamien@gmail.com`)
**Date :** Décembre 2026 | **Licence :** Apache-2.0
**Code :** `sobriety_controller.py`, `example_agent.py`, `benchmarks.py`, `test_controller.py` (Python >= 3.10 stdlib uniquement)

---

## 1. Formulation du problème

Considérons un agent séquentiel opérant sur un horizon discret `t = 0, ..., T-1` sous une enveloppe finie `B_0 > 0` (calcul, tokens ou énergie). Exécuter une action coûte `c_act > 0` et rapporte `g_t > 0` en cas de succès, ou inflige une pénalité asymétrique de Type II `C_II >> C_I` augmentée d'une perte budgétaire `b_crash > 0` en cas d'erreur critique. S'abstenir ou s'arrêter entraîne une pénalité réversible `C_I`.

L'agent observe une sonde primaire bon marché `s_prim,t in [0, 1]` (coût `c_probe`) et peut solliciter un vérificateur orthogonal coûteux `s_orth,t in [0, 1]` (coût `c_orth >> c_probe`). Sous budget fini `B_0`, trois défaillances couplées apparaissent : (1) drain de sur-surveillance par audit inconditionnel, (2) absorption de dérive sous ancre glissante EWMA, et (3) épuisement sans plancher supprimant toute marge d'arrêt propre ou de relais humain.

---

## 2. Contrôleur à trois invariants et pré-crible d'enveloppe

`SobrietyController` combine trois invariants composables sous comptabilité budgétaire non négative (`B_t >= 0`) :

1. **Filtrage Réflexif Paresseux sensible à l'alerte :** lorsque `use_orthogonal_verifier=True` et `lazy_gating=True`, `s_orth` est sollicité en régime nominal ssi `s_prim > trigger_sp`, `S_t > 0.65 * h`, ou sur battement (`t mod H == 0`, `H = 6`). En état d'alerte, les audits coûteux sont suspendus tant que `s_prim > trigger_sp` et déclenchés uniquement sur battement ou si `s_prim <= trigger_sp` pour confirmer le retour au calme. Signal fusionné : `z_t = (1 - w) * s_prim + w * s_orth` (`w = 0.70`) si audité, sinon `z_t = s_prim`.
2. **CUSUM à Ancre Fixe Borné (Anti-Windup) + Hystérésis à 2 pas :** à partir d'une ancre fixe `mu_ref` calibrée sur un préfixe dédié, `S_t = min(cusum_max, max(0, S_{t-1} + z_t - mu_ref))` (`cusum_max = cusum_hi` par défaut, décroissance `0.08` lors des abstentions). L'alerte s'enclenche si `S_t >= cusum_hi` ou `z_t >= mu_ref + sig_hi_delta` et se lève après `hyst_steps = 2` pas calmes consécutifs (`S_t <= 0.45 * cusum_hi` et `z_t < mu_ref - sig_lo_delta`). Le plafonnement supprime l'emballage après une crise longue.
3. **Plancher de Réserve Garanti et Arrêt Terminal `HALT` :** lorsque `reserve_ratio > 0`, `decide()` émet un arrêt terminal propre (`Action.HALT`, `reliable=False`, dépense nulle jusqu'à `reset()`) si un `ABSTAIN` franchirait `B_res = reserve_ratio * B_0` OU si un `ACT` augmenté de sa perte de crash maximale déclarée (`max_crash_budget_hit`) franchirait `B_res`. Tout crash borné (`b_crash <= max_crash_budget_hit`) préserve donc mathématiquement `B_res`. Un crash imprévu dépassant ce plafond est imputé honnêtement, lève `reserve_breached = True` et arrête le contrôleur.

### Pré-crible et outils de calibration
`screen_operating_envelope(auroc_prim, error_corr, has_temporal_drift)` renvoie `.controller_flags()` (`use_orthogonal_verifier`, `lazy_gating`, `use_temporal_cusum`) :
* `error_corr >= 0.50` -> coupe l'audit orthogonal (`use_orthogonal_verifier=False`, `lazy_gating_allowed=False`).
* `auroc_prim < 0.70` et `error_corr < 0.50` -> impose l'audit continu (`use_orthogonal_verifier=True`, `lazy_gating_allowed=False`).
* `not has_temporal_drift` -> désactive la mémoire temporelle (`use_temporal_cusum=False`).
`llm_risk_signals()` et `calibrate_controller()` exposent l'extraction de signaux et la calibration directement dans `sobriety_controller.py`.

---

## 3. Protocole expérimental et vérification

Tous les résultats se reproduisent via `python benchmarks.py --suite all --data-dir ./data` et 13 tests unitaires (`python -m unittest discover -v`), incluant les tests adversariaux sur la garantie de réserve (crash + abstention), l'anti-windup après 30 pas en crise, la coupure d'audit sur vérificateur corrélé et la non-fuite future. Chaque banc compare les politiques **à réserve égale** (0 % vs 0 % et 20 % vs 20 %, avec `B1_With_Reserve_20` et `B4_With_Reserve_20`), à CUSUM borné identique et avec 0 rupture de réserve.

---

## 4. Résultats quantitatifs hors-échantillon (v3)

### 4.1 Suite 1 : Banc synthétique stratifié (200 épisodes inédits)
Budget `95.0`, `C_I = 0.25`, `C_II = 18.0`, `b_crash = 4.0`.
* **Réserve 0 % :** `Abl_No_Reserve_80_20` est #1 (`110,35`, `0,04 %` err., `100,0 %` sûr) devant `B1` (`102,09`, `1,26 %` err., `85,0 %` sûr), `B4` (`87,01`, `2,75 %` err., `57,0 %` sûr) et `B0` (`86,28`, `53,5 %` sûr).
* **Réserve 20 % (100 % préservée) :** `3_Invariants_Full` est #1 (`88,58`, écart-type `15,56`, `0,04 %` err., `24,8 %` aud., `100,0 %` sûr) devant `Abl_No_Lazy_Gating` (`85,46`, `75,6 %` aud.), `B1_With_Reserve_20` (`85,33`, `1,09 %` err., `90,5 %` sûr), `B4_With_Reserve_20` (`82,48`, `1,09 %` err., `54,6 %` aud.) et `Abl_EWMA_Anchor` (`82,19`, `1,44 %` err.).

### 4.2 Suite 2 : Séries réelles multi-échelles (FRED, 40 % Cal / 60 % OOS)
Variables strictement décalées `t-1 -> t` sur CSV FRED statiques révisés (et non millésimes temps réel ALFRED) :
* **R3 Financier Hebdo (`T = 1 125`) :** `Abl_No_Reserve_80_20` est #1 à 0 % (`+371,6` vs `B1` `+300,5`, `B4` `+278,9`). À 20 % de réserve, `3_Invariants_Full` est #1 (`+264,1`, `3,64 %` err., `24,2 %` aud.) devant `Abl_No_Lazy_Gating` (`+259,0`, `67,5 %` aud.), `B1_With_Reserve_20` (`+182,7`) et `B4_With_Reserve_20` (`+128,2`).
* **R2 Industriel Mensuel (`T = 503`) :** `B4` (`+371,4`), `B1_With_Reserve_20` (`+341,1`), `B1` (`+323,7`) et `B4_With_Reserve_20` (`+322,9`) devancent `3_Invariants_Full` (`+289,8`, `1,37 %` err., `23,3 %` aud.), qui surpasse `Abl_No_Lazy_Gating` (`+283,2`, `74,0 %` aud.) et `B0` (`+214,3`).
* **R1 Macro Trimestriel (`T = 180`, cas limite) :** `B1` (`+98,3`), `B1_With_Reserve_20` (`+90,1`) et `Abl_EWMA_Anchor` (`+82,3`) battent `3_Invariants_Full` (`+24,9`) en raison d'un proxy inflation bruité et d'une période OOS plus calme que la calibration.

### 4.3 Suite 3 : Traces réelles de LLM frontières + sensibilité au coût vérificateur (Atlas v2)
Pools MMLU disjoints 40/60, 36 épisodes non stationnaires OOS (`g = 1.50`, `C_II = 8.0`, `b_crash = 2.5`) :
* **`gpt-5.4-nano` (AUROC `0,582`) -> `claude-opus-4-5` (`rho = +0,198`) / `gemini-3.1-pro` (`rho = +0,177`) :** pré-crible `USE_FULL_ORTHOGONAL_AUDIT`. À `c_orth = 0.08`, l'audit continu (`B4` `+92,7/+92,6`, `B4_Res` `+64,6/+66,6`, `Abl_No_Lazy` `+48,0/+50,6`) réduit les erreurs de `~30 %` à `~4,3 %`, tandis que le filtrage paresseux échoue (`-54,3/-62,3`). À tarif réaliste (`c_orth = 0.50` / `1.00`), `B4` retombe à `+48,7/+23,8` (`Opus`) et `+53,0/+28,0` (`Gemini`), et `Abl_No_Lazy` à `-0,3/+2,5` (`Ovh%` jusqu'à `210,5 %`).
* **`claude-opus-4-5` (AUROC `0,798`) -> `gemini-3.1-pro` (`rho = +0,599`) :** le pré-crible coupe l'audit LLM (`VERIFIER_CORRELATED`). Le seuil primaire (`B1` `+132,0`, `B1_With_Reserve_20` `+99,7`) et `B0` (`+107,7`) battent `3_Invariants_Full` (`+88,9`). Si l'audit est forcé à `c_orth = 1.00`, le filtrage paresseux résiste bien mieux (`+51,4`) que l'audit continu (`Abl_No_Lazy` `+26,2`, `B4_Res` `+26,8`).

---

## 5. Limites et provenance

1. La garantie dure de réserve vaut pour tout crash borné (`b_crash <= max_crash_budget_hit`).
2. Les CSV FRED sont des séries statiques révisées sans modélisation des délais de publication ; le vérificateur synthétique est peu bruité ; la Suite 3 rejoue des items LLM mono-tour hors ligne.
3. **Provenance :** FRED (Federal Reserve Bank of St. Louis) et Cacioli (2026), *The Metacognitive Profile Atlas*, arXiv:2605.06673v2 (CC BY 4.0).
