# Prior work, its limits, and what this project does differently

According to PubMed, plus two method papers read on arXiv and one online article. Sources marked † were read as an abstract only. All the others were read in full or in the parts used here.

## 1. Predicting maize yield from genes and environment

The Genomes to Fields (G2F) project has tested maize hybrids across North America since 2014. [Lopez-Cruz et al. 2023](https://doi.org/10.1038/s41467-023-42687-4)† turned it into a benchmark with crop-model covariates for each trial. The first public competition asked for the yields of 2022. It was scored by RMSE per field, and the winner averaged one model for the environment with one for genetics ([Washburn et al. 2025](https://doi.org/10.1093/genetics/iyae195)). Inside a field, the best combination of leading teams reached a mean r of 0.369. The authors add that Pearson r is the better metric when the goal is breeding. [Potze et al. 2026](https://doi.org/10.1093/genetics/iyag204) later compared models on the same 2022 test. The winning entry had r 0.36 inside fields, the best deep network 0.15, and their structured network 0.38. A plain genomic model (G×E-BLUP) also had 0.38, although its RMSE was much worse.

The limit that matters here: a model can lead on RMSE and still rank hybrids poorly inside a field, because most of the error comes from differences between fields. For hybrids that were never tested, the same study reports r between 0.17 and 0.34.

## 2. Weather and drought as inputs

Adding weather has given mixed results. [Jarquin et al. 2020](https://doi.org/10.3389/fgene.2020.592769)† found that a gene-by-environment term helped, but plain weather covariates did not. They asked for weather measures linked to plant development. [Rogers and Holland 2022](https://doi.org/10.1093/g3journal/jkab440)† found that marker-by-environment effects helped only when training and test shared environments. In contrast, [Westhues et al. 2021](https://doi.org/10.3389/fpls.2021.699589)† gained up to 20% with boosted trees for new genotypes in a new year, and [Fernandes et al. 2024](https://doi.org/10.1007/s00122-024-04687-w)† gained up to 7% over a mixed model. Potze et al. explain part of the difficulty: 100,000 plots come from only 217 environments, so a flexible model learns the environments by heart.

The Standardized Precipitation Evapotranspiration Index (SPEI) compares the water balance of a period with the same period in past years at that place ([SPEI project, CSIC](https://spei.csic.es)). Studies of regional yields find that dryness makes heat more harmful to maize ([Matiu et al. 2017](https://doi.org/10.1371/journal.pone.0178339)†) and that maize responds most to the three-month index in August ([Zhan et al. 2024](https://doi.org/10.1016/j.scitotenv.2023.167559)†). Irrigation weakens the link ([Zhu et al. 2022](https://doi.org/10.1016/j.jenvman.2022.115092)†). Drought sensitivity of maize in the US Midwest rose between 1995 and 2012 ([Lobell et al. 2014](https://doi.org/10.1126/science.1251423)†).

The limit that matters here: these drought studies explain the average yield of a region. They do not say which hybrid wins in a dry field. Reaction norm models do ask how each hybrid responds to an environment, but the ones we read use the yield level of the environment ([Tolley et al. 2023](https://doi.org/10.3389/fgene.2023.1221751)†) or a photothermal ratio ([Ozair et al. 2025](https://doi.org/10.1002/tpg2.70078)†). We did not find a study that uses SPEI in genomic prediction of hybrid maize. Our search covered PubMed and one web search, so such a study can still exist.

## 3. Honest scores and honest plots

[Kapoor and Narayanan 2023](https://doi.org/10.1016/j.patter.2023.100804) collected reviews from 17 fields and found data leakage that affects 294 papers. In their own case study, complex models lost their advantage over logistic regression once the leaks were closed, and 9 of 12 papers gave no measure of uncertainty. The G2F competition scores also have no confidence intervals (noted by Potze et al.), and Washburn et al. warn about using one test set many times.

Explanation plots have a similar trap. Partial dependence plots move one feature while the others stay fixed. If features are correlated, the plot shows combinations that never occur. Accumulated local effects avoid this ([Apley and Zhu 2020](https://doi.org/10.1111/rssb.12377)). An average curve can also hide that rows respond in opposite ways, which individual conditional expectation curves reveal ([Goldstein et al. 2015](https://doi.org/10.1080/10618600.2014.907095)). In t-SNE maps, cluster sizes and distances can be meaningless ([Wattenberg et al. 2016](https://distill.pub/2016/misread-tsne/)).

## 4. The gap, and our answer to it

| Limit in prior work | What we do | Status |
|---|---|---|
| Models are chosen by RMSE, which rewards predicting the field and not the hybrid | Score r inside each field, and train on yield minus the field mean | Tested. +0.034 [0.021, 0.046] without weather and soil (2020-2024). Only +0.0038 [-0.0003, 0.0080] with them (2019-2024) |
| Scores have no uncertainty | Bootstrap over fields, several seeds, results by year | Done for every comparison |
| Models are tuned and judged on the same season | Tune on 2021-2022, confirm on 2023-2024 | Done. The recipes chosen on 2021-2022 gained almost nothing on 2023-2024: +0.002 [-0.023, 0.030] with genetic features, +0.0006 [-0.006, 0.007] with all features. The team's 0.369 was tuned and measured on the same years |
| Leakage is rarely checked | Whole years held out, out-of-fold genetic score, shuffled-yield control | Tested. Shuffled yields give r between -0.032 and 0.010 |
| Plain weather covariates do not describe crop stress | SPEI over the first 90 days after planting, with a separate response for each hybrid | Tested, see section 5 |
| Dependence plots are used without a check on correlated features | Off-data share and PDP-ALE gap measured for each feature | Tested. 2-3% of the plotted points are unrealistic for genetic features, but 18-70% for weather features and planting date. We use these plots for the genetic features only |

We do not claim a better score than prior work. On 2022, the closest comparison, the team recipe reaches r 0.352, and 0.374 with the centred target and a ridge average. That gain comes mostly from 2022 and 2024 (section 6). Published models reach 0.36 to 0.38. The data tables and filters differ, so this shows a similar level and no ranking. New hybrids are still our weak spot as well. Over 2019-2024, r is 0.434 for hybrids seen before, 0.237 for new ones with two known parents and 0.131 for the other new ones.

Two versions of the training table appear below. Results marked "public table" use one that we rebuilt from public data. The others use the official competition table. There are no runs on the official table for 2019 and 2020, so those two years always come from the public table.

## 5. Does a drought index help?

These runs use the public table. We computed SPEI for 271 fields and gave it to two kinds of model: LightGBM, and a ridge regression on the markers in which each hybrid has its own response to drought. The control is the same index shuffled between fields. If shuffled values do as well as the real ones, a gain is chance.

| Model | Change in r with SPEI | Fields |
|---|---|---|
| Marker ridge with a drought response | +0.0013 [-0.0006, 0.0033] | 135 (2019-2023) |
| LightGBM, yield as the target | -0.0031 [-0.0063, 0.0001] | 108 (2019-2022) |
| LightGBM, yield minus the field mean | -0.0023 [-0.0050, 0.0004] | 108 |
| The same, with the drought response of each hybrid as a feature | +0.0021 [-0.0012, 0.0057] | 108 |

No model gains, and the real index does not beat the shuffled one: +0.0009 [-0.0011, 0.0030] for the ridge and -0.0022 [-0.0054, 0.0008] for LightGBM. We report this as a null result. One reason is built into the score. SPEI has a single value per field, so it can only help if hybrids respond to drought differently, and the training data hold few dry fields from which to learn that.

One pattern deserves a test on new data. In the 34 driest fields the ridge gains +0.0073 [0.0015, 0.0136]. We looked at twelve such groups and fixed no rule for them beforehand, so this is a hypothesis and not a finding.

## 6. Is one test season enough?

The best published result for 2022, r 0.38 [0.38, 0.39], has an interval over ten retrained ensembles. The settings were chosen on 2021 and tested on 2022 (Potze et al. 2026). This rests on two assumptions, which we tested on our own models. We do not have the authors' predictions, so this shows whether the practice is safe and not whether their result is wrong. The rules were written before the tests.

**Does an interval over retraining show the uncertainty of a score? No.** We trained two LightGBM recipes with ten seeds each and scored them on the 28 fields of 2022 (public table).

| | r | 95% interval over 10 seeds | 95% interval over 28 fields |
|---|---|---|---|
| Yield as the target | 0.322 | 0.317 to 0.327 | 0.274 to 0.367 |
| Yield minus the field mean | 0.346 | 0.339 to 0.353 | 0.296 to 0.394 |
| Difference | +0.024 | +0.017 to +0.031 | +0.014 to +0.034 |

For a single score, the interval over fields is 7 to 9 times as wide. For the difference between two models on the same fields it is only 1.4 times as wide, because hard fields are hard for both. A retraining interval is therefore misleading for a score, but close to adequate for a paired comparison within one season.

**Does the best model of 2022 also win in other years? No.** We compared four models: the team recipe, the centred LightGBM, the marker ridge, and the one-to-one average of the last two. The average wins 2022 clearly. It does not win 2019, 2020 or 2021, although 2021 is a near tie.

| Gain in r over the team recipe | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 |
|---|---|---|---|---|---|---|
| Centred LightGBM | +0.006 | 0.000 | +0.006 | +0.009 | 0.000 | +0.002 |
| Centred LightGBM and ridge, one to one | -0.005 | -0.002 | +0.006 | **+0.023** | -0.004 | **+0.023** |
| Centred LightGBM and ridge, 70 to 30 | +0.003 | +0.001 | +0.012 | **+0.024** | 0.000 | **+0.019** |

The question and its rule covered 2019-2022. The columns for 2023 and 2024 and the 70 to 30 row were added later. This test was not blind, because we had already seen some of the yearly scores.

In 2022 both the centred model (+0.009 [0.002, 0.018]) and the one-to-one average (+0.023 [0.012, 0.033]) have intervals above zero. In 2023 and 2024 the gain of the centred model is gone, while the average gains again in 2024 (+0.023 [0.006, 0.041]). No interval from the 2022 season alone could have told these two cases apart.

The data table matters too. On the public table the centred model gains +0.025 in 2022, and on the official table +0.009, for the same season and the same model settings.

**Why 2022 and 2024?** The trials keep most hybrids for two seasons. In 2020, 2022 and 2024 only 7-12% of the rows had a hybrid from an earlier year, against 78-100% in 2019, 2021 and 2023. The one-to-one average gains +0.015 [0.006, 0.024] in the seasons with new hybrids and nothing in the others (-0.001 [-0.009, 0.007]). We made this split after seeing the scores, and 2020 shows no gain, so it is an explanation and not a proof. It matters for the forecast: only 18% of the 2026 rows have a hybrid from 2014-2024.

Over all six seasons the one-to-one average gains +0.007 [0.001, 0.013] and the 70 to 30 weight +0.010 [0.005, 0.014]. When the weight for each season is chosen on the other five, the gain is +0.009 [0.005, 0.014].

Our proposal for comparing models on this data: report intervals over fields, compare models on the same fields, use at least three test seasons, and report seasons with new hybrids separately.
