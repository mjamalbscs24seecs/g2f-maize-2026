# Competition rules for uploads

Checked on 15 December 2026. Row counts updated on 24 December 2026. Sources: `COMPETITION_DATA_README.docx`, [maizegxeprediction.org/about](https://www.maizegxeprediction.org/about/), [EvalAI challenge 2742](https://eval.ai/web/challenges/challenge-page/2742/evaluation). Read the EvalAI page again before each upload.

## Score
- Pearson r between predicted and true yield inside each environment, averaged over environments. Highest wins.
- The average yield of a field does not matter, only the order and spacing of the hybrids in it.
- The organisers may drop failed environments or hybrids before scoring.

## Uploads
- Five successful submissions in total. The best one counts. A file rejected for its format does not use up an attempt.
- Window: 15 December 2026 to 15 January 2027, US Central time.
- Use **Upload file** with visibility **Public**. Private is grounds for disqualification.
- Only Saif uploads.
- Only teams whose members filled in the Step One form by 14 December are considered.

## File
- The template CSV with its headers unchanged: `Env, Hybrid, Yield_Mg_ha`.
- 8,230 rows, 23 environments and 486 hybrids, in template order. The template changed on 14 December, so a file with 9,489 rows is out of date.
- No missing values. Yield in Mg/ha at 15.5% moisture.
- `g2f.submission.make_submission` checks the format and the row order.

## Data and code
- Any model is allowed. Extra data must have been public and free before 1 February 2026.
- To win a prize, the code must be shareable and reproducible on request.
- `ALLSKY_SFC_PAR_TOT` and `ALLSKY_SFC_SW_DNI` stop on 30 August 2026 in the 2026 weather file. Do not use them.
