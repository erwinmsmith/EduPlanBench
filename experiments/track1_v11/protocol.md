# Development protocol for two logged teaching decisions

These choices were written after checking schema, eligibility, marginal frequencies and group support, before estimating arm contrasts or policy values. This is exploratory work with previously examined datasets. Neither exercise is a prospective trial or a preregistration.

## Programming feedback

Use the first randomized lab (05), one record per consenting adult with a known group and at least one failure on the initial submission. Compare assignment to ordinary grading, a failing test case and natural language guidance. Keep undelivered offers. Do not combine the later rotated conditions with this randomization.

Primary outcome is verified repair of **all** initially failed tests on the very next submission. Missing retests cannot establish repair. Report return, complete retest, partial repair, conditional repair and worst/best missing bounds. Check separately for a perfect first submission on the next lab (06) before that lab's own feedback. This lab changes content, and its assigned group rotates with 05. It is a persistence check, with no claim of same-skill transfer.

Compare each constant with a policy that reuses the latest feedback modality followed by complete immediate repair in earlier common labs (02 case, 03 prose). On each past lab use its first actual hint on a failed test and the very next submission. If there is no such success choose ordinary grading. Compare remembering only lab03 to retaining both, a one-field note storing the last successful modality, and a history-free mixture with the same marginal offer frequencies. Measure the older case offer against grading directly in the subgroup where only the older success changes the decision. Lab and modality were confounded in the earlier history. Past success does not identify an individual treatment effect.

## Mathematics

Use the v1 Discount and Sales Tax experiment only. Take the first assignment per learner, require their first video check to pass, and classify the first observed branch as regular practice, text plus graphic or video. Audit ambiguous and missing branches. These are path comparisons conditional on observed exposure. Original randomization labels are unavailable in the export.

Hold the first complete school year (2016/17) for initial fitting. Walk forward through 2017/18, 2018/19 and 2019/20, using earlier completed regular school years only. Reserve 2020/21, the second platform version and the second topic. Exclude summer cohorts. For memory comparisons require a recorded prior exercise from another assignment before the target opens. Report the subset with multiple earlier assignments separately. Use only recognizable Skill Builder practice and tagged posttests in this narrow pilot. No minimum gap, grade threshold, synthetic score, tuned coefficients or optimized year selection.

Primary outcome is the proportion of the two designated posttests with documented full credit on the first record, one attempt, answer first and no hints. Report missingness, bounds, full-credit-only sensitivity and complete-case results. This score combines participation with performance. Fit least squares on earlier years, separately for each branch, choosing the branch with the highest estimated documented success. Compare constants, current check time, most recent assignment, pooled history, both summaries and their extension with observed error-to-next-item transitions. Also compare arm-blind squared forecast error to distinguish prognostic history from histories useful in deciding how to teach. No test labels enter the decision. Assess the full history policy against the same randomized mixture of its offers independent of identity within year.

## Interpretation

Use normalized replay with empirical arm proportions within evaluation year or within the single programming trial. Report effective exact matches and paired differences. Approximate 95% intervals use linearization, clustering by teacher for math and by learner for programming, conditional on the fitted policies. Few clusters and sparse arms limit inference. Always include constant policies and missing outcomes. No post-hoc switching of primary targets. No model calls or student recruitment. Do not promote to a full run based on a forecast advantage, missing-data artifact, under-supported contrast or the best-looking subgroup.

## Exploratory extension after the two primary analyses

The observed lab05 group determines the assigned sequence in labs 06, 07 and 09 wherever both logs exist. This permits a curriculum-level comparison. Do not interpret each subsequent lab as an independent randomization. This extension was specified after viewing the immediate and math results and checking later lab titles, grouping, dates and feedback availability, before estimating outcomes on 10 and 11.

Use all lab05 entrants with a known assignment, including those with a correct first submission. Choose one of the three actually recorded sequences before lab05 with the same previous-repair policies. Compare all constants and a mixture with the same marginal frequencies. Primary follow-up is lab10, secondary lab11, with no recorded AI messages in either. Use the fraction of the lab's graded tests passed on the first submission, counting verified passes only. Keep absences and omissions in the denominator, give missing bounds and show complete-case sensitivity. Audit timing overlaps and the assigned-to-delivered funnel. Report the differences in the subgroup whose decision would change with older information, with exact support. Evaluate schedules, not isolated lesson effects or novel adaptive sequences. No cohort, feedback, policy or outcome chosen according to later performance.

## Implementation audit

The source authors mark two guide IDs as ignore_posttest even though their section names contain the posttest tag. Exclude 1505320 and 1641490 in prior histories. Keep a separate diagnostic of this correction. Add paired missing-data sensitivity, the best constant learned on prior years, comparisons to all constant arms, offer-frequency controls and a year breakdown to audit the main findings. These are follow-up diagnostics. Do not retune policies.

The memory audit also reruns each fitted pooled or transition policy with only the most recent assignment available at test time. The model weights, students and observed branch outcomes stay fixed, in contrast to training a fresh policy for each information set. Check that one-assignment students never change decisions. This post-analysis check isolates sensitivity to older inputs without conflating it with a change in training.
