# RD2 Task 4, Stage 5 training window

Restricting training to recent interactions may make recommendations more relevant to current behaviour. A shorter window also removes historical interactions that provide item co-occurrence evidence for collaborative filtering. The full-history model is the baseline.

The alternative start date was set to 2015-07-06 before any holdout results for the alternative were observed. It yields 60 days for final model fitting, from 2015-07-06 inclusive to 2015-09-04 exclusive. Validation fits use the same start date and end at 2015-08-21 exclusive.

The fitting window applies to global popularity, item-kNN, and category popularity. The evaluation cohorts, visitor histories, category snapshot dates, parameter selection, and Recall@20 gate remain fixed for the comparison.

The default `training.train_start` is null, which uses the full available history. A future alternative run can set the date for that invocation with `recs-train --train-start 2015-07-06`.
