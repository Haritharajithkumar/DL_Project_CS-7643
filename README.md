# ensemble_mu only

One model for the assignment: ensemble_mu = (ridge + attention) mean.

## files

- config.py - all the numbers in one place
- data.py - load data, call clones, make pcs and folds
- ridge_model.py - ridge F5 alpha 200
- attention_model.py - log count set attention, rank 4.0, 5 seeds
- evaluate.py - spearman and within clone auroc
- plots.py - the 4 plots for the report
- train_ensemble.py - run it, this is the main file
- requirements.txt - pip list



