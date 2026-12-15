# Part A decisions

- Preserve extreme baskets and missing values in raw split files.
- Fit IQR fences and imputation on training only.
- Use Welch t-test if both normality screens pass, otherwise Mann–Whitney U; use the corresponding city test.
- Exclude identifiers and outcome columns from feature correlation ranking.
