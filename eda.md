# Saved exploratory findings

JM1 has 2,106 positives in 10,885 rows. CM1 has 49 in 498. Five JM1 rows contain 25 missing values. Fit median imputation within each training fold.

All JM1 positives appear in the first two ID deciles. Exclude ID and row order. Among 8,824 distinct JM1 profiles, 88 have conflicting labels. Keep matching profiles together. Two profiles overlap with CM1.

![Balance](evidence/class_balance.png)

![Distributions](evidence/distributions.png)
