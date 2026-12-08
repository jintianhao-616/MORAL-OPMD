# Demo data (not a validation cohort)

`sample.csv` contains 9 WLI–AFI image pairs from 4 patients
(`001_olk`, `002_olp`, `003_osf`, `004_non`), with reference grades 0 and 2
only. It is provided solely to exercise the input schema, pairing, patient
aggregation, and output format.

- **Do not use these images or metrics to estimate diagnostic performance.**
  The cohort is deliberately tiny and does not cover all five grades.
- Five-class metrics that require all five reference grades (for example,
  macro five-class ROC-AUC) are undefined and are written as JSON `null`.
- This is not the research cohort. The full cohort is not public; see the
  manuscript's data-availability statement.
- The evaluators mark this cohort with `demo_only: true` and print a warning.
  The flag is based on fewer than 10 patients or fewer than 5 reference classes.
- If you replace this file with your own cohort, keep the same columns, keep
  labels consistent within each patient, and ensure `label_2cls` equals
  `(label_5cls >= 2)`.
