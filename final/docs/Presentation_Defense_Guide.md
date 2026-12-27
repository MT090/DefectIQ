# DefectIQ — current four-person defense guide

The 20-slide Evidence Edition supersedes the old 17-slide/six-speaker schedule.
Use a 10-minute target, with remaining time for questions. PPTX speaker notes contain exact scripts and transitions.

| Presenter | Slides | Time | Focus |
| --- | --- | --- | --- |
| Mohammed Temam (MT090) | 1–4 | 0:00–1:25 | Problem, food delivery illustration, intervention |
| Member 2 (Ph4nt0mByte) | 5–8 | 1:25–3:05 | Dataset, audit, preprocessing |
| Member 3 (Natio-o) | 9–12 | 3:05–5:05 | Classifiers, nested grouped CV, notebook |
| Member 4 (natnaeltibebu) | 13–17 | 5:05–7:30 | Results, overfitting, budget, external evaluation |
| Mohammed Temam | 18–20 | 7:30–10:00 | Demo, limitations, recommendations, close |

## Show evidence
- Notebook: open saved outputs at sections 1, 3, 4 and 11. Do not retrain live.
- App: from final/, start server.py using the configured Python environment; open http://127.0.0.1:8765.
- Defect Predictor: Load CM1 example, Analyze module. Actual CM1 ID 38 score about 0.2757 above 0.1067 threshold; historical label false. Score is not calibrated probability.
- Batch Analysis: select data/cm1.csv, Analyze CSV, show sorted results and Download all results. Raw 498 records, 403 flags; secondary benchmark excludes 2 overlaps (496 rows).
- Threshold policy: pooled JM1 recall 89.74%, accuracy 45.59%, precision 24.88%, 7,596 flags (69.78%). 1,890 TP, 216 FN, 5,706 FP, 3,073 TN.
- Separate budget decision: rank top 2,180 modules, capture 958 of 2,106 recorded defective modules (45.49%) versus about 422 expected randomly; 2.27x lift. Equal-review-effort assumption, not measured savings.
- CM1 secondary benchmark: 47/48 defective, 354 false positives, 94 true negatives; 97.92% recall, 11.72% precision, 28.43% accuracy. Previously explored; not new blind test.
- Main nested policy uses both ensemble and Extra Trees choices; fixed five-model audit is separate; saved app model is the refitted Extra Trees engineered pipeline.
- Mandatory testing continues for every module. Evidence is retrospective and does not diagnose exact bugs or guarantee production success.

## Rehearsal
Everyone reads their notes, explains their section without the screen, and answers questions on all four areas. Prepare notebook and app before sharing. Run verify_api.py; record actual browser test status separately. If the live demo cannot run, show slide 18 and saved notebook evidence. Do not invent a passing result.

Editable deck: https://chatgpt.com/space/page_dcebf28a25e481918b8295a905deb466
