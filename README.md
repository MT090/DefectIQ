# DefectIQ

DefectIQ helps software quality assurance teams decide which modules to inspect first. It uses code measurements such as lines of code, branching and complexity to rank modules by their risk of having a recorded defect.

For example, if a team can review 20 of 100 modules in extra depth, it can start with the 20 highest scores. A high score tells reviewers where to look. It cannot pinpoint a bug, and a low score still calls for routine testing.

## Choose a starting point

- **Final submission:** [final/README.md](final/README.md) — complete application, model, notebook, reports and experiment evidence. Start in the final/ directory.
- **Research checkpoint:** the root scripts and evidence below preserve the initial grouped baseline work and previous pull requests. [Run the model comparison](#run-the-model-comparison) in a terminal.

The final submission is a historical research prototype, not a production testing replacement. It includes a separate five-model audit, nested grouped validation and a capacity-limited ranking analysis.

## Run the model comparison

Use Python 3.12. Open PowerShell in the folder containing `run.py` and `requirements.txt`.

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
~~~

The script audits the JM1 and CM1 datasets, then compares two logistic regression models on JM1. One uses lines of code alone. The other combines 21 measurements with 12 derived features. Both use the same five validation folds. Modules with identical measurements stay together so the same profile cannot appear on both sides of a split.

### Read the results

The terminal shows averages across folds. Open the CSV files for individual fold scores.

| Model | Validation average precision | Validation ROC AUC | Output |
| --- | ---: | ---: | --- |
| Lines of code only | 0.394 | 0.716 | results/loc.csv |
| Full feature set | 0.417 | 0.728 | results/baseline.csv |

On JM1, the full model ranked defective modules higher on average. Average precision summarizes how well the model keeps precision high as it finds more defective modules. These scores describe historical data. Performance on a new project may differ.

To compare the full model against the saved results and run the model tests, use the same terminal.

~~~powershell
.\.venv\Scripts\python.exe check.py
.\.venv\Scripts\python.exe -m unittest test_models
~~~

If the fold check fails, confirm you installed the versions in requirements.txt. Different scikit-learn versions can produce different splits.

## Launch the browser app

Open a new PowerShell window in the repository root. The commands below enter the **final/** directory containing server.py, app/, models/ and its own requirements.txt. The app uses a trained Extra Trees model for scoring. The two logistic regression models above are research baselines.

~~~powershell
cd final
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe server.py
~~~

Open [http://127.0.0.1:8765](http://127.0.0.1:8765) and keep the terminal running. After the first setup, only the last command is needed to restart the app.

1. **Try one module.** Open **Defect Predictor**, load the CM1 example and select **Analyze module**. The review flag shows whether the score reached the model's threshold. The score is a ranking signal, not a probability.
2. **Rank a batch.** Open **Batch Analysis**, upload data/cm1.csv and review the highest-scoring rows. Export the ranked list to share with reviewers.
3. **Explore the evidence.** Use **Dataset Explorer** to inspect the inputs and **Model Laboratory** to compare training and validation performance.

Press **Ctrl+C** in PowerShell to stop the server.

## Further reading

[Metric definitions](data/dictionary.csv) · [Exploratory analysis](eda.md) · [Evaluation](evaluation.md) · [Study protocol](protocol.md)

