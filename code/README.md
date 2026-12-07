# IT160IU Data Mining framework (Weka, Java)

Predict whether a customer buys again within 90 days (classification) and mine product
sequences (GSP) on the UCI Online Retail data.

## Build
Needs JDK 17+ on PATH. `lib/` holds `weka.jar` (3.8.6) and the GSP package jar.

```powershell
.\build.ps1          # produces framework.jar (reads lib/ through its manifest)
```

## Run (paths may be absolute or relative, files can be anywhere)
Export the UCI `Online Retail.xlsx` to CSV first (Excel: Save As -> CSV UTF-8).

```powershell
# Step 1  clean + analyse + ARFF
java -jar framework.jar preprocess --input "Online Retail.csv" --out data

# Steps 2-4  Weka classifiers + improvements, 10-fold CV, timing, saved binaries
java -jar framework.jar classify --train data/classification/repurchase_train.arff `
     --test data/classification/repurchase_later.arff --out output --repeats 10

# Score a saved model on any ARFF/CSV file
java -jar framework.jar predict --model output/NAIVEBAYES_ALL.model `
     --test data/classification/repurchase_later.arff --out output/predictions.csv

# Sequence mining (Weka GSP); --verify re-counts every pattern independently
java -jar framework.jar sequences --input data/sequences/customer_sequences_train.arff `
     --min-support 0.02 --out output --verify
```

## What each part does
| File | Role |
|---|---|
| `Preprocessor.java` | Step 1: cleaning log (duplicates, cancellations, bad qty/price, non-product codes), data analysis, customer features at a time cutoff (no future leakage), label, ARFF + GSP sequence file |
| `ClassifierRunner.java` | Step 2: J48 (`DECISIONTREE`), Naive Bayes, Random Forest, ZeroR baseline. Step 3: all-feature models, K-means segment feature, cluster-then-classify. Step 4: stratified k-fold CV (default 10, `--repeats` for repeated CV), build/predict time per fold, corrected 95% CI, paired corrected t vs `DECISIONTREE`, hold-out check |
| `SegmentedClassifier.java` | Own Weka classifier: K-means on RFM, one model per segment |
| `SequenceMiner.java` | Weka GSP, sequential rules `{A}{B}` with confidence, optional verification |

Binary models are written as `<METHOD>.model` (`DECISIONTREE.model`, `NAIVEBAYES.model`,
`RANDOMFOREST.model`, ... and `GSP.model`). Feature selection / clustering sit inside the saved
models (`FilteredClassifier`), so every model reads the same full ARFF file.

## Notes
* GSP is slow at low support (it re-scans all sequences per candidate); 2% on the 100 most
  popular products is the setting used in the report.
* The manifest adds `Add-Opens: java.base/java.lang ...`, so no extra JVM flag is needed.
* Sequence ARFF: the customer id must be the FIRST attribute (Weka GSP drops attribute 0).
  Absent items are missing values; `SequenceMiner.Gsp` only lifts Weka's capability check that
  rejects them (its matching already treats them as "not bought").
