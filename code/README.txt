Data mining project - code folder
=================================

Task: predict whether a customer of the UCI Online Retail dataset buys again within 90 days (classification with Weka),
and mine purchase patterns: sequential patterns (Weka GSP) and association rules (Weka Apriori and FP-Growth).

REQUIREMENTS
  To run the program (steps A and B below): Java 17 or newer (tested with: OpenJDK 25 on Windows 11; the jar is built with --release 17). Nothing else.
  To rebuild the data from the raw file (step 1): Python 3.12+ with pandas, numpy, openpyxl (pip install -r requirements.txt).
  Keep lib/ next to framework.jar. No -cp or --add-opens flags are needed.

STEP 1 - raw data to clean data and ARFF files (optional: the ARFF files used for every reported result are already in data/)
  python scripts/step1_prepare.py
  Reads data/raw/Online Retail.xlsx (SHA-256 checked) and configs/cleaning_policy.json; writes data/processed/ (clean purchase
  lines, baskets, RFM), results/tables/ (cleaning log and audit tables) and regenerates the ARFF files in data/classification and
  data/sequences. About 1-2 minutes. K-means segment labels come from data/reference/cluster_assignments_train.csv
  (Weka SimpleKMeans, K=2, run on the training customers in the original pipeline); step 1 checks that they are reproduced.

HOW TO RUN framework.jar (from any directory; paths may be absolute or relative to the current directory)
  1. Classification: 10-fold cross-validation on --train, one model per method, evaluated on --test
       java -jar framework.jar classify --train data/classification/repurchase_rfm_train.arff --test data/classification/repurchase_rfm_later.arff --out output
     Options: --method all | DECISIONTREE,NAIVEBAYES,RANDOMFOREST,BASELINE | SEGMENTED_<method>   --folds 10   --repeats 1   --seed 42   --keep attr1,attr2
  2. Predict with a saved model (any file with the same columns):
       java -jar framework.jar predict --model output/NAIVEBAYES.model --test data/classification/repurchase_rfm_later.arff --out output/predictions.csv
  3. Sequential pattern mining (GSP):
       java -jar framework.jar sequences --input data/sequences/customer_sequences_train.arff --min-support 0.02 --out output
  4. Association rules (Apriori and FP-Growth) on a basket file:
       java -jar framework.jar rules --input data/rules/baskets_500.arff --algorithm both --min-support 0.05 --min-confidence 0.3 --max-items 3 --out output
  Help: java -jar framework.jar --help
  Absolute-path example (Windows):  java -jar C:\path\to\code\framework.jar classify --train C:\path\to\code\data\classification\repurchase_full_train.arff --out C:\path\to\output
  The class attribute must be the last column. Input can be ARFF (recommended) or CSV.

OUTPUT FILES (in --out)
  <METHOD>.model                        saved Weka model (DECISIONTREE = J48, NAIVEBAYES, RANDOMFOREST, BASELINE)
  <METHOD>_<run>_report.txt             Weka evaluation text (plus the tree for J48)
  <METHOD>_<run>_folds.csv              per-fold results
  <METHOD>_<run>_test_predictions.csv   predictions on --test
  metrics.csv                           accuracy, precision, recall, F1, AUC, build and prediction time per method and phase
  predictions.csv                       output of the predict command
  gsp_output.txt, GSP.model             (sequences) the mined patterns (1,326 at --min-support 0.02) and the Weka model
  apriori_rules.csv, fpgrowth_rules.csv (rules) one row per rule: counts, support, confidence, lift
  rules_benchmark.csv                   (rules) fit and rule-generation time of each algorithm

CONTENTS
  framework.jar, lib/        the program and the Weka libraries
  data/classification/       repurchase_{full,rfm}_{train,later}.arff (full = all features, rfm = Recency/Frequency/Monetary only)
  data/sequences/            customer purchase sequences for GSP
  data/rules/                baskets_500.arff: 500 baskets x 344 products for the rules command (the benchmark sample)
  data/raw/, data/reference/ raw workbook (see below) and K-means segment labels
  configs/, scripts/, src/   step 1 (Python) and the Java sources of framework.jar

RAW DATA
  The raw workbook is included: data/raw/Online Retail.xlsx.
  Source: UCI Online Retail, CC BY 4.0. Chen, D. (2015). Online Retail [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33
  Online Retail.xlsx SHA-256: 43465a06f2ccf7c8b5bd2892bc7defb52f97487934fe93b16ae4c3936424676d (23715344 bytes); step 1 refuses a file that differs.

TESTED
  Unzipped into a fresh folder and run from a different directory, with relative and with absolute paths:
  step 1, classify, predict, sequences and rules. Edit this section if you repackage after changing code.
