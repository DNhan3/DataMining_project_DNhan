import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardOpenOption;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;
import java.util.Random;

import weka.classifiers.AbstractClassifier;
import weka.classifiers.Classifier;
import weka.classifiers.Evaluation;
import weka.classifiers.bayes.NaiveBayes;
import weka.classifiers.meta.FilteredClassifier;
import weka.classifiers.rules.ZeroR;
import weka.classifiers.trees.J48;
import weka.classifiers.trees.RandomForest;
import weka.core.Instances;
import weka.core.SerializationHelper;
import weka.core.converters.ConverterUtils.DataSource;
import weka.filters.unsupervised.attribute.Remove;

/**
 * Classification runner: 10-fold cross-validation, timing, a saved model named after the method, optional test file.
 *
 * Usage:
 *   WekaClassifierRunner --method <METHOD> --train <file> --out <dir>
 *                        [--test <file>] [--folds 10] [--repeats 1] [--seed 42] [--class <attribute>] [--positive <value>]
 *                        [--keep a,b,c] [--segment-attribute segment] [--label <text>]
 *
 * METHOD: DECISIONTREE, NAIVEBAYES, RANDOMFOREST, BASELINE, or SEGMENTED_<one of the first three> (one model per value
 * of --segment-attribute, see SegmentedClassifier). --keep limits the features a model uses; it is applied inside the
 * model (FilteredClassifier + Remove), so the saved model still reads the full file. --repeats runs repeated CV with
 * seeds seed, seed+1, ...; repeat 0 is identical to Weka's `-x <folds> -s <seed>`.
 *
 * Files may be ARFF or CSV (Weka's DataSource picks the loader by extension); paths may be absolute or relative.
 * The class attribute is the last one unless --class is given.
 *
 * Outputs in --out:
 *   <METHOD>.model             the classifier fitted on the whole training file, plus the training header
 *                              (Weka binary serialization, the format Weka's Explorer saves and loads)
 *   <METHOD>_<label>_report.txt  Weka's summary, per-class details and confusion matrix (CV, and test if given)
 *   metrics.csv                one row per evaluation (appended): CV pooled over repeat 0, and the test file;
 *                              build/predict times are means per fold over all repeats
 *   <METHOD>_<label>_folds.csv  one row per repeat and fold: accuracy, precision, recall, F1, AUC, build and predict ms
 *   <METHOD>_<label>_test_predictions.csv  per-instance test predictions, if --test is given
 *
 * Cross-validation reproduces Evaluation.crossValidateModel (randomize with the seed, stratify, trainCV/testCV), but
 * runs the folds explicitly so model building and prediction can be timed separately.
 */
public class WekaClassifierRunner {
    static Classifier base(String method, int seed) {
        switch (method) {
            case "DECISIONTREE": {
                J48 tree = new J48();  // C4.5, Weka defaults: confidence 0.25, min 2 instances per leaf
                return tree;
            }
            case "NAIVEBAYES": {
                NaiveBayes bayes = new NaiveBayes();
                bayes.setUseSupervisedDiscretization(true);  // features are strongly skewed, not Gaussian
                return bayes;
            }
            case "RANDOMFOREST": {
                RandomForest forest = new RandomForest();  // 100 trees, Weka defaults
                forest.setSeed(seed);
                forest.setNumExecutionSlots(1);  // single thread, so times are comparable with the other methods
                return forest;
            }
            case "BASELINE":
                return new ZeroR();  // always predicts the majority class of the training data
            default:
                throw new IllegalArgumentException("Unknown method " + method
                        + ". Use DECISIONTREE, NAIVEBAYES, RANDOMFOREST, BASELINE or SEGMENTED_<method>.");
        }
    }

    static Classifier make(String method, int seed, Instances header, String keep, String segmentAttribute) throws Exception {
        boolean segmented = method.startsWith("SEGMENTED_");
        Classifier model = base(segmented ? method.substring("SEGMENTED_".length()) : method, seed);
        if (keep != null) {
            String[] names = keep.split(",");
            int[] indices = new int[names.length + 1];
            for (int i = 0; i < names.length; i++) {
                if (header.attribute(names[i].trim()) == null) throw new IllegalArgumentException("--keep: no attribute " + names[i]);
                indices[i] = header.attribute(names[i].trim()).index();
            }
            indices[names.length] = header.classIndex();
            Remove remove = new Remove();
            remove.setAttributeIndicesArray(indices);
            remove.setInvertSelection(true);  // keep the listed attributes and the class, remove the rest
            FilteredClassifier filtered = new FilteredClassifier();
            filtered.setFilter(remove);
            filtered.setClassifier(model);
            filtered.setDoNotCheckForModifiedClassAttribute(true);
            model = filtered;
        }
        if (segmented) model = new SegmentedClassifier(model, segmentAttribute, 30);
        return model;
    }

    static Map<String, String> parse(String[] args) {
        Map<String, String> options = new LinkedHashMap<>();
        for (int i = 0; i < args.length; i += 2) {
            if (!args[i].startsWith("--") || i + 1 >= args.length) throw new IllegalArgumentException("Expected --name value pairs, got " + args[i]);
            options.put(args[i].substring(2), args[i + 1]);
        }
        for (String required : new String[]{"method", "train", "out"})
            if (!options.containsKey(required)) throw new IllegalArgumentException("Missing --" + required);
        return options;
    }

    static Instances load(String file, String className) throws Exception {
        Path path = Paths.get(file).toAbsolutePath().normalize();
        if (!Files.isRegularFile(path)) throw new IllegalArgumentException("No such file: " + path);
        Instances data = DataSource.read(path.toString());
        if (className == null) data.setClassIndex(data.numAttributes() - 1);
        else {
            if (data.attribute(className) == null) throw new IllegalArgumentException("No attribute " + className + " in " + path);
            data.setClassIndex(data.attribute(className).index());
        }
        if (!data.classAttribute().isNominal()) throw new IllegalArgumentException("The class attribute must be nominal.");
        return data;
    }

    static int positiveIndex(Instances data, String positive) {
        if (positive == null) return data.classAttribute().numValues() - 1;
        int index = data.classAttribute().indexOfValue(positive);
        if (index < 0) throw new IllegalArgumentException("Class has no value " + positive);
        return index;
    }

    static void appendMetrics(Path out, String label, String method, String phase, Instances data, Evaluation eval, int positive,
                              int folds, double buildMs, double predictMs, String trainFile, String testFile) throws Exception {
        Path file = out.resolve("metrics.csv");
        boolean header = !Files.exists(file);
        double[][] cm = eval.confusionMatrix();
        int negative = 1 - positive;
        try (PrintWriter w = new PrintWriter(Files.newBufferedWriter(file, StandardCharsets.UTF_8, StandardOpenOption.CREATE, StandardOpenOption.APPEND))) {
            if (header) w.println("label,method,phase,folds,instances,positive_class,accuracy,precision,recall,f1,weighted_f1,auc,kappa,"
                    + "tp,fp,fn,tn,build_ms,predict_ms,train_file,test_file,weka_version");
            w.printf(Locale.US, "%s,%s,%s,%d,%d,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d,%d,%d,%d,%.3f,%.3f,%s,%s,%s%n",
                    label, method, phase, folds, (int) eval.numInstances(), data.classAttribute().value(positive),
                    eval.pctCorrect() / 100, eval.precision(positive), eval.recall(positive), eval.fMeasure(positive),
                    eval.weightedFMeasure(), eval.areaUnderROC(positive), eval.kappa(),
                    (int) cm[positive][positive], (int) cm[negative][positive], (int) cm[positive][negative], (int) cm[negative][negative],
                    buildMs, predictMs, trainFile, testFile == null ? "" : testFile, weka.core.Version.VERSION);
        }
    }

    public static void main(String[] args) throws Exception {
        run(args);
    }

    /** Runs one method; returns the label used in metrics.csv. Called by main and by DataMiningFramework. */
    public static String run(String[] args) throws Exception {
        Locale.setDefault(Locale.US);
        Map<String, String> o = parse(args);
        String method = o.get("method").toUpperCase(Locale.ROOT);
        int folds = Integer.parseInt(o.getOrDefault("folds", "10"));
        int seed = Integer.parseInt(o.getOrDefault("seed", "42"));
        String label = o.getOrDefault("label", "run");
        Path out = Paths.get(o.get("out")).toAbsolutePath().normalize();
        Files.createDirectories(out);

        Instances train = load(o.get("train"), o.get("class"));
        if (train.classAttribute().numValues() != 2) throw new IllegalArgumentException("This runner reports binary metrics; the class needs two values.");
        int positive = positiveIndex(train, o.get("positive"));
        int repeats = Integer.parseInt(o.getOrDefault("repeats", "1"));
        String keep = o.get("keep");
        String segmentAttribute = o.getOrDefault("segment-attribute", "segment");
        Classifier described = make(method, seed, train, keep, segmentAttribute);  // fails fast on a bad method or --keep

        StringBuilder report = new StringBuilder();
        report.append("Method: ").append(method).append(" (").append(described.getClass().getName()).append(")\n");
        if (described instanceof AbstractClassifier)
            report.append("Options: ").append(String.join(" ", ((AbstractClassifier) described).getOptions())).append("\n");
        report.append("Features: ").append(keep == null ? "all" : keep).append("\n");
        report.append("Train: ").append(Paths.get(o.get("train")).toAbsolutePath().normalize()).append(" (")
              .append(train.numInstances()).append(" instances, ").append(train.numAttributes() - 1).append(" attributes)\n\n");

        // Cross-validation, as Evaluation.crossValidateModel does it, with build and prediction timed per fold.
        // Repeat r uses Random(seed + r); the pooled Evaluation (report, metrics.csv) is repeat 0, equal to Weka's -x/-s.
        Evaluation cv = new Evaluation(train);
        double cvBuildMs = 0, cvPredictMs = 0;
        Path foldFile = out.resolve(method + "_" + label + "_folds.csv");
        try (PrintWriter fw = new PrintWriter(Files.newBufferedWriter(foldFile, StandardCharsets.UTF_8))) {
            fw.println("label,method,repeat,fold,train_instances,test_instances,accuracy,precision,recall,f1,auc,build_ms,predict_ms");
            for (int repeat = 0; repeat < repeats; repeat++) {
                Random random = new Random(seed + repeat);
                Instances shuffled = new Instances(train);
                shuffled.randomize(random);
                shuffled.stratify(folds);
                for (int fold = 0; fold < folds; fold++) {
                    Instances fit = shuffled.trainCV(folds, fold, random);
                    Instances held = shuffled.testCV(folds, fold);
                    Classifier model = make(method, seed, train, keep, segmentAttribute);
                    long start = System.nanoTime();
                    model.buildClassifier(fit);
                    double buildMs = (System.nanoTime() - start) / 1e6;
                    Evaluation foldEval = new Evaluation(fit);
                    start = System.nanoTime();
                    foldEval.evaluateModel(model, held);
                    double predictMs = (System.nanoTime() - start) / 1e6;
                    cvBuildMs += buildMs;
                    cvPredictMs += predictMs;
                    fw.printf(Locale.US, "%s,%s,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.3f,%.3f%n", label, method, repeat, fold,
                            fit.numInstances(), held.numInstances(), foldEval.pctCorrect() / 100, foldEval.precision(positive),
                            foldEval.recall(positive), foldEval.fMeasure(positive), foldEval.areaUnderROC(positive), buildMs, predictMs);
                    if (repeat == 0) {
                        cv.setPriors(fit);
                        cv.evaluateModel(model, held);
                    }
                }
            }
        }
        int runs = folds * repeats;
        appendMetrics(out, label, method, "cv" + folds, train, cv, positive, folds, cvBuildMs / runs, cvPredictMs / runs, o.get("train"), null);
        report.append(cv.toSummaryString("=== " + folds + "-fold cross-validation (seed " + seed + ") ===", false));
        report.append(cv.toClassDetailsString()).append(cv.toMatrixString()).append('\n');
        report.append(String.format(Locale.US, "Mean per fold over %d repeat(s): build %.1f ms, predict %.1f ms; per-fold results in %s%n%n",
                repeats, cvBuildMs / runs, cvPredictMs / runs, foldFile.getFileName()));

        // Final model on the whole training file, saved under the method's name.
        Classifier model = make(method, seed, train, keep, segmentAttribute);
        long start = System.nanoTime();
        model.buildClassifier(train);
        double buildMs = (System.nanoTime() - start) / 1e6;
        Path modelFile = out.resolve(method + ".model");
        // Model plus the training header, as Weka's Explorer saves it, so predictions can check the columns.
        SerializationHelper.writeAll(modelFile.toString(), new Object[]{model, new Instances(train, 0)});
        report.append(String.format(Locale.US, "Full training fit: %.1f ms, saved to %s%n%n", buildMs, modelFile));
        if (method.contains("DECISIONTREE")) report.append(model).append('\n');

        if (o.containsKey("test")) {
            Instances test = load(o.get("test"), o.get("class"));
            String mismatch = train.equalHeadersMsg(test);
            if (mismatch != null) throw new IllegalArgumentException("Train and test files have different attributes: " + mismatch);
            Evaluation eval = new Evaluation(train);
            double[] predicted = new double[test.numInstances()];
            start = System.nanoTime();
            for (int i = 0; i < test.numInstances(); i++) predicted[i] = eval.evaluateModelOnceAndRecordPrediction(model, test.instance(i));
            double predictMs = (System.nanoTime() - start) / 1e6;
            Path predictions = out.resolve(method + "_" + label + "_test_predictions.csv");
            try (PrintWriter w = new PrintWriter(Files.newBufferedWriter(predictions, StandardCharsets.UTF_8))) {
                w.println("row,actual,predicted,p_" + train.classAttribute().value(positive));
                for (int i = 0; i < test.numInstances(); i++) {
                    double[] dist = model.distributionForInstance(test.instance(i));
                    String actual = test.instance(i).classIsMissing() ? "?" : test.classAttribute().value((int) test.instance(i).classValue());
                    w.printf(Locale.US, "%d,%s,%s,%.6f%n", i, actual, train.classAttribute().value((int) predicted[i]), dist[positive]);
                }
            }
            boolean labelled = false;
            for (int i = 0; i < test.numInstances(); i++) if (!test.instance(i).classIsMissing()) { labelled = true; break; }
            if (labelled) {
                appendMetrics(out, label, method, "test", train, eval, positive, 0, buildMs, predictMs, o.get("train"), o.get("test"));
                report.append(eval.toSummaryString("=== Test file: " + Paths.get(o.get("test")).toAbsolutePath().normalize() + " ===", false));
                report.append(eval.toClassDetailsString()).append(eval.toMatrixString());
            } else report.append("Test file has no class values; predictions only.\n");
            report.append(String.format(Locale.US, "Test prediction: %.1f ms for %d instances%n", predictMs, test.numInstances()));
        }
        Files.writeString(out.resolve(method + "_" + label + "_report.txt"), report.toString(), StandardCharsets.UTF_8);
        System.out.printf(Locale.US, "%s %s: CV accuracy %.4f, F1(%s) %.4f, AUC %.4f; build %.1f ms; model %s%n", label, method,
                cv.pctCorrect() / 100, train.classAttribute().value(positive), cv.fMeasure(positive), cv.areaUnderROC(positive), buildMs, modelFile);
        return label;
    }
}
