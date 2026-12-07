package framework;

// import weka.classifiers.AbstractClassifier;
import weka.classifiers.Classifier;
import weka.classifiers.Evaluation;
import weka.classifiers.bayes.NaiveBayes;
import weka.classifiers.meta.FilteredClassifier;
import weka.classifiers.rules.ZeroR;
import weka.classifiers.trees.J48;
import weka.classifiers.trees.RandomForest;
import weka.clusterers.SimpleKMeans;
import weka.core.Instance;
import weka.core.Instances;
import weka.core.SerializationHelper;
import weka.core.converters.ConverterUtils.DataSource;
import weka.filters.Filter;
import weka.filters.MultiFilter;
import weka.filters.unsupervised.attribute.AddCluster;
import weka.filters.unsupervised.attribute.Remove;

import java.io.File;
import java.io.PrintWriter;
import java.util.*;

/**
 * Steps 2-4: classifiers (Weka), improvement experiments, 10-fold cross-validation with separate
 * build/predict timing, and saved binary models named after the method (DECISIONTREE.model ...).
 *
 * Feature selection and clustering happen INSIDE the saved model (FilteredClassifier), so every
 * model reads the same full ARFF file and the filters are fitted on training folds only.
 */
public class ClassifierRunner {

    static final String RFM = "1-3,last";            // Recency, Frequency, Monetary + class

    /** name -> factory. Base models (Step 2) first, improvements (Step 3) after. */
    static LinkedHashMap<String, ModelSpec> configs() {
        LinkedHashMap<String, ModelSpec> m = new LinkedHashMap<>();
        m.put("BASELINE", new ModelSpec("Majority baseline (ZeroR)", "base", ZeroR::new));
        m.put("DECISIONTREE", new ModelSpec("Decision tree J48, RFM", "base", () -> onRfm(new J48())));
        m.put("NAIVEBAYES", new ModelSpec("Naive Bayes, RFM", "base", () -> onRfm(naiveBayes())));
        m.put("RANDOMFOREST", new ModelSpec("Random forest, RFM", "base", () -> onRfm(forest())));
        m.put("DECISIONTREE_ALL", new ModelSpec("Decision tree, all features", "improve", J48::new));
        m.put("NAIVEBAYES_ALL", new ModelSpec("Naive Bayes, all features", "improve", ClassifierRunner::naiveBayes));
        m.put("RANDOMFOREST_ALL", new ModelSpec("Random forest, all features", "improve", ClassifierRunner::forest));
        m.put("DECISIONTREE_SEGMENT", new ModelSpec("Decision tree, RFM + K-means segment", "improve",
                () -> segmentFeature(new J48())));
        m.put("DECISIONTREE_PERSEGMENT", new ModelSpec("Cluster-then-classify (K=2, J48)", "improve",
                () -> new SegmentedClassifier(onRfm(new J48()), 2, "1-3")));
        return m;
    }

    interface Factory { Classifier make() throws Exception; }

    static class ModelSpec {
        final String description, kind;
        final Factory factory;
        ModelSpec(String d, String k, Factory f) { description = d; kind = k; factory = f; }
        Classifier create() {
            try { return factory.make(); } catch (Exception e) { throw new RuntimeException(e); }
        }
    }

    static Classifier naiveBayes() {
        NaiveBayes nb = new NaiveBayes();
        nb.setUseSupervisedDiscretization(true);
        return nb;
    }

    static Classifier forest() {
        RandomForest rf = new RandomForest();
        rf.setNumIterations(100);
        rf.setSeed(1);
        rf.setNumExecutionSlots(1);                 // single-threaded for fair timing
        return rf;
    }

    /** Wraps a classifier so that it only sees the given attributes (class always kept). */
    static Classifier onRfm(Classifier c) {
        try {
            Remove r = new Remove();
            r.setAttributeIndices(RFM);
            r.setInvertSelection(true);
            FilteredClassifier fc = new FilteredClassifier();
            fc.setFilter(r);
            fc.setClassifier(c);
            return fc;
        } catch (Exception e) { throw new RuntimeException(e); }
    }

    /** K-means (K=2 on RFM) fitted on the training fold; the segment id becomes an extra feature. */
    static Classifier segmentFeature(Classifier c) {
        try {
            SimpleKMeans km = new SimpleKMeans();
            km.setNumClusters(2);
            km.setSeed(1);
            Remove keep = new Remove();                    // keep RFM + class
            keep.setAttributeIndices(RFM);
            keep.setInvertSelection(true);
            AddCluster add = new AddCluster();
            add.setClusterer(km);
            add.setIgnoredAttributeIndices("last");        // do not cluster on the class
            MultiFilter mf = new MultiFilter();
            mf.setFilters(new Filter[]{keep, add});
            FilteredClassifier fc = new FilteredClassifier();
            fc.setFilter(mf);
            fc.setClassifier(c);
            return fc;
        } catch (Exception e) { throw new RuntimeException(e); }
    }

    // ------------------------------------------------------------------ result container
    static class Result {
        String name;
        double[] acc, prec, rec, f1, auc;     // per fold
        double buildMs, predictMs;            // mean per fold
        int nTrain, nTest;
        double mean(double[] a) { return Arrays.stream(a).average().orElse(Double.NaN); }
        double sd(double[] a) {
            double m = mean(a);
            return Math.sqrt(Arrays.stream(a).map(x -> (x - m) * (x - m)).sum() / Math.max(1, a.length - 1));
        }
        /** half-width of the 95% interval with the Nadeau-Bengio corrected variance. */
        double ci(double[] a) {
            double crit = a.length >= 30 ? 1.98 : 2.26;
            return crit * sd(a) * Math.sqrt(1.0 / a.length + (double) nTest / nTrain);
        }
    }

    // ------------------------------------------------------------------ classify command
    public static void classify(String trainPath, String testPath, String outDir, int folds,
                                int repeats, long seed, String only) throws Exception {
        Instances train = load(trainPath);
        Instances test = testPath == null ? null : load(testPath);
        File out = new File(outDir).getAbsoluteFile();
        out.mkdirs();
        Set<String> filter = only == null ? null : new HashSet<>(Arrays.asList(only.toUpperCase().split(",")));
        int yes = positiveIndex(train);

        System.out.printf("Training data: %d instances, %d attributes, class = %s%n",
                train.numInstances(), train.numAttributes(), train.classAttribute().name());
        System.out.printf("%d x %d-fold stratified cross-validation, seed %d%n%n", repeats, folds, seed);

        List<Result> results = new ArrayList<>();
        for (Map.Entry<String, ModelSpec> e : configs().entrySet()) {
            if (filter != null && !filter.contains(e.getKey())) continue;
            Result r = crossValidate(e.getKey(), e.getValue(), train, folds, repeats, seed, yes);
            results.add(r);

            long t0 = System.nanoTime();
            Classifier fin = e.getValue().create();
            fin.buildClassifier(train);
            double finalMs = (System.nanoTime() - t0) / 1e6;
            File model = new File(out, e.getKey() + ".model");
            SerializationHelper.write(model.getPath(), fin);
            System.out.printf("  %-24s AUC %.3f  acc %.1f%%  build %.1f ms  -> %s (final fit %.0f ms)%n",
                    e.getKey(), r.mean(r.auc), 100 * r.mean(r.acc), r.buildMs, model.getName(), finalMs);
        }
        printTable(results);
        writeCsv(new File(out, "cv_results.csv"), results);
        printComparison(results);

        if (test != null) {
            System.out.println("\nHold-out check on " + new File(testPath).getName()
                    + " (models trained on the training file, scored once)");
            System.out.printf("%-24s %8s %9s %7s %7s %7s%n", "model", "acc", "precision", "recall", "F1", "AUC");
            for (Result r : results) {
                Classifier c = (Classifier) SerializationHelper.read(new File(out, r.name + ".model").getPath());
                Evaluation ev = new Evaluation(train);
                ev.evaluateModel(c, test);
                System.out.printf(Locale.ROOT, "%-24s %7.1f%% %9.3f %7.3f %7.3f %7.3f%n", r.name,
                        ev.pctCorrect(), nz(ev.precision(yes)), nz(ev.recall(yes)), nz(ev.fMeasure(yes)), ev.areaUnderROC(yes));
            }
        }
    }

    static Result crossValidate(String name, ModelSpec spec, Instances data, int folds, int repeats,
                                long seed, int yes) throws Exception {
        int n = folds * repeats;
        Result r = new Result();
        r.name = name;
        r.acc = new double[n]; r.prec = new double[n]; r.rec = new double[n]; r.f1 = new double[n]; r.auc = new double[n];
        double buildNs = 0, predictNs = 0;
        int k = 0;
        for (int rep = 0; rep < repeats; rep++) {
            Instances d = new Instances(data);
            d.randomize(new Random(seed + rep));          // same seed => same folds for every model
            d.stratify(folds);
            for (int f = 0; f < folds; f++, k++) {
                Instances tr = d.trainCV(folds, f), te = d.testCV(folds, f);
                Classifier c = spec.create();

                long t0 = System.nanoTime();
                c.buildClassifier(tr);
                buildNs += System.nanoTime() - t0;

                Evaluation ev = new Evaluation(tr);
                for (Instance inst : te) {
                    long t1 = System.nanoTime();
                    double[] dist = c.distributionForInstance(inst);
                    predictNs += System.nanoTime() - t1;
                    ev.evaluateModelOnceAndRecordPrediction(dist, inst);
                }
                r.acc[k] = ev.pctCorrect() / 100.0;
                r.prec[k] = nz(ev.precision(yes));
                r.rec[k] = nz(ev.recall(yes));
                r.f1[k] = nz(ev.fMeasure(yes));
                r.auc[k] = ev.areaUnderROC(yes);
                r.nTrain = tr.numInstances();
                r.nTest = te.numInstances();
            }
        }
        r.buildMs = buildNs / 1e6 / n;
        r.predictMs = predictNs / 1e6 / n;
        return r;
    }

    static void printTable(List<Result> rs) {
        System.out.println();
        System.out.printf("%-24s %7s %9s %7s %6s %-18s %9s %10s%n",
                "model", "acc", "precision", "recall", "F1", "AUC [95% CI]", "build ms", "predict ms");
        for (Result r : rs)
            System.out.println(String.format(Locale.ROOT, "%-24s %6.1f%% %9.3f %7.3f %6.3f %.3f [%.3f,%.3f] %9.1f %10.2f",
                    r.name, 100 * r.mean(r.acc), r.mean(r.prec), r.mean(r.rec), r.mean(r.f1),
                    r.mean(r.auc), r.mean(r.auc) - r.ci(r.auc), r.mean(r.auc) + r.ci(r.auc), r.buildMs, r.predictMs));
        System.out.println("(times are per fold: ~" + (rs.isEmpty() ? 0 : rs.get(0).nTrain) + " training and ~"
                + (rs.isEmpty() ? 0 : rs.get(0).nTest) + " test instances, single-threaded)");
        Result best = rs.stream().max(Comparator.comparingDouble(x -> x.mean(x.auc))).orElse(null);
        if (best != null) System.out.println("Selected model (highest mean AUC, fixed rule): " + best.name);
    }

    /** Paired corrected resampled t statistic of AUC differences against DECISIONTREE (Nadeau & Bengio). */
    static void printComparison(List<Result> rs) {
        Result ref = rs.stream().filter(x -> x.name.equals("DECISIONTREE")).findFirst().orElse(null);
        if (ref == null || ref.auc.length < 10) return;
        System.out.println("\nAUC difference vs DECISIONTREE (same folds, corrected resampled t; |t| > 2 ~ significant,");
        System.out.println("not adjusted for the number of comparisons):");
        for (Result r : rs) {
            if (r == ref) continue;
            int n = r.auc.length;
            double[] d = new double[n];
            for (int i = 0; i < n; i++) d[i] = r.auc[i] - ref.auc[i];
            double m = Arrays.stream(d).average().orElse(0);
            double var = Arrays.stream(d).map(x -> (x - m) * (x - m)).sum() / (n - 1);
            double se = Math.sqrt((1.0 / n + (double) r.nTest / r.nTrain) * var);
            System.out.printf(Locale.ROOT, "  %-24s %+.3f   t = %+.2f%n", r.name, m, se == 0 ? 0 : m / se);
        }
    }

    static void writeCsv(File f, List<Result> rs) throws Exception {
        try (PrintWriter w = new PrintWriter(f, "UTF-8")) {
            w.println("model,accuracy,precision,recall,f1,auc,auc_ci_halfwidth,build_ms,predict_ms");
            for (Result r : rs)
                w.println(String.format(Locale.ROOT, "%s,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.2f,%.3f", r.name,
                        r.mean(r.acc), r.mean(r.prec), r.mean(r.rec), r.mean(r.f1), r.mean(r.auc), r.ci(r.auc),
                        r.buildMs, r.predictMs));
        }
    }

    // ------------------------------------------------------------------ predict command
    public static void predict(String modelPath, String testPath, String outPath) throws Exception {
        Classifier c = (Classifier) SerializationHelper.read(new File(modelPath).getAbsolutePath());
        Instances test = load(testPath);
        File out = Main.outFile(outPath);
        int yes = positiveIndex(test);
        int right = 0;
        try (PrintWriter w = new PrintWriter(out, "UTF-8")) {
            w.println("row,actual,predicted,probability_" + test.classAttribute().value(yes));
            for (int i = 0; i < test.numInstances(); i++) {
                Instance inst = test.instance(i);
                double[] dist = c.distributionForInstance(inst);
                int pred = 0;
                for (int j = 1; j < dist.length; j++) if (dist[j] > dist[pred]) pred = j;
                if (!inst.classIsMissing() && pred == (int) inst.classValue()) right++;
                w.println((i + 1) + "," + (inst.classIsMissing() ? "?" : test.classAttribute().value((int) inst.classValue()))
                        + "," + test.classAttribute().value(pred) + "," + String.format(Locale.ROOT, "%.4f", dist[yes]));
            }
        }
        System.out.printf("%d predictions written to %s (accuracy vs labels in file: %.1f%%)%n",
                test.numInstances(), out, 100.0 * right / test.numInstances());
    }

    // ------------------------------------------------------------------ helpers
    /** Loads ARFF or CSV from an absolute or relative path; the last attribute is the class. */
    static Instances load(String path) throws Exception {
        File f = new File(path).getAbsoluteFile();
        if (!f.exists()) throw new java.io.FileNotFoundException(f.getPath());
        Instances d = DataSource.read(f.getPath());
        if (d.classIndex() < 0) d.setClassIndex(d.numAttributes() - 1);
        return d;
    }

    static int positiveIndex(Instances d) {
        int i = d.classAttribute().indexOfValue("yes");
        return i >= 0 ? i : d.numClasses() - 1;
    }

    static double nz(double v) { return Double.isNaN(v) ? 0 : v; }
}
