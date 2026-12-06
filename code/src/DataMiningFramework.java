import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

import weka.classifiers.Classifier;
import weka.classifiers.Evaluation;
import weka.core.Instances;
import weka.core.SerializationHelper;
import weka.core.converters.ConverterUtils.DataSource;

/**
 * Single entry point of the data mining framework (IT160IU project).
 *
 *   java -jar framework.jar classify  --train <file> [--test <file>] [--method all|M1,M2] [--out <dir>]
 *                                     [--folds 10] [--repeats 1] [--seed 42] [--keep a,b,c]
 *   java -jar framework.jar predict   --model <file> --test <file> [--out <file.csv>]
 *   java -jar framework.jar sequences --input <file> [--min-support 0.02] [--out <dir>]
 *   java -jar framework.jar rules     --input <basket.arff> [--algorithm both|apriori|fpgrowth] [--min-support 0.05]
 *                                     [--min-confidence 0.3] [--max-items 3] [--out <dir>]
 *
 * Paths may be absolute or relative (to the current directory); files may be anywhere. Training and test files are
 * ARFF (or CSV, which Weka converts on load); the class is the last attribute. Methods: DECISIONTREE (J48),
 * NAIVEBAYES, RANDOMFOREST, BASELINE (majority class), and SEGMENTED_<method> (one model per value of a nominal
 * 'segment' attribute). `classify` saves one binary model per method, named after it (e.g. output/DECISIONTREE.model).
 */
public class DataMiningFramework {
    static final List<String> DEFAULT_METHODS = List.of("BASELINE", "DECISIONTREE", "NAIVEBAYES", "RANDOMFOREST");

    static void usage() {
        System.out.println(String.join("\n",
            "Data mining framework: classification (Weka) and sequential pattern mining (Weka GSP)",
            "",
            "Usage:",
            "  java -jar framework.jar classify  --train <file> [--test <file>] [--method all|M1,M2,...] [--out <dir>]",
            "                                    [--folds 10] [--repeats 1] [--seed 42] [--keep attr1,attr2,...]",
            "  java -jar framework.jar predict   --model <file> --test <file> [--out <predictions.csv>]",
            "  java -jar framework.jar sequences --input <file> [--min-support 0.02] [--out <dir>]",
            "  java -jar framework.jar rules     --input <basket.arff> [--algorithm both|apriori|fpgrowth] [--min-support 0.05]",
            "                                    [--min-confidence 0.3] [--max-items 3] [--out <dir>]",
            "",
            "classify   10-fold cross-validation on --train (accuracy, precision, recall, F1, AUC, build and predict time),",
            "           then one model per method fitted on all of --train and saved as <out>/<METHOD>.model;",
            "           if --test is given, the saved models are evaluated on it. Default --out: output",
            "predict    applies a saved .model to a file; writes per-instance predictions and, if the file has",
            "           class values, prints the evaluation",
            "sequences  frequent sequential patterns (GSP) from a sequence ARFF (attribute 0 = sequence ID)",
            "rules      association rules (Apriori, FP-Growth) from a basket ARFF: one row per basket, one {absent,present}",
            "           column per product; writes <algorithm>_rules.csv and rules_benchmark.csv (time per algorithm)",
            "",
            "Methods: DECISIONTREE (J48), NAIVEBAYES, RANDOMFOREST, BASELINE, SEGMENTED_<method>; 'all' = "
                + String.join(",", DEFAULT_METHODS),
            "Paths may be absolute or relative. The class attribute is the last one."));
    }

    static Map<String, String> options(String[] args, int from) {
        Map<String, String> o = new LinkedHashMap<>();
        for (int i = from; i < args.length; i++) {
            if (!args[i].startsWith("--")) throw new IllegalArgumentException("Unexpected argument: " + args[i]);
            if (i + 1 >= args.length || args[i + 1].startsWith("--")) throw new IllegalArgumentException("Missing value for " + args[i]);
            o.put(args[i].substring(2), args[++i]);
        }
        return o;
    }

    static String need(Map<String, String> o, String name) {
        String value = o.get(name);
        if (value == null) throw new IllegalArgumentException("Missing --" + name);
        return value;
    }

    static void classify(Map<String, String> o) throws Exception {
        String train = need(o, "train");
        Path out = Paths.get(o.getOrDefault("out", "output"));
        String methodOption = o.getOrDefault("method", "all");
        List<String> methods = methodOption.equalsIgnoreCase("all") ? DEFAULT_METHODS
                : Arrays.stream(methodOption.split(",")).map(m -> m.trim().toUpperCase(Locale.ROOT)).toList();
        String run = "run" + System.currentTimeMillis();  // rows of this run in metrics.csv
        for (String method : methods) {
            List<String> args = new ArrayList<>(List.of("--method", method, "--train", train, "--out", out.toString(), "--label", run));
            for (String passThrough : new String[]{"test", "folds", "repeats", "seed", "keep", "class", "positive", "segment-attribute"})
                if (o.containsKey(passThrough)) { args.add("--" + passThrough); args.add(o.get(passThrough)); }
            WekaClassifierRunner.run(args.toArray(new String[0]));
        }
        printSummary(out.toAbsolutePath().normalize().resolve("metrics.csv"), run);
    }

    static void printSummary(Path metrics, String run) throws Exception {
        List<String> lines = Files.readAllLines(metrics, StandardCharsets.UTF_8);
        List<String> header = Arrays.asList(lines.get(0).split(","));
        int label = header.indexOf("label"), method = header.indexOf("method"), phase = header.indexOf("phase");
        String[] shown = {"accuracy", "precision", "recall", "f1", "auc", "build_ms", "predict_ms"};
        System.out.printf("%n%-22s %-6s", "method", "phase");
        for (String name : shown) System.out.printf(" %10s", name);
        System.out.println();
        for (String line : lines.subList(1, lines.size())) {
            String[] f = line.split(",", -1);
            if (!f[label].equals(run)) continue;
            System.out.printf("%-22s %-6s", f[method], f[phase]);
            for (String name : shown) System.out.printf(Locale.US, " %10.4f", Double.parseDouble(f[header.indexOf(name)]));
            System.out.println();
        }
        System.out.println("\ncv: pooled over the folds, as Weka reports cross-validation; build_ms/predict_ms are per fold for cv and for the whole file for test.");
        System.out.println("Models, reports and metrics.csv are in " + metrics.getParent());
    }

    static void predict(Map<String, String> o) throws Exception {
        Path modelFile = Paths.get(need(o, "model")).toAbsolutePath().normalize();
        Path testFile = Paths.get(need(o, "test")).toAbsolutePath().normalize();
        if (!Files.isRegularFile(modelFile)) throw new IllegalArgumentException("No such file: " + modelFile);
        Object[] saved = SerializationHelper.readAll(modelFile.toString());
        Classifier model = (Classifier) saved[0];
        Instances header = saved.length > 1 && saved[1] instanceof Instances ? (Instances) saved[1] : null;
        Instances test = WekaClassifierRunner.load(testFile.toString(), null);
        if (header != null) {
            test.setClassIndex(header.classIndex());
            String mismatch = header.equalHeadersMsg(test);
            if (mismatch != null) throw new IllegalArgumentException("The test file does not match the model's training data: " + mismatch);
        }
        Instances reference = header != null ? header : test;
        Evaluation eval = new Evaluation(reference);
        Path out = Paths.get(o.getOrDefault("out", "predictions.csv")).toAbsolutePath().normalize();
        if (out.getParent() != null) Files.createDirectories(out.getParent());
        boolean labelled = false;
        long start = System.nanoTime();
        double[][] distributions = new double[test.numInstances()][];
        double[] predicted = new double[test.numInstances()];
        for (int i = 0; i < test.numInstances(); i++) {
            distributions[i] = model.distributionForInstance(test.instance(i));
            predicted[i] = eval.evaluateModelOnceAndRecordPrediction(distributions[i], test.instance(i));
            labelled |= !test.instance(i).classIsMissing();
        }
        double predictMs = (System.nanoTime() - start) / 1e6;
        try (PrintWriter w = new PrintWriter(Files.newBufferedWriter(out, StandardCharsets.UTF_8))) {
            StringBuilder head = new StringBuilder("row,actual,predicted");
            for (int c = 0; c < reference.classAttribute().numValues(); c++) head.append(",p_").append(reference.classAttribute().value(c));
            w.println(head);
            for (int i = 0; i < test.numInstances(); i++) {
                String actual = test.instance(i).classIsMissing() ? "?" : test.classAttribute().value((int) test.instance(i).classValue());
                StringBuilder row = new StringBuilder(i + "," + actual + "," + reference.classAttribute().value((int) predicted[i]));
                for (double p : distributions[i]) row.append(String.format(Locale.US, ",%.6f", p));
                w.println(row);
            }
        }
        System.out.printf(Locale.US, "Predicted %d instances in %.1f ms with %s -> %s%n", test.numInstances(), predictMs, modelFile.getFileName(), out);
        if (labelled) {
            System.out.println(eval.toSummaryString("=== Evaluation on " + testFile + " ===", false));
            System.out.println(eval.toClassDetailsString());
            System.out.println(eval.toMatrixString());
        }
    }

    static void sequences(Map<String, String> o) throws Exception {
        Path out = Paths.get(o.getOrDefault("out", "output"));
        WekaSequenceMiner.run(new String[]{"--input", need(o, "input"), "--min-support", o.getOrDefault("min-support", "0.02"),
                "--out", out.resolve("gsp_output.txt").toString(), "--model", out.resolve("GSP.model").toString()});
        System.out.println("Patterns are listed in " + out.toAbsolutePath().normalize().resolve("gsp_output.txt"));
    }

    static void rules(Map<String, String> o) throws Exception {
        String algorithm = o.getOrDefault("algorithm", "both").toLowerCase(Locale.ROOT);
        if (!List.of("both", "apriori", "fpgrowth").contains(algorithm)) throw new IllegalArgumentException("--algorithm must be both, apriori or fpgrowth");
        WekaRuleMiner.run(need(o, "input"), algorithm, Double.parseDouble(o.getOrDefault("min-support", "0.05")),
                Double.parseDouble(o.getOrDefault("min-confidence", "0.3")), Integer.parseInt(o.getOrDefault("max-items", "3")),
                Paths.get(o.getOrDefault("out", "output")));
    }
    public static void main(String[] args) {
        Locale.setDefault(Locale.US);
        if (args.length == 0 || args[0].equals("--help") || args[0].equals("-h") || args[0].equals("help")) {
            usage();
            return;
        }
        try {
            Map<String, String> o = options(args, 1);
            switch (args[0]) {
                case "classify" -> classify(o);
                case "predict" -> predict(o);
                case "sequences" -> sequences(o);
                case "rules" -> rules(o);
                default -> throw new IllegalArgumentException("Unknown command: " + args[0]);
            }
        } catch (IllegalArgumentException e) {
            System.err.println("Error: " + e.getMessage());
            System.err.println("Run with --help for usage.");
            System.exit(2);
        } catch (NoClassDefFoundError e) {
            System.err.println("Error: missing library " + e.getMessage() + ". Keep weka.jar (and generalizedSequentialPatterns.jar"
                    + " for sequences) in the lib/ folder next to framework.jar.");
            System.exit(3);
        } catch (Exception e) {
            System.err.println("Error: " + e);
            System.exit(1);
        }
    }
}
