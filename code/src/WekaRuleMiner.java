import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.List;
import java.util.Locale;

import weka.associations.Apriori;
import weka.associations.AssociationRule;
import weka.associations.AssociationRules;
import weka.associations.FPGrowth;
import weka.associations.Item;
import weka.core.Instances;
import weka.core.converters.ConverterUtils.DataSource;

/**
 * Association rules with Weka's Apriori and FP-Growth on a binary basket ARFF (every attribute is one product with the
 * values {absent,present}; one row per basket). Used by `framework.jar rules`.
 * For each algorithm it writes <out>/<algorithm>_rules.csv and appends a row to <out>/rules_benchmark.csv (fit and rule
 * generation time together, because Weka does both in one call).
 */
public class WekaRuleMiner {
    static String side(Collection<Item> items) {
        List<String> names = new ArrayList<>();
        for (Item item : items) names.add(item.getAttribute().name());
        Collections.sort(names);
        return String.join("|", names);
    }

    static AssociationRules mine(String algorithm, Instances data, double minSupport, double minConfidence, int maxItems) throws Exception {
        int n = data.numInstances();
        // Weka Apriori rounds support*N while FP-Growth takes the ceiling; this effective support gives both the same integer count.
        int required = Math.max(1, (int) Math.ceil(minSupport * n - 1e-10));
        double effective = (required - 0.25) / n;
        if (algorithm.equals("apriori")) {
            Apriori model = new Apriori();
            model.setTreatZeroAsMissing(true);          // 'absent' (first value) is not an item
            model.setRemoveAllMissingCols(false);
            model.setUpperBoundMinSupport(1.0);
            model.setLowerBoundMinSupport(effective);
            model.setDelta(1.0);
            model.setMinMetric(minConfidence);
            model.setNumRules(1000000);
            model.buildAssociations(data);
            return model.getAssociationRules();
        }
        FPGrowth model = new FPGrowth();
        model.setPositiveIndex(2);                      // 'present'
        model.setUpperBoundMinSupport(1.0);
        model.setLowerBoundMinSupport(effective);
        model.setFindAllRulesForSupportLevel(true);
        model.setNumRulesToFind(1000000);
        model.setMinMetric(minConfidence);
        model.setMaxNumberOfItems(maxItems);
        model.buildAssociations(data);
        return model.getAssociationRules();
    }

    static int write(AssociationRules rules, Path file, int maxItems) throws Exception {
        int written = 0;
        try (PrintWriter out = new PrintWriter(Files.newBufferedWriter(file, StandardCharsets.UTF_8))) {
            out.println("antecedent,consequent,count_antecedent,count_consequent,count_both,n_baskets,support,confidence,lift");
            for (AssociationRule rule : rules.getRules()) {
                if (rule.getPremise().size() + rule.getConsequence().size() > maxItems) continue;
                double n = rule.getTotalTransactions();
                double confidence = rule.getTotalSupport() / (double) rule.getPremiseSupport();
                double lift = confidence / (rule.getConsequenceSupport() / n);
                out.printf(Locale.US, "\"%s\",\"%s\",%d,%d,%d,%d,%.6f,%.6f,%.6f%n", side(rule.getPremise()), side(rule.getConsequence()),
                        rule.getPremiseSupport(), rule.getConsequenceSupport(), rule.getTotalSupport(), (long) n,
                        rule.getTotalSupport() / n, confidence, lift);
                written++;
            }
        }
        return written;
    }

    /** args: --input <arff> [--algorithm apriori|fpgrowth|both] [--min-support 0.05] [--min-confidence 0.3] [--max-items 3] --out <dir> */
    public static void run(String input, String algorithm, double minSupport, double minConfidence, int maxItems, Path out) throws Exception {
        Instances data = DataSource.read(input);
        data.setClassIndex(-1);
        for (int i = 0; i < data.numAttributes(); i++) {
            if (!data.attribute(i).isNominal() || data.attribute(i).numValues() != 2)
                throw new IllegalArgumentException("Attribute " + data.attribute(i).name() + " is not a binary {absent,present} product column.");
        }
        Files.createDirectories(out);
        List<String> algorithms = algorithm.equals("both") ? List.of("apriori", "fpgrowth") : List.of(algorithm);
        Path benchmark = out.resolve("rules_benchmark.csv");
        boolean fresh = !Files.exists(benchmark);
        try (PrintWriter b = new PrintWriter(Files.newBufferedWriter(benchmark, StandardCharsets.UTF_8,
                java.nio.file.StandardOpenOption.CREATE, java.nio.file.StandardOpenOption.APPEND))) {
            if (fresh) b.println("algorithm,min_support,min_confidence,max_items,n_baskets,n_products,fit_and_rules_ms,rules");
            for (String name : algorithms) {
                long start = System.nanoTime();
                AssociationRules rules = mine(name, new Instances(data), minSupport, minConfidence, maxItems);
                double ms = (System.nanoTime() - start) / 1e6;
                int written = write(rules, out.resolve(name + "_rules.csv"), maxItems);
                b.printf(Locale.US, "%s,%s,%s,%d,%d,%d,%.1f,%d%n", name, minSupport, minConfidence, maxItems, data.numInstances(), data.numAttributes(), ms, written);
                System.out.printf(Locale.US, "%s: %d rules (support >= %s, confidence >= %s, up to %d items), fit and rule generation %.1f ms -> %s%n",
                        name, written, minSupport, minConfidence, maxItems, ms, out.resolve(name + "_rules.csv").toAbsolutePath().normalize());
            }
        }
    }

    public static void main(String[] args) throws Exception {
        run(args[0], args[1], Double.parseDouble(args[2]), Double.parseDouble(args[3]), Integer.parseInt(args[4]), Paths.get(args[5]));
    }
}
