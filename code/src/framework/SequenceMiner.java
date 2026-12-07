package framework;

import weka.associations.GeneralizedSequentialPatterns;
import weka.core.Capabilities;
import weka.core.Capabilities.Capability;
import weka.core.Instance;
import weka.core.Instances;
import weka.core.SerializationHelper;
import weka.core.converters.ConverterUtils.DataSource;

import java.io.File;
import java.io.PrintWriter;
import java.util.*;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Sequence mining component: Weka's GeneralizedSequentialPatterns (GSP, Srikant & Agrawal 1996).
 * Each customer is one sequence, each invoice is one step (an itemset of products).
 * A pattern such as {A}{B} gives the rule "bought A, later bought B" with
 * confidence = support({A}{B}) / support({A}).
 */
public class SequenceMiner {

    /**
     * Weka's GSP already treats a missing value as "item not in this invoice" when it matches
     * patterns, but its capability check rejects missing values. This subclass only lifts that check.
     */
    public static class Gsp extends GeneralizedSequentialPatterns {
        private static final long serialVersionUID = 1L;
        @Override
        public Capabilities getCapabilities() {
            Capabilities c = super.getCapabilities();
            c.enable(Capability.MISSING_VALUES);
            return c;
        }
    }

    static final Pattern LINE = Pattern.compile("\\[\\d+\\]\\s+<(.*)>\\s+\\((\\d+)\\)");
    static final Pattern ELEMENT = Pattern.compile("\\{([^}]*)\\}");

    public static void run(String inputPath, String outDir, double minSupport, boolean verify) throws Exception {
        File in = new File(inputPath).getAbsoluteFile();
        File out = new File(outDir).getAbsoluteFile();
        out.mkdirs();
        Instances data = DataSource.read(in.getPath());
        final int idAttr = 0;                                   // sequence id is the FIRST attribute (GSP requirement)
        int nSeq = data.attribute(idAttr).numValues();
        System.out.printf("Sequence data: %d invoices (rows), %d customer sequences, %d items%n",
                data.numInstances(), nSeq, data.numAttributes() - 1);

        Gsp gsp = new Gsp();
        gsp.setMinSupport(minSupport);
        gsp.setDataSeqID(idAttr);
        long t0 = System.nanoTime();
        gsp.buildAssociations(data);
        double sec = (System.nanoTime() - t0) / 1e9;
        String text = gsp.toString();

        // ---- parse patterns: list of elements (itemsets) -> support count
        Map<List<Set<String>>, Integer> support = new LinkedHashMap<>();
        for (String line : text.split("\n")) {
            Matcher m = LINE.matcher(line.trim());
            if (!m.matches()) continue;
            List<Set<String>> seq = new ArrayList<>();
            Matcher e = ELEMENT.matcher(m.group(1));
            while (e.find()) seq.add(new TreeSet<>(Arrays.asList(e.group(1).split(","))));
            support.put(seq, Integer.parseInt(m.group(2)));
        }
        int minCount = (int) Math.round(minSupport * nSeq);      // same rounding as GSP
        System.out.printf("GSP finished in %.2f s: %d frequent sequences (min support %.1f%% = %d customers)%n",
                sec, support.size(), 100 * minSupport, minCount);

        // ---- shape of the result
        Map<String, Integer> shape = new TreeMap<>();
        for (List<Set<String>> s : support.keySet()) {
            int items = s.stream().mapToInt(Set::size).sum();
            String key = s.size() == 1 ? (items == 1 ? "single products" : "same-invoice sets")
                    : s.size() + "-invoice sequences";
            shape.merge(key, 1, Integer::sum);
        }
        shape.forEach((k, v) -> System.out.printf("  %-22s %d%n", k, v));

        // ---- sequential rules {A}{B}
        int repeat = 0, cross = 0;
        File rules = new File(out, "sequential_rules.csv");
        try (PrintWriter w = new PrintWriter(rules, "UTF-8")) {
            w.println("antecedent,consequent,type,support_count,support,confidence");
            for (Map.Entry<List<Set<String>>, Integer> e : support.entrySet()) {
                List<Set<String>> s = e.getKey();
                if (s.size() != 2 || s.get(0).size() != 1 || s.get(1).size() != 1) continue;
                Integer a = support.get(Collections.singletonList(s.get(0)));
                if (a == null || a == 0) continue;
                String A = s.get(0).iterator().next(), B = s.get(1).iterator().next();
                boolean rep = A.equals(B);
                if (rep) repeat++; else cross++;
                w.printf(Locale.ROOT, "%s,%s,%s,%d,%.4f,%.4f%n", A, B, rep ? "repeat" : "cross",
                        e.getValue(), (double) e.getValue() / nSeq, (double) e.getValue() / a);
            }
        }
        System.out.printf("Sequential rules: %d (%d repeat purchases, %d cross-product)%n", repeat + cross, repeat, cross);

        try (PrintWriter w = new PrintWriter(new File(out, "sequential_patterns.txt"), "UTF-8")) { w.print(text); }
        SerializationHelper.write(new File(out, "GSP.model").getPath(), gsp);   // binary named after the method
        System.out.println("Written: " + rules.getName() + ", sequential_patterns.txt, GSP.model in " + out);

        if (verify) verify(data, idAttr, support, minCount);
    }

    /** Independent brute-force support count: compares every pattern's GSP count with a direct scan. */
    static void verify(Instances data, int idAttr, Map<List<Set<String>>, Integer> support, int minCount) {
        List<List<Set<String>>> customers = new ArrayList<>();
        List<Set<String>> cur = null;
        double lastId = Double.NaN;
        for (Instance inst : data) {
            if (inst.value(idAttr) != lastId) { cur = new ArrayList<>(); customers.add(cur); lastId = inst.value(idAttr); }
            Set<String> items = new TreeSet<>();
            for (int a = 1; a < data.numAttributes(); a++) if (!inst.isMissing(a)) items.add(inst.stringValue(a));
            cur.add(items);
        }
        int bad = 0;
        for (Map.Entry<List<Set<String>>, Integer> e : support.entrySet()) {
            int n = 0;
            for (List<Set<String>> c : customers) if (contains(c, e.getKey())) n++;
            if (n != e.getValue()) bad++;
        }
        System.out.printf("Verification: %d of %d pattern support counts differ from a direct count%n",
                bad, support.size());
        // completeness for single products
        Map<String, Integer> single = new HashMap<>();
        for (List<Set<String>> c : customers) {
            Set<String> s = new HashSet<>();
            c.forEach(s::addAll);
            for (String p : s) single.merge(p, 1, Integer::sum);
        }
        int missed = 0;
        for (Map.Entry<String, Integer> e : single.entrySet())
            if (e.getValue() >= minCount && !support.containsKey(Collections.singletonList(new TreeSet<>(Collections.singleton(e.getKey()))))) missed++;
        System.out.printf("Verification: %d frequent single products missed by GSP%n", missed);
    }

    /** True if the pattern's elements appear, in order, as subsets of distinct invoices. */
    static boolean contains(List<Set<String>> invoices, List<Set<String>> pattern) {
        int p = 0;
        for (Set<String> inv : invoices) {
            if (p < pattern.size() && inv.containsAll(pattern.get(p))) p++;
        }
        return p == pattern.size();
    }
}
