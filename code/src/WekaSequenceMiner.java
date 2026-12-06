import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;

import weka.associations.GeneralizedSequentialPatterns;
import weka.core.Capabilities;
import weka.core.Capabilities.Capability;
import weka.core.Instances;
import weka.core.converters.ConverterUtils.DataSource;

/**
 * Sequential pattern mining with Weka's GeneralizedSequentialPatterns (GSP; package generalizedSequentialPatterns).
 *
 * Usage: WekaSequenceMiner --input <arff> --min-support <fraction> --out <file> [--model <file>]
 *
 * Input layout (written by src/sequence_data.py): attribute 0 is the sequence ID (customer, nominal, every value
 * present, rows grouped by it in declaration order and in time order within a sequence); every other attribute is one
 * product whose single nominal value is the product code, missing when the product is not on that invoice.
 * Weka prints elements by value, so patterns read as <{85123A}{22423}> (support count).
 *
 * Note: GSP turns --min-support into a count with Math.round(minSupport * sequences).
 *
 * Missing values: the package's capability check rejects them, but its matching code handles them as intended here
 * (Element.isContainedBy returns false when the item's attribute is missing, i.e. "product not on this invoice").
 * Encoding absence as a value instead would make "not bought" an item and explode the candidate sets. So the subclass
 * below only relaxes the capability check; the algorithm is unchanged, and every support count is re-verified
 * independently in Python (scripts/run_sequence_mining.py).
 */
public class WekaSequenceMiner {
    static class SparseGSP extends GeneralizedSequentialPatterns {
        private static final long serialVersionUID = 1L;
        @Override
        public Capabilities getCapabilities() {
            Capabilities result = super.getCapabilities();
            result.enable(Capability.MISSING_VALUES);
            return result;
        }
    }

    public static void main(String[] args) throws Exception {
        run(args);
    }

    /** Runs GSP; returns the output file. Called by main and by DataMiningFramework. */
    public static Path run(String[] args) throws Exception {
        Locale.setDefault(Locale.US);
        Map<String, String> o = new LinkedHashMap<>();
        for (int i = 0; i + 1 < args.length; i += 2) o.put(args[i].replaceFirst("^--", ""), args[i + 1]);
        for (String required : new String[]{"input", "min-support", "out"})
            if (!o.containsKey(required)) throw new IllegalArgumentException("Missing --" + required);

        Path input = Paths.get(o.get("input")).toAbsolutePath().normalize();
        if (!Files.isRegularFile(input)) throw new IllegalArgumentException("No such file: " + input);
        long loadStart = System.nanoTime();
        Instances data = DataSource.read(input.toString());
        double loadMs = (System.nanoTime() - loadStart) / 1e6;
        if (!data.attribute(0).isNominal()) throw new IllegalArgumentException("Attribute 0 must be the nominal sequence ID.");

        GeneralizedSequentialPatterns gsp = new SparseGSP();
        gsp.setDataSeqID(0);
        gsp.setMinSupport(Double.parseDouble(o.get("min-support")));
        long start = System.nanoTime();
        gsp.buildAssociations(data);
        double buildMs = (System.nanoTime() - start) / 1e6;

        String result = gsp.toString();
        String header = String.format(Locale.US, "%% input=%s%n%% sequences=%d rows=%d items=%d min_support=%s min_count=%d%n"
                        + "%% load_ms=%.1f build_ms=%.1f weka=%s%n", input, data.attribute(0).numValues(), data.numInstances(),
                data.numAttributes() - 1, o.get("min-support"), Math.round(gsp.getMinSupport() * data.attribute(0).numValues()),
                loadMs, buildMs, weka.core.Version.VERSION);
        Path out = Paths.get(o.get("out")).toAbsolutePath().normalize();
        if (out.getParent() != null) Files.createDirectories(out.getParent());
        Files.writeString(out, header + result, StandardCharsets.UTF_8);
        if (o.containsKey("model")) weka.core.SerializationHelper.write(Paths.get(o.get("model")).toAbsolutePath().toString(), gsp);
        System.out.printf(Locale.US, "GSP: %s, build %.1f ms -> %s%n", result.lines().filter(l -> l.startsWith("Total number")).findFirst().orElse("?"),
                buildMs, out);
        return out;
    }
}
