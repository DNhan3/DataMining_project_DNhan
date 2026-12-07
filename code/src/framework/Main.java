package framework;

import java.io.File;
import java.util.HashMap;
import java.util.Map;

/**
 * Single command-line entry point of the data mining framework (framework.jar).
 *
 *   preprocess --input retail.csv --out data
 *   classify   --train train.arff [--test later.arff] --out output
 *   predict    --model output/NAIVEBAYES.model --test later.arff --out predictions.csv
 *   sequences  --input sequences.arff --min-support 0.02 --out output
 *
 * All paths may be absolute or relative; files can be anywhere.
 */
public class Main {

    public static void main(String[] args) throws Exception {
        if (args.length == 0) {
            usage();
            return;
        }
        String cmd = args[0].toLowerCase();
        Map<String, String> opt = parse(args);
        switch (cmd) {
            case "preprocess":
                Preprocessor.run(need(opt, "input"), opt.getOrDefault("out", "data"),
                        opt.getOrDefault("cutoff", "2011-08-01"),
                        opt.getOrDefault("later", "2011-09-10"),
                        Integer.parseInt(opt.getOrDefault("horizon", "90")),
                        Integer.parseInt(opt.getOrDefault("top-items", "100")));
                break;
            case "classify":
                ClassifierRunner.classify(need(opt, "train"), opt.get("test"),
                        opt.getOrDefault("out", "output"),
                        Integer.parseInt(opt.getOrDefault("folds", "10")),
                        Integer.parseInt(opt.getOrDefault("repeats", "1")),
                        Long.parseLong(opt.getOrDefault("seed", "1")),
                        opt.get("only"));
                break;
            case "predict":
                ClassifierRunner.predict(need(opt, "model"), need(opt, "test"),
                        opt.getOrDefault("out", "predictions.csv"));
                break;
            case "sequences":
                SequenceMiner.run(need(opt, "input"), opt.getOrDefault("out", "output"),
                        Double.parseDouble(opt.getOrDefault("min-support", "0.02")),
                        opt.containsKey("verify"));
                break;
            default:
                usage();
        }
    }

    /** Parses "--key value" pairs; a key with no value (e.g. --verify) maps to "true". */
    static Map<String, String> parse(String[] args) {
        Map<String, String> m = new HashMap<>();
        for (int i = 1; i < args.length; i++) {
            if (!args[i].startsWith("--")) continue;
            String key = args[i].substring(2);
            if (i + 1 < args.length && !args[i + 1].startsWith("--")) m.put(key, args[++i]);
            else m.put(key, "true");
        }
        return m;
    }

    static String need(Map<String, String> opt, String key) {
        String v = opt.get(key);
        if (v == null) throw new IllegalArgumentException("Missing required option --" + key);
        return v;
    }

    /** Resolves a user path (relative or absolute) and makes sure its parent folder exists. */
    static File outFile(String path) {
        File f = new File(path).getAbsoluteFile();
        File dir = f.getParentFile();
        if (dir != null) dir.mkdirs();
        return f;
    }

    static void usage() {
        System.out.println(String.join("\n",
                "Usage: java -jar framework.jar <command> [options]",
                "",
                "  preprocess --input <retail.csv> [--out data] [--cutoff 2011-08-01]",
                "             [--later 2011-09-10] [--horizon 90] [--top-items 100]",
                "      Clean the raw Online Retail data, analyse it, and write ARFF files.",
                "  classify   --train <train.arff> [--test <later.arff>] [--out output]",
                "             [--folds 10] [--repeats 1] [--seed 1] [--only NAME,NAME]",
                "      10-fold CV of all classifiers + improvements; saves NAME.model binaries.",
                "  predict    --model <NAME.model> --test <file.arff> [--out predictions.csv]",
                "  sequences  --input <sequences.arff> [--min-support 0.02] [--out output] [--verify]",
                "      Sequence mining with Weka GSP; writes patterns, rules and GSP.model."));
    }
}
