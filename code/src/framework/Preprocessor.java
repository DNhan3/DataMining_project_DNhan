package framework;

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.time.LocalDate;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.time.temporal.ChronoUnit;
import java.util.*;

/**
 * Step 1: cleaning, analysis and ARFF generation for the UCI Online Retail data.
 * Input is the raw data exported as CSV (columns InvoiceNo, StockCode, Description, Quantity,
 * InvoiceDate, UnitPrice, CustomerID, Country).
 *
 * Rows are separated, never silently dropped: every removed row is counted under its FIRST
 * exclusion reason so the cleaning log adds up.
 */
public class Preprocessor {

    static final String[] DATE_PATTERNS = {
            "yyyy-MM-dd HH:mm:ss", "yyyy-MM-dd H:mm", "yyyy-MM-dd'T'HH:mm:ss",
            "M/d/yyyy H:mm", "M/d/yyyy H:mm:ss", "d/M/yyyy H:mm", "dd-MM-yyyy HH:mm"};

    static class Basket {
        String invoice, country;
        Long cust;
        LocalDateTime date;
        Set<String> items = new LinkedHashSet<>();
        double value;
    }

    static class Cust {
        List<Basket> baskets = new ArrayList<>();
    }

    static final java.util.regex.Pattern NON_PRODUCT = java.util.regex.Pattern.compile(
            "(?i)POST|DOT|M|C2|D|S|B|PADS|CRUK|AMAZONFEE|BANK CHARGES|gift_.*");

    static final String[] FEATURES = {"Recency", "Frequency", "Monetary", "TenureDays",
            "Invoices90d", "MeanGapDays", "AvgBasketValue", "AvgBasketItems", "DistinctProducts"};

    public static void run(String input, String outDir, String cutoffStr, String laterStr,
                           int horizon, int topItems) throws Exception {
        LocalDate cutoff = LocalDate.parse(cutoffStr), later = LocalDate.parse(laterStr);
        File out = new File(outDir).getAbsoluteFile();
        new File(out, "clean").mkdirs();
        new File(out, "classification").mkdirs();
        new File(out, "sequences").mkdirs();
        StringBuilder log = new StringBuilder();

        // ---------- 1. read + clean ----------
        Map<String, Basket> baskets = new LinkedHashMap<>();
        Set<String> seenRows = new HashSet<>();
        Set<String> products = new HashSet<>(), countries = new HashSet<>();
        long raw = 0, dup = 0, cancelled = 0, badQty = 0, badPrice = 0, nonProduct = 0, noCust = 0, kept = 0;
        long invoicesWithTwoTimes = 0;
        Map<String, Integer> countryRows = new HashMap<>();
        DateTimeFormatter fmt = null;
        File cleanCsv = new File(out, "clean/clean_transactions.csv");

        try (BufferedReader br = new BufferedReader(new InputStreamReader(new FileInputStream(input), StandardCharsets.UTF_8));
             PrintWriter cw = new PrintWriter(cleanCsv, "UTF-8")) {
            String header = br.readLine();
            if (header != null && header.startsWith("﻿")) header = header.substring(1);
            List<String> cols = splitCsv(header);
            int iInv = col(cols, "InvoiceNo"), iStock = col(cols, "StockCode"), iQty = col(cols, "Quantity"),
                    iDate = col(cols, "InvoiceDate"), iPrice = col(cols, "UnitPrice"),
                    iCust = col(cols, "CustomerID"), iCountry = col(cols, "Country");
            cw.println("InvoiceNo,StockCode,Quantity,InvoiceDate,UnitPrice,CustomerID,Country");
            String line;
            while ((line = br.readLine()) != null) {
                if (line.isBlank()) continue;
                raw++;
                if (!seenRows.add(line)) { dup++; continue; }
                List<String> f = splitCsv(line);
                if (f.size() <= Math.max(iCountry, Math.max(iCust, iDate))) continue;
                String inv = f.get(iInv).trim(), stock = f.get(iStock).trim();
                if (inv.startsWith("C")) { cancelled++; continue; }
                double qty = parseD(f.get(iQty)), price = parseD(f.get(iPrice));
                if (!(qty > 0)) { badQty++; continue; }
                if (!(price > 0)) { badPrice++; continue; }
                // postage, fees, vouchers, manual adjustments and samples are not products
                if (NON_PRODUCT.matcher(stock).matches()) { nonProduct++; continue; }
                if (fmt == null) fmt = detectFormat(f.get(iDate).trim());
                LocalDateTime dt = LocalDateTime.parse(f.get(iDate).trim(), fmt);
                String cs = f.get(iCust).trim();
                Long cust = cs.isEmpty() ? null : (long) parseD(cs);
                String country = f.get(iCountry).trim();

                Basket b = baskets.computeIfAbsent(inv, k -> new Basket());
                if (b.invoice == null) {
                    b.invoice = inv; b.cust = cust; b.country = country; b.date = dt;
                } else if (!dt.equals(b.date)) {          // same invoice with two timestamps -> use latest
                    if (dt.isAfter(b.date)) b.date = dt;
                    invoicesWithTwoTimes++;
                }
                b.items.add(stock);
                b.value += qty * price;
                products.add(stock);
                countries.add(country);
                countryRows.merge(country, 1, Integer::sum);
                if (cust == null) noCust++;
                kept++;
                cw.println(inv + "," + stock + "," + (long) qty + "," + dt + "," + price + ","
                        + (cust == null ? "" : cust) + "," + country.replace(',', ' '));
            }
        }
        log.append("=== CLEANING LOG ===\n");
        log.append(String.format("Raw rows                      : %,d%n", raw));
        log.append(String.format("Exact duplicates removed      : %,d%n", dup));
        log.append(String.format("Cancelled invoices (C...)     : %,d%n", cancelled));
        log.append(String.format("Non-positive Quantity         : %,d%n", badQty));
        log.append(String.format("Non-positive UnitPrice        : %,d%n", badPrice));
        log.append(String.format("Fees/postage/vouchers/adjust. : %,d%n", nonProduct));
        log.append(String.format("Clean purchase lines kept     : %,d  (check: %,d)%n", kept,
                raw - dup - cancelled - badQty - badPrice - nonProduct));
        log.append(String.format("  of which without CustomerID : %,d (kept in baskets, excluded from customer features)%n", noCust));
        log.append(String.format("Invoices with 2 timestamps    : %,d (latest used)%n", invoicesWithTwoTimes));
        log.append(String.format("Clean baskets / products / countries: %,d / %,d / %d%n%n",
                baskets.size(), products.size(), countries.size()));

        // ---------- 2. group by customer ----------
        Map<Long, Cust> custs = new HashMap<>();
        for (Basket b : baskets.values())
            if (b.cust != null) custs.computeIfAbsent(b.cust, k -> new Cust()).baskets.add(b);
        for (Cust c : custs.values()) c.baskets.sort(Comparator.comparing(b -> b.date));

        // ---------- 3. customer snapshots -> ARFF ----------
        List<double[]> trainRows = snapshot(custs, cutoff, horizon);
        List<double[]> laterRows = snapshot(custs, later, horizon);
        writeClassificationArff(new File(out, "classification/repurchase_train.arff"), "repurchase_train", trainRows);
        writeClassificationArff(new File(out, "classification/repurchase_later.arff"), "repurchase_later", laterRows);
        log.append(analyse("TRAINING SNAPSHOT " + cutoff, trainRows));
        log.append(analyse("LATER SNAPSHOT " + later, laterRows));

        // ---------- 4. sequences ----------
        int nSeq = writeSequencesArff(new File(out, "sequences/customer_sequences_train.arff"),
                custs, cutoff, topItems);
        log.append(String.format("Sequence file: %d customer sequences over the %d most widely bought products%n%n",
                nSeq, topItems));

        // ---------- 5. data analysis ----------
        log.append("=== DATA ANALYSIS ===\n");
        final long keptRows = kept;
        log.append("Top countries by clean rows:\n");
        countryRows.entrySet().stream().sorted((a, b) -> b.getValue() - a.getValue()).limit(5)
                .forEach(e -> log.append(String.format("  %-18s %,9d (%.1f%%)%n", e.getKey(), e.getValue(), 100.0 * e.getValue() / keptRows)));
        Map<Integer, Integer> monthly = new TreeMap<>();
        for (Basket b : baskets.values()) monthly.merge(b.date.getYear() * 100 + b.date.getMonthValue(), 1, Integer::sum);
        log.append("Invoices per month (note the partial last month):\n");
        monthly.forEach((k, v) -> log.append(String.format("  %d-%02d  %,d%n", k / 100, k % 100, v)));

        try (PrintWriter w = new PrintWriter(new File(out, "clean/preprocessing_report.txt"), "UTF-8")) { w.print(log); }
        System.out.println(log);
        System.out.println("Written to " + out);
    }

    // ------------------------------------------------------------------ customer features
    /** One row per customer who purchased before the cutoff: 9 numeric features, UK flag, label. */
    static List<double[]> snapshot(Map<Long, Cust> custs, LocalDate cutoff, int horizon) {
        LocalDateTime cut = cutoff.atStartOfDay(), end = cut.plusDays(horizon);
        List<double[]> rows = new ArrayList<>();
        for (Cust c : custs.values()) {
            List<Basket> past = new ArrayList<>();
            boolean again = false;
            for (Basket b : c.baskets) {
                if (b.date.isBefore(cut)) past.add(b);
                else if (b.date.isBefore(end)) again = true;
            }
            if (past.isEmpty()) continue;
            Basket first = past.get(0), last = past.get(past.size() - 1);
            int freq = past.size();
            double money = 0, items = 0;
            Set<String> distinct = new HashSet<>();
            int recent = 0;
            for (Basket b : past) {
                money += b.value; items += b.items.size(); distinct.addAll(b.items);
                if (!b.date.isBefore(cut.minusDays(90))) recent++;
            }
            double recency = ChronoUnit.HOURS.between(last.date, cut) / 24.0;
            double tenure = ChronoUnit.HOURS.between(first.date, cut) / 24.0;
            double gap = freq > 1 ? ChronoUnit.HOURS.between(first.date, last.date) / 24.0 / (freq - 1) : Double.NaN;
            boolean uk = "United Kingdom".equalsIgnoreCase(last.country);
            rows.add(new double[]{recency, freq, money, tenure, recent, gap, money / freq, items / freq,
                    distinct.size(), uk ? 1 : 0, again ? 1 : 0});
        }
        return rows;
    }

    static void writeClassificationArff(File f, String name, List<double[]> rows) throws IOException {
        try (PrintWriter w = new PrintWriter(f, "UTF-8")) {
            w.println("@relation " + name);
            for (String a : FEATURES) w.println("@attribute " + a + " numeric");
            w.println("@attribute UK {no,yes}");
            w.println("@attribute repurchase {no,yes}");
            w.println("@data");
            for (double[] r : rows) {
                StringBuilder sb = new StringBuilder();
                for (int i = 0; i < FEATURES.length; i++)
                    sb.append(Double.isNaN(r[i]) ? "?" : String.format(Locale.ROOT, "%.4f", r[i])).append(',');
                sb.append(r[9] == 1 ? "yes" : "no").append(',').append(r[10] == 1 ? "yes" : "no");
                w.println(sb);
            }
        }
    }

    // ------------------------------------------------------------------ sequences for GSP
    /**
     * GSP format: one row per invoice (time-ordered inside each customer), one nominal attribute
     * per product (value present = bought, '?' = not bought), and the customer's sequence id as
     * the FIRST attribute (nominal, rows grouped by id; Weka GSP always drops attribute 0 as the id).
     */
    static int writeSequencesArff(File f, Map<Long, Cust> custs, LocalDate cutoff, int topItems) throws IOException {
        LocalDateTime cut = cutoff.atStartOfDay();
        Map<String, Integer> popularity = new HashMap<>();
        for (Cust c : custs.values()) {
            Set<String> s = new HashSet<>();
            for (Basket b : c.baskets) if (b.date.isBefore(cut)) s.addAll(b.items);
            for (String p : s) popularity.merge(p, 1, Integer::sum);
        }
        List<String> top = new ArrayList<>(popularity.keySet());
        top.sort((a, b) -> popularity.get(b) - popularity.get(a) != 0 ? popularity.get(b) - popularity.get(a) : a.compareTo(b));
        top = new ArrayList<>(top.subList(0, Math.min(topItems, top.size())));
        Collections.sort(top);
        Map<String, Integer> idx = new HashMap<>();
        for (int i = 0; i < top.size(); i++) idx.put(top.get(i), i);

        List<Long> ids = new ArrayList<>(custs.keySet());
        Collections.sort(ids);
        List<String> dataLines = new ArrayList<>();
        int seq = 0;
        for (Long id : ids) {
            List<String> mine = new ArrayList<>();
            for (Basket b : custs.get(id).baskets) {
                if (!b.date.isBefore(cut)) continue;
                String[] cells = new String[top.size()];
                Arrays.fill(cells, "?");
                boolean any = false;
                for (String it : b.items) {
                    Integer k = idx.get(it);
                    if (k != null) { cells[k] = it; any = true; }
                }
                if (any) mine.add(String.join(",", cells));
            }
            boolean hasPast = false;
            for (Basket b : custs.get(id).baskets) if (b.date.isBefore(cut)) { hasPast = true; break; }
            if (!hasPast) continue;                    // not a training customer
            // customers with no top-item purchase stay in the support base as an empty invoice
            if (mine.isEmpty()) mine.add(String.join(",", Collections.nCopies(top.size(), "?")));
            seq++;
            for (String m : mine) dataLines.add(seq + "," + m);
        }
        try (PrintWriter w = new PrintWriter(f, "UTF-8")) {
            w.println("@relation customer_sequences");
            StringBuilder idv = new StringBuilder();
            for (int i = 1; i <= seq; i++) idv.append(i).append(i < seq ? "," : "");
            w.println("@attribute seqid {" + idv + "}");
            for (String p : top) w.println("@attribute p" + p + " {" + p + "}");
            w.println("@data");
            for (String l : dataLines) w.println(l);
        }
        return seq;
    }

    // ------------------------------------------------------------------ data analysis
    static String analyse(String title, List<double[]> rows) {
        StringBuilder sb = new StringBuilder("=== " + title + " ===\n");
        int n = rows.size(), pos = 0;
        for (double[] r : rows) if (r[10] == 1) pos++;
        sb.append(String.format("Customers: %,d   repurchase=yes: %,d (%.1f%%)   baseline accuracy: %.1f%%%n",
                n, pos, 100.0 * pos / n, 100.0 * Math.max(pos, n - pos) / n));
        sb.append(String.format("%-16s %10s %10s %10s %10s %9s%n", "feature", "min", "median", "mean", "max", "skew"));
        for (int j = 0; j < FEATURES.length; j++) {
            final int jj = j;
            double[] v = rows.stream().mapToDouble(r -> r[jj]).filter(d -> !Double.isNaN(d)).sorted().toArray();
            if (v.length == 0) continue;
            double mean = Arrays.stream(v).average().orElse(0);
            double sd = Math.sqrt(Arrays.stream(v).map(d -> (d - mean) * (d - mean)).sum() / v.length);
            double skew = sd == 0 ? 0 : Arrays.stream(v).map(d -> Math.pow((d - mean) / sd, 3)).sum() / v.length;
            sb.append(String.format(Locale.ROOT, "%-16s %10.1f %10.1f %10.1f %10.1f %9.2f%n",
                    FEATURES[j], v[0], v[v.length / 2], mean, v[v.length - 1], skew));
        }
        // simple relationship check: repurchase rate by frequency band
        int[][] band = new int[3][2];
        for (double[] r : rows) {
            int b = r[1] <= 1 ? 0 : r[1] <= 3 ? 1 : 2;
            band[b][0]++;
            if (r[10] == 1) band[b][1]++;
        }
        String[] names = {"1 invoice", "2-3 invoices", "4+ invoices"};
        for (int b = 0; b < 3; b++)
            if (band[b][0] > 0)
                sb.append(String.format("  repurchase rate, %-13s: %.1f%% of %,d customers%n",
                        names[b], 100.0 * band[b][1] / band[b][0], band[b][0]));
        return sb.append('\n').toString();
    }

    // ------------------------------------------------------------------ small helpers
    static DateTimeFormatter detectFormat(String sample) {
        for (String p : DATE_PATTERNS) {
            try {
                DateTimeFormatter f = DateTimeFormatter.ofPattern(p, Locale.ROOT);
                LocalDateTime.parse(sample, f);
                return f;
            } catch (Exception ignored) { }
        }
        throw new IllegalArgumentException("Unrecognised InvoiceDate format: " + sample);
    }

    static int col(List<String> cols, String name) {
        for (int i = 0; i < cols.size(); i++) if (cols.get(i).trim().equalsIgnoreCase(name)) return i;
        throw new IllegalArgumentException("Column not found in CSV header: " + name);
    }

    static double parseD(String s) {
        try { return Double.parseDouble(s.trim()); } catch (Exception e) { return Double.NaN; }
    }

    /** RFC-4180 style CSV line splitter (handles quoted commas and doubled quotes). */
    static List<String> splitCsv(String line) {
        List<String> out = new ArrayList<>();
        StringBuilder cur = new StringBuilder();
        boolean q = false;
        for (int i = 0; i < line.length(); i++) {
            char c = line.charAt(i);
            if (q) {
                if (c == '"') {
                    if (i + 1 < line.length() && line.charAt(i + 1) == '"') { cur.append('"'); i++; }
                    else q = false;
                } else cur.append(c);
            } else if (c == '"') q = true;
            else if (c == ',') { out.add(cur.toString()); cur.setLength(0); }
            else cur.append(c);
        }
        out.add(cur.toString());
        return out;
    }
}
