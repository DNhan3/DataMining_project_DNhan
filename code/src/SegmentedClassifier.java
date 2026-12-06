import weka.classifiers.AbstractClassifier;
import weka.classifiers.Classifier;
import weka.core.Attribute;
import weka.core.Instance;
import weka.core.Instances;

/**
 * Cluster-then-classify: one copy of the base classifier per value of a nominal routing attribute (here the K-means
 * segment). A segment with too few instances, or only one class, uses a model built on all data instead; an
 * instance with a missing segment value at prediction time uses that model, or the largest segment's model.
 *
 * Each segment model sees the full instance, so whether the base classifier also uses the routing attribute is
 * decided by the base (e.g. a FilteredClassifier that keeps only the RFM features).
 */
public class SegmentedClassifier extends AbstractClassifier {
    private static final long serialVersionUID = 1L;

    private final Classifier base;
    private final String routingAttribute;
    private final int minimumInstances;
    private Classifier[] segmentModels;
    private Classifier fallback;
    private int routingIndex = -1;
    private String[] segmentNames;

    public SegmentedClassifier(Classifier base, String routingAttribute, int minimumInstances) {
        this.base = base;
        this.routingAttribute = routingAttribute;
        this.minimumInstances = minimumInstances;
    }

    @Override
    public void buildClassifier(Instances data) throws Exception {
        Attribute route = data.attribute(routingAttribute);
        if (route == null || !route.isNominal()) throw new IllegalArgumentException("Routing attribute " + routingAttribute + " must exist and be nominal.");
        routingIndex = route.index();
        segmentNames = new String[route.numValues()];
        for (int value = 0; value < route.numValues(); value++) segmentNames[value] = route.value(value);
        segmentModels = new Classifier[route.numValues()];
        int largest = -1, largestSize = -1;
        boolean needFallback = false;
        for (int value = 0; value < route.numValues(); value++) {
            Instances part = new Instances(data, 0);
            for (Instance instance : data) if (!instance.isMissing(routingIndex) && (int) instance.value(routingIndex) == value) part.add(instance);
            boolean bothClasses = part.attributeStats(part.classIndex()).distinctCount > 1;
            if (part.numInstances() >= minimumInstances && bothClasses) {
                segmentModels[value] = AbstractClassifier.makeCopy(base);
                segmentModels[value].buildClassifier(part);
                if (part.numInstances() > largestSize) { largest = value; largestSize = part.numInstances(); }
            } else needFallback = true;
        }
        for (Instance instance : data) if (instance.isMissing(routingIndex)) { needFallback = true; break; }
        // The all-data model is built only when some segment cannot have its own, so it does not inflate build time.
        if (needFallback || largest < 0) {
            fallback = AbstractClassifier.makeCopy(base);
            fallback.buildClassifier(data);
        } else fallback = segmentModels[largest];  // only reached for a missing segment value at prediction time
    }

    private Classifier modelFor(Instance instance) {
        if (instance.isMissing(routingIndex)) return fallback;
        Classifier model = segmentModels[(int) instance.value(routingIndex)];
        return model == null ? fallback : model;
    }

    @Override
    public double[] distributionForInstance(Instance instance) throws Exception {
        return modelFor(instance).distributionForInstance(instance);
    }

    @Override
    public String toString() {
        if (segmentModels == null) return "SegmentedClassifier: not built";
        StringBuilder text = new StringBuilder("SegmentedClassifier on " + routingAttribute + "\n");
        for (int i = 0; i < segmentModels.length; i++)
            text.append("\n=== ").append(routingAttribute).append(" = ").append(segmentNames[i]).append(segmentModels[i] == null ? ": uses the fallback model ===\n" : " ===\n")
                .append(segmentModels[i] == null ? "" : segmentModels[i].toString()).append('\n');
        return text.toString();
    }
}
