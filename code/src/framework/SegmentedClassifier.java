package framework;

import weka.classifiers.AbstractClassifier;
import weka.classifiers.Classifier;
import weka.classifiers.rules.ZeroR;
import weka.clusterers.Clusterer;
import weka.clusterers.FilteredClusterer;
import weka.clusterers.SimpleKMeans;
import weka.core.Instance;
import weka.core.Instances;
import weka.filters.unsupervised.attribute.Remove;

/**
 * "Cluster-then-classify" (Step 3): K-means groups the customers on their RFM attributes and
 * one copy of the base classifier is trained per segment. Segments that are too small or contain
 * a single class fall back to ZeroR. The clusterer is built on the training data only.
 */
public class SegmentedClassifier extends AbstractClassifier {

    private static final long serialVersionUID = 1L;

    private final Classifier base;
    private final int k;
    private final String clusterAttributes;
    private Clusterer clusterer;
    private Classifier[] models;

    /** @param clusterAttributes 1-based attribute range used for clustering, e.g. "1-3" */
    public SegmentedClassifier(Classifier base, int k, String clusterAttributes) {
        this.base = base;
        this.k = k;
        this.clusterAttributes = clusterAttributes;
    }

    @Override
    public void buildClassifier(Instances data) throws Exception {
        Remove keep = new Remove();
        keep.setAttributeIndices(clusterAttributes);
        keep.setInvertSelection(true);
        SimpleKMeans km = new SimpleKMeans();
        km.setNumClusters(k);
        km.setSeed(1);
        FilteredClusterer fc = new FilteredClusterer();
        fc.setFilter(keep);
        fc.setClusterer(km);
        fc.buildClusterer(data);
        clusterer = fc;

        int n = fc.numberOfClusters();
        Instances[] parts = new Instances[n];
        for (int c = 0; c < n; c++) parts[c] = new Instances(data, 0);
        for (Instance inst : data) parts[fc.clusterInstance(inst)].add(inst);

        models = new Classifier[n];
        for (int c = 0; c < n; c++) {
            Instances p = parts[c];
            boolean twoClasses = p.numInstances() >= 10 && p.attributeStats(p.classIndex()).nominalCounts != null
                    && countNonZero(p.attributeStats(p.classIndex()).nominalCounts) > 1;
            models[c] = twoClasses ? AbstractClassifier.makeCopy(base) : new ZeroR();
            models[c].buildClassifier(p.numInstances() > 0 ? p : data);
        }
    }

    private static int countNonZero(int[] a) {
        int n = 0;
        for (int v : a) if (v > 0) n++;
        return n;
    }

    @Override
    public double[] distributionForInstance(Instance inst) throws Exception {
        return models[clusterer.clusterInstance(inst)].distributionForInstance(inst);
    }

    @Override
    public String toString() {
        return models == null ? "SegmentedClassifier (not built)"
                : "SegmentedClassifier: K-means K=" + k + " on attributes " + clusterAttributes
                + ", one " + base.getClass().getSimpleName() + " per segment";
    }
}
