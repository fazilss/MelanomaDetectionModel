package org.tensorflow.lite.examples.classification.tflite;

import android.app.Activity;
import java.io.IOException;
import org.tensorflow.lite.examples.classification.tflite.Classifier.Device;
import org.tensorflow.lite.support.common.TensorOperator;
import org.tensorflow.lite.support.common.ops.NormalizeOp;

/** This TensorFlow Lite classifier works with the InceptionV3 model. */
public class ClassifierInceptionV3 extends Classifier {

    /** InceptionV3 requires different normalization compared to MobileNet. */
    private static final float IMAGE_MEAN = 127.5f;
    private static final float IMAGE_STD = 127.5f;

    private static final float PROBABILITY_MEAN = 0.0f;
    private static final float PROBABILITY_STD = 1.0f;

    /**
     * Initializes a {@code ClassifierInceptionV3}.
     *
     * @param activity
     */
    public ClassifierInceptionV3(Activity activity, Device device, int numThreads) throws IOException {
        super(activity, device, numThreads);  // Calls the parent constructor correctly
    }

    @Override
    protected String getModelPath() {
        return "model.tflite";  // Ensure model.tflite is in assets/
    }

    @Override
    protected String getLabelPath() {
        return "labels.txt";  // Ensure labels.txt is in assets/
    }

    @Override
    protected TensorOperator getPreprocessNormalizeOp() {
        return new NormalizeOp(IMAGE_MEAN, IMAGE_STD);  // ✅ Use InceptionV3 normalization
    }

    @Override
    protected TensorOperator getPostprocessNormalizeOp() {
        return new NormalizeOp(PROBABILITY_MEAN, PROBABILITY_STD);
    }
}
