package org.sdws.nn.optimizer;

import org.sdws.nn.NetworkLayer;
import org.sdws.nn.NeuralNetwork;

public class Adam implements Optimizer {
    private int timeStep;
    private float B1, B2, weightDecay;
    private static final float E = 10e-8f;

    public Adam() {
        this.B1 = 0.9f;
        this.B2 = 0.999f;
        this.weightDecay = 0f;
        this.timeStep = 0;
    }

    public Adam(float B1, float B2) {
        if (B1 < 0 || B1 >= 1 ||  B2 < 0 || B2 >= 1) {
            throw new IllegalArgumentException("B1 and B2 must be defined such that B1, B2 ∈ [0,1).");
        }

        this.B1 = B1;
        this.B2 = B2;
        this.weightDecay = 0f;
        this.timeStep = 0;
    }

    public Adam(float B1, float B2, float weightDecay) {
        if (B1 < 0 || B1 >= 1 ||  B2 < 0 || B2 >= 1) {
            throw new IllegalArgumentException("B1 and B2 must be defined such that B1, B2 ∈ [0,1).");
        }

        this.B1 = B1;
        this.B2 = B2;
        this.weightDecay = weightDecay;
        this.timeStep = 0;
    }

    public Adam(float weightDecay) {
        this.B1 = 0.9f;
        this.B2 = 0.999f;
        this.weightDecay = weightDecay;
        this.timeStep = 0;
    }

    @Override
    public void optimize(NeuralNetwork network) {
        this.timeStep += 1;
        NetworkLayer[] layers = network.getLayers();
        float learningRate = network.learningRate();

        for (int i = 0; i < layers.length; i++) {
            int neurons = layers[i].getNeurons();

            for (int j = 0; j < neurons; j++) {
                int weightsLen = layers[i].getWeights().getMatrixArray()[j].length;

                for (int k = 0; k < weightsLen; k++) {
                    float currWeight = layers[i].getWeights().get(j, k);
                    float weightGrad = layers[i].getWeightGrads().get(j, k);
                    float firstVel = layers[i].getWeightVelocities().get(j, k);
                    float secondVel = layers[i].get2ndWeightVelocities().get(j, k);

                    // first moment
                    float new1stMoment = (this.B1 * firstVel) + ((1 - this.B1) * weightGrad);
                    layers[i].setWeightVelocity(j, k, new1stMoment);
                    // second moment
                    float new2ndMoment = (this.B2 * secondVel) + ((1 - this.B2) * (weightGrad * weightGrad));
                    layers[i].set2ndWeightVelocity(j, k, new2ndMoment);

                    // bias corrections
                    float correct1stMoment = new1stMoment / (1 - (float) Math.pow(this.B1, this.timeStep));
                    float correct2ndMoment = new2ndMoment / (1 - (float) Math.pow(this.B2, this.timeStep));

                    float adamCalculation = learningRate * (correct1stMoment / (float) (Math.sqrt(correct2ndMoment) + E));
                    float decayCalculation = this.weightDecay * currWeight * learningRate;

                    // grad descent
                    layers[i].setWeight(j, k, currWeight - adamCalculation - decayCalculation);
                }

                float currBias = layers[i].getBiases().get(j);
                float biasGrad = layers[i].getBiasGrads().get(j);
                float firstVel = layers[i].getBiasVelocities().get(j);
                float secondVel = layers[i].getBias2ndVelocities().get(j);

                // first moment
                float new1stMoment = (this.B1 * firstVel) + ((1 - this.B1) * biasGrad);
                layers[i].setBiasVelocity(j, new1stMoment);
                // second moment
                float new2ndMoment = (this.B2 * secondVel) + ((1 - this.B2) * (biasGrad * biasGrad));
                layers[i].setBias2ndVelocity(j, new2ndMoment);

                // bias corrections
                float correct1stMoment = new1stMoment / (1 - (float) Math.pow(this.B1, this.timeStep));
                float correct2ndMoment = new2ndMoment / (1 - (float) Math.pow(this.B2, this.timeStep));

                float adamCalculation = learningRate * (correct1stMoment / (float) (Math.sqrt(correct2ndMoment) + E));
                float decayCalculation = this.weightDecay * currBias * learningRate;

                // grad descent
                layers[i].setBias(j, currBias - adamCalculation - decayCalculation);
            }
        }
    }
}
