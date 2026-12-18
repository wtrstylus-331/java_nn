package org.sdws.nn.optimizer;

import org.sdws.nn.NetworkLayer;
import org.sdws.nn.NeuralNetwork;

public class RMSProp implements Optimizer {
    private int timeStep;
    private float decayRate;
    private static final float E = 10e-8f;

    public RMSProp() {
        this.decayRate = 0.9f;
        this.timeStep = 0;
    }

    public RMSProp(float rho) {
        this.decayRate = rho;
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
                    float secondVel = layers[i].get2ndWeightVelocities().get(j, k);
                    // avg of squared grads (second moment)
                    float new2ndMoment = (this.decayRate * secondVel) + ((1 - this.decayRate) * (weightGrad * weightGrad));
                    layers[i].set2ndWeightVelocity(j, k, new2ndMoment);
                    // grad descent
                    layers[i].setWeight(j, k, currWeight - ((learningRate / ((float) (Math.sqrt(new2ndMoment) + E))) * weightGrad));
                }

                float currBias = layers[i].getBiases().get(j);
                float biasGrad = layers[i].getBiasGrads().get(j);
                float secondVel = layers[i].getBias2ndVelocities().get(j);
                // avg of squared grads (second moment)
                float new2ndMoment = (this.decayRate * secondVel) + ((1 - this.decayRate) * (biasGrad * biasGrad));
                layers[i].setBias2ndVelocity(j, new2ndMoment);
                // grad descent
                layers[i].setBias(j, currBias - ((learningRate / ((float) (Math.sqrt(new2ndMoment) + E))) * biasGrad));
            }
        }
    }

    @Override
    public String toString() {
        return "RMSProp:\n%f, %d".formatted(this.decayRate, this.timeStep);
    }
}
