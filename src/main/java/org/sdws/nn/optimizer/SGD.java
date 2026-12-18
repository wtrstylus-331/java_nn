package org.sdws.nn.optimizer;

import org.sdws.nn.NetworkLayer;
import org.sdws.nn.NeuralNetwork;

public class SGD implements Optimizer {
    private float momentum;

    public SGD() {
        this.momentum = Float.NaN;
    }
    public SGD(float B) {
        this.momentum = B;
    }

    public float getMomentum() {
        return momentum;
    }

    @Override
    public void optimize(NeuralNetwork network) {
        if (Float.isNaN(momentum) || this.momentum == 0f) {
            this.stochasticDescent(network);
        } else {
            this.momentumDescent(network);
        }
    }

    private void stochasticDescent(NeuralNetwork network) {
        NetworkLayer[] layers = network.getLayers();
        float learningRate = network.learningRate();

        for (int i = 0; i < layers.length; i++) {
            int neurons = layers[i].getNeurons();

            for (int j = 0; j < neurons; j++) {
                int weightsLen = layers[i].getWeights().getMatrixArray()[j].length;

                for (int k = 0; k < weightsLen; k++) {
                    float currWeight = layers[i].getWeights().get(j, k);
                    float weightGrad = layers[i].getWeightGrads().get(j, k);
                    // grad descent
                    layers[i].setWeight(j, k, currWeight - (learningRate * weightGrad));
                }

                float currBias = layers[i].getBiases().get(j);
                float biasGrad = layers[i].getBiasGrads().get(j);
                // grad descent
                layers[i].setBias(j, currBias - (learningRate * biasGrad));
            }
        }
    }

    private void momentumDescent(NeuralNetwork network) {
        NetworkLayer[] layers = network.getLayers();
        float learningRate = network.learningRate();

        for (int i = 0; i < layers.length; i++) {
            int neurons = layers[i].getNeurons();

            for (int j = 0; j < neurons; j++) {
                int weightsLen = layers[i].getWeights().getMatrixArray()[j].length;

                for (int k = 0; k < weightsLen; k++) {
                    float currWeight = layers[i].getWeights().get(j, k);
                    float weightGrad = layers[i].getWeightGrads().get(j, k);
                    float weightVelocity = layers[i].getWeightVelocities().get(j, k);
                    // momentum
                    float newWeightVelocity = (this.momentum * weightVelocity) + ((1 - this.momentum) * weightGrad);
                    layers[i].setWeightVelocity(j, k, newWeightVelocity);
                    // grad descent
                    layers[i].setWeight(j, k, currWeight - (learningRate * newWeightVelocity));
                }

                float currBias = layers[i].getBiases().get(j);
                float biasGrad = layers[i].getBiasGrads().get(j);
                float weightVelocity = layers[i].getBiasVelocities().get(j);
                // momentum
                float newWeightVelocity = (this.momentum * weightVelocity) + ((1 - this.momentum) * biasGrad);
                layers[i].setBiasVelocity(j, newWeightVelocity);
                // grad descent
                layers[i].setBias(j, currBias - (learningRate * newWeightVelocity));
            }
        }
    }

    @Override
    public String toString() {
        return "SGD:\n%f".formatted(this.momentum);
    }
}
