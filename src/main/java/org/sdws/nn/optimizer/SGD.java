package org.sdws.nn.optimizer;

import org.sdws.nn.NetworkLayer;
import org.sdws.nn.NeuralNetwork;

public class SGD implements Optimizer {
    @Override
    public void optimize(NeuralNetwork network) {
        NetworkLayer[] layers = network.getLayers();
        
        for (int i = 0; i < layers.length; i++) {
            int neurons = layers[i].getNeurons();

            for (int j = 0; j < neurons; j++) {
                int weightsLen = layers[i].getWeights().getMatrixArray()[j].length;

                for (int k = 0; k < weightsLen; k++) {
                    float currWeight = layers[i].getWeights().get(j, k);
                    float weightGrad = layers[i].getWeightGrads().get(j, k);
                    // grad descent
                    layers[i].setWeight(j, k, currWeight - (network.learningRate() * weightGrad));
                }

                float currBias = layers[i].getBiases().get(j);
                float biasGrad = layers[i].getBiasGrads().get(j);
                // grad descent
                layers[i].setBias(j, currBias - (network.learningRate() * biasGrad));
            }
        }
    }
}
