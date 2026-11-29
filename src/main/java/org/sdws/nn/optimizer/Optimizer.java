package org.sdws.nn.optimizer;

import org.sdws.nn.NeuralNetwork;

public interface Optimizer {
    void optimize(NeuralNetwork neuralNetwork);
}
