package org.sdws.nn.util;

import org.sdws.nn.NeuralNetwork;

import java.io.File;

public interface Serializer {
    void saveToFile(NeuralNetwork network, String fileName);
    NeuralNetwork loadFromFile(File fileName);
}
