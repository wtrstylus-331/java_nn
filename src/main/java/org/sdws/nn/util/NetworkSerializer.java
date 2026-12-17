package org.sdws.nn.util;

import org.sdws.nn.NetworkLayer;
import org.sdws.nn.NeuralNetwork;

import java.io.*;
import java.util.Arrays;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

public class NetworkSerializer implements Serializer {
    @Override
    public void saveToFile(NeuralNetwork network, String fileName) {
        Pattern p = Pattern.compile("^([a-zA-Z0-9_]+)\\.[a-zA-Z0-9_]{3,}$");
        Matcher matcher = p.matcher(fileName);
        File file = new File(matcher.matches() ? matcher.group(1) + ".jnn" : "networkOutput.jnn");

        try {
            NetworkLayer[] layers = network.getLayers();
            BufferedWriter writer = new BufferedWriter(new FileWriter(file));

            // learning rate & loss algo, optimizer data, and layer count
            writer.write(String.format("%f\n%s\n", network.learningRate(), network.lossAlgorithm()));
            writer.write(network.getOptimizer().toString()); writer.newLine();
            writer.write(String.valueOf(layers.length)); writer.newLine();

            for (int i = 0; i < layers.length; i++) {
                // write inputs, neurons
                int inputs = layers[i].getNumberOfInputs();
                int neurons = layers[i].getNeurons();
                writer.write("%d, %d".formatted(inputs, neurons)); writer.newLine();

                // write weights for each neuron per row
                writer.write(layers[i].getWeights().toString()
                        .replace("[", "")
                        .replace("], ", "\n")
                        .replace("]", "")
                ); writer.newLine();
                writer.write(layers[i].getBiases().toString()
                        .replace("[", "")
                        .replace("]", "")
                ); writer.newLine();
            }

            writer.close();
        } catch (IOException e) {
            throw new RuntimeException(e);
        }
    }

    @Override
    public NeuralNetwork loadFromFile(File fileName) {
        return null;
    }
}
