package org.sdws.nn.util;

import org.sdws.nn.NetworkLayer;
import org.sdws.nn.NeuralNetwork;

import java.io.BufferedWriter;
import java.io.File;
import java.io.FileWriter;
import java.io.IOException;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

public class NetworkSerializer implements Serializer {
    @Override
    public void saveToFile(NeuralNetwork network, String fileName) {
        //NetworkLayer[] layers = network.getLayers();
        Pattern p = Pattern.compile("^([a-zA-Z0-9_]+)\\.[a-zA-Z0-9_]{3,}$");
        Matcher matcher = p.matcher(fileName);
        File file = new File(matcher.matches() ? matcher.group(1) + ".jnn" : "networkOutput.jnn");

        try {
            NetworkLayer[] layers = network.getLayers();
            BufferedWriter writer = new BufferedWriter(new FileWriter(file));

            writer.write("%f\n%s\n".formatted(network.learningRate(), network.lossAlgorithm()));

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
