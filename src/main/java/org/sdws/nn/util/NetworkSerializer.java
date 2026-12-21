package org.sdws.nn.util;

import org.sdws.nn.NetworkLayer;
import org.sdws.nn.NeuralNetwork;
import org.sdws.nn.optimizer.Adam;
import org.sdws.nn.optimizer.Optimizer;
import org.sdws.nn.optimizer.RMSProp;
import org.sdws.nn.optimizer.SGD;
import org.sdws.util.LossAlgorithm;

import java.io.*;
import java.text.DecimalFormat;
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
                writer.write(layers[i].getActivation().toString()); writer.newLine();
            }

            writer.close();
        } catch (IOException e) {
            throw new RuntimeException(e);
        }
    }

    @Override
    public NeuralNetwork loadFromFile(File file) {
        NeuralNetwork network = null;

        Pattern lrPattern = Pattern.compile("^([0-9]+\\.?[0-9]+)$");
        Pattern lossAlgoPattern = Pattern.compile("^[a-zA-Z]+$");
        Pattern optimizerPattern = Pattern.compile("^[a-zA-Z]{3,}:$");
        try {
            BufferedReader reader = new BufferedReader(new FileReader(file));

            // predictable data first
            float lr = 0f;
            String line = reader.readLine().trim();
            if (line.matches(lrPattern.toString())) {
                lr = Float.parseFloat(line);
            }

            line = reader.readLine().trim();
            LossAlgorithm lossAlgo = null;
            if (line.matches(lossAlgoPattern.toString())) {
                lossAlgo = LossAlgorithm.valueOf(line);
            }

            line = reader.readLine().trim();
            Optimizer optimizer = null; String optType = "";
            if (line.matches(optimizerPattern.toString())) {
                optType = line;
            }
            line = reader.readLine().trim().replace(" ", "");

            switch (optType) {
                case "Adam:" -> {
                    Pattern p = Pattern.compile("^([0-9]+\\.[0-9]+),([0-9]+\\.[0-9]+),([0-9]+\\.[0-9]+),[0-9]+$");
                    Matcher m = p.matcher(line);
                    if (m.matches()) {
                        float B1 = Float.parseFloat(m.group(1));
                        float B2 = Float.parseFloat(m.group(2));
                        float decay = Float.parseFloat(m.group(3));
                        optimizer = new Adam(B1, B2, decay);
                    }
                }
                case "RMSProp:" -> {
                    Pattern p = Pattern.compile("^([0-9]+\\.[0-9]+),[0-9]+$");
                    Matcher m = p.matcher(line);
                    if (m.matches()) {
                        float decay = Float.parseFloat(m.group(1));
                        optimizer = new RMSProp(decay);
                    }
                }
                case "SGD:" -> {
                    Pattern p = Pattern.compile("^([0-9]+\\.[0-9]+|NaN|[0-9]+)$");
                    Matcher m = p.matcher(line);
                    if (m.matches()) {
                        float momentum = Float.parseFloat(m.group(1));
                        optimizer = new SGD(momentum);
                    }
                }
                default -> {
                    optimizer = new SGD();
                }
            }

            line = reader.readLine().trim();
            int numLayers = 0;
            if (line.matches("\\d")) {
                numLayers = Integer.parseInt(line);
            }

            // reading layers
            NetworkLayer[] layers = new NetworkLayer[numLayers];
            for (int i = 0; i < numLayers; i++) {
                line = reader.readLine().trim();
                
            }

            network = new NeuralNetwork(lr, optimizer, lossAlgo, layers);
            return network;
        } catch (FileNotFoundException e) {
            throw new RuntimeException("File: %s, does not exist, cannot create Neural Network".formatted(file.getName()));
        } catch (IOException e) {
            throw new RuntimeException(e);
        }
    }
}
