package org.sdws.nn.util;

import org.sdws.mathematics.*;
import org.sdws.nn.*;
import org.sdws.nn.optimizer.*;
import org.sdws.util.LossAlgorithm;

import java.io.*;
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

        Pattern lrPattern = Pattern.compile("^([0-9]*\\.?[0-9]+)$");
        Pattern lossAlgoPattern = Pattern.compile("^[A-Z]{3,4}Loss$");
        Pattern optimizerPattern = Pattern.compile("^[a-zA-Z]{3,}:$");
        try {
            BufferedReader reader = new BufferedReader(new FileReader(file));

            // predictable data first
            float lr = 0f;
            String line = reader.readLine().trim();
            if (line.matches(lrPattern.toString())) {
                lr = Float.parseFloat(line);
            } else {
                throw new IllegalArgumentException("Improper syntax in file for neural network learning rate.");
            }

            line = reader.readLine().trim();
            LossAlgorithm lossAlgo = null;
            if (line.matches(lossAlgoPattern.toString())) {
                lossAlgo = LossAlgorithm.valueOf(line);
            } else {
                throw new IllegalArgumentException("Improper syntax in file for neural network loss algorithm.");
            }

            line = reader.readLine().trim();
            Optimizer optimizer = null; String optType = "";
            if (line.matches(optimizerPattern.toString())) {
                optType = line;
            } else {
                throw new IllegalArgumentException("Improper syntax in file for neural network's optimizer");
            }

            line = reader.readLine().trim().replace(" ", "");
            switch (optType) {
                case "Adam:": {
                    Pattern p = Pattern.compile("^([0-9]*\\.?[0-9]+),([0-9]*\\.?[0-9]+),([0-9]*\\.?[0-9]+),[0-9]+$");
                    Matcher m = p.matcher(line);
                    if (m.matches()) {
                        float B1 = Float.parseFloat(m.group(1));
                        float B2 = Float.parseFloat(m.group(2));
                        float decay = Float.parseFloat(m.group(3));
                        optimizer = new Adam(B1, B2, decay);
                    } else {
                        throw new IllegalArgumentException("Improper syntax in file for Adam optimizer details.");
                    }
                    break;
                }
                case "RMSProp:": {
                    Pattern p = Pattern.compile("^([0-9]*\\.?[0-9]+),[0-9]+$");
                    Matcher m = p.matcher(line);
                    if (m.matches()) {
                        float decay = Float.parseFloat(m.group(1));
                        optimizer = new RMSProp(decay);
                    } else {
                        throw new IllegalArgumentException("Improper syntax in file for RMSProp optimizer details.");
                    }
                    break;
                }
                default: {
                    Pattern p = Pattern.compile("^([0-9]*\\.?[0-9]+|NaN)$");
                    Matcher m = p.matcher(line);
                    if (m.matches()) {
                        float momentum = Float.parseFloat(m.group(1));
                        optimizer = new SGD(momentum);
                    }  else {
                        throw new IllegalArgumentException("Improper syntax in file for optimizer details.");
                    }
                    break;
                }
            }

            line = reader.readLine().trim();
            int numLayers = 0;
            if (line.matches("^\\d$")) {
                numLayers = Integer.parseInt(line);
            } else {
                throw new IllegalArgumentException("Improper syntax in file for number of layers for neural network.");
            }

            if (numLayers <= 0) {
                throw new IllegalArgumentException("Number of layers for neural network cannot be <= 0.");
            }

            // reading layers
            NetworkLayer[] layers = new NetworkLayer[numLayers];
            for (int i = 0; i < numLayers; i++) {
                line = reader.readLine().trim().replace(" ", "");
                if (!line.matches("^\\d,\\d$")) {
                    throw new IllegalArgumentException("Improper syntax in file for #inputs, #neurons for layer " + (i + 1) + ".");
                }
                // 0th index is inputs, 1st index is # neurons
                int[] details = new int[]{Integer.parseInt(line.split(",")[0]), Integer.parseInt(line.split(",")[1])};

                if (details[0] <= 0 ||  details[1] <= 0) {
                    throw new IllegalArgumentException("Number of inputs/neurons for layer " + (i + 1) + " cannot be <= 0.");
                }

                NArray layerWeights = NArray.CreateZeros(details[1], details[0]);
                for (int r = 0; r < layerWeights.shape[0]; r++) {
                    line = reader.readLine().trim().replace(" ", "");
                    String[] values = line.split(",");

                    if (values.length != layerWeights.shape[1]) {
                        throw new IllegalArgumentException("Incorrect number of weights for layer " + (i + 1) + ".");
                    }

                    for (int c = 0; c < layerWeights.shape[1]; c++) {
                        layerWeights.set(r, c, Float.parseFloat(values[c]));
                    }

                }

                line = reader.readLine().trim().replace(" ", "");
                String[] biasValues = line.split(",");
                NArray biases = NArray.CreateZeros(details[1]);

                if (biasValues.length != biases.shape[1]) {
                    throw new IllegalArgumentException("Incorrect number of biases for layer " + (i + 1) + ".");
                }

                for (int j = 0; j < biasValues.length; j++) {
                    biases.set(j, Float.parseFloat(biasValues[j]));
                }

                line = reader.readLine().trim().replace(" ", "");
                Activation activation;
                switch (line) {
                    case "Sigmoid" -> {
                        activation = new Sigmoid();
                    }
                    case "Softmax" -> {
                        activation = new Softmax();
                    }
                    case "ReLU" -> {
                        activation = new ReLU();
                    }
                    default -> {
                        throw new IllegalArgumentException("Improper syntax in file for activation function for layer " + (i + 1) + ".");
                    }
                }

                NetworkLayer curr = new NetworkLayer(details[0], details[1], activation);
                curr.setWeights(layerWeights);
                curr.setBiases(biases);
                layers[i] = curr;
            }
            reader.close();

            network = new NeuralNetwork(lr, optimizer, lossAlgo, layers);
            return network;
        } catch (FileNotFoundException e) {
            throw new RuntimeException("File: %s, does not exist, cannot create Neural Network".formatted(file.getName()));
        } catch (IOException e) {
            throw new RuntimeException(e);
        }
    }
}
