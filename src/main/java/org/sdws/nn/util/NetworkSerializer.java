package org.sdws.nn.util;

import org.sdws.mathematics.*;
import org.sdws.nn.*;
import org.sdws.nn.optimizer.*;
import org.sdws.util.LossAlgorithm;

import java.io.*;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

public class NetworkSerializer implements Serializer {
    private static final Pattern FILE_PATTERN = Pattern.compile("^[a-zA-Z0-9_-]+\\.(txt|jnn)$");
    private static final Pattern LEARNING_PATTERN = Pattern.compile("^([0-9]*\\.?[0-9]+)$");
    private static final Pattern LOSS_PATTERN = Pattern.compile("^[A-Z]{3,4}Loss$");
    private static final Pattern OPTIMIZER_PATTERN = Pattern.compile("^(SGD|RMSProp|Adam):$");
    private static final Pattern LAYERS_PATTERN = Pattern.compile("^\\d+$");

    private static final Pattern ADAM_DETAILS = Pattern.compile("^([0-9]*\\.?[0-9]+),([0-9]*\\.?[0-9]+),([0-9]*\\.?[0-9]+),[0-9]+$");
    private static final Pattern RMSPROP_DETAILS = Pattern.compile("^([0-9]*\\.?[0-9]+),[0-9]+$");
    private static final Pattern SGD_DETAILS = Pattern.compile("^([0-9]*\\.?[0-9]+|NaN)$");

    private static final Pattern INPUTS_NEURONS = Pattern.compile("^\\d+,\\d+$");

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

        if (!file.exists()) throw new IllegalArgumentException("File does not exist.");

        if (!file.getName().matches(FILE_PATTERN.pattern())) {
            throw new IllegalArgumentException("Invalid file name/extension.");
        }

        try {
            BufferedReader reader = new BufferedReader(new FileReader(file));
            String line = reader.readLine().trim();

            // predictable data first
            if (!line.matches(LEARNING_PATTERN.pattern())) {
                throw new IllegalArgumentException("Improper syntax in file for neural network learning rate.");
            }
            float lr = Float.parseFloat(line);

            line = reader.readLine().trim();
            if (!line.matches(LOSS_PATTERN.pattern())) {
                throw new IllegalArgumentException("Improper syntax in file for neural network's loss algorithm.");
            }
            LossAlgorithm lossAlgo = LossAlgorithm.valueOf(line);

            line = reader.readLine().trim();
            if (!line.matches(OPTIMIZER_PATTERN.pattern())) {
                throw new IllegalArgumentException("Improper syntax in file for neural network's optimizer");
            }
            String optimizerType = line;

            line = reader.readLine().trim().replace(" ", "");
            Optimizer optimizer = getOptimizer(optimizerType, line);

            line = reader.readLine().trim();
            if (!line.matches(LAYERS_PATTERN.pattern())) {
                throw new IllegalArgumentException("Improper syntax in file for number of layers for neural network.");
            }
            int numLayers = Integer.parseInt(line);

            if (numLayers <= 0) throw new IllegalArgumentException("Number of layers for neural network cannot be <= 0.");

            // reading layers
            NetworkLayer[] layers = getLayers(numLayers, reader);
            reader.close();

            network = new NeuralNetwork(lr, optimizer, lossAlgo, layers);
            return network;
        } catch (FileNotFoundException e) {
            throw new RuntimeException("File: %s, does not exist, cannot create Neural Network".formatted(file.getName()));
        } catch (IOException e) {
            throw new RuntimeException(e);
        }
    }

    /**
     * Parses the line argument to retrieve appropriate details based on the type of optimizer that has been read.
     * @param readOptimizerType a String representing the type of optimizer that has been read so far.
     * @param currentLine the current line read, which potentially holds details specific to the optimizer type.
     * @return a parsed {@link Optimizer} object.
     * @throws IllegalArgumentException if {@code currentLine} does not contain appropriate details for
     * an {@link Optimizer} object.
     */
    private Optimizer getOptimizer(String readOptimizerType, String currentLine) throws IllegalArgumentException {
        switch (readOptimizerType) {
            case "Adam:": {
                Matcher m = ADAM_DETAILS.matcher(currentLine);
                if (m.matches()) {
                    float B1 = Float.parseFloat(m.group(1));
                    float B2 = Float.parseFloat(m.group(2));
                    float decay = Float.parseFloat(m.group(3));
                    return new Adam(B1, B2, decay);
                } else {
                    throw new IllegalArgumentException("Improper syntax in file for Adam optimizer details.");
                }
            }
            case "RMSProp:": {
                Matcher m = RMSPROP_DETAILS.matcher(currentLine);
                if (m.matches()) {
                    float decay = Float.parseFloat(m.group(1));
                    return new RMSProp(decay);
                } else {
                    throw new IllegalArgumentException("Improper syntax in file for RMSProp optimizer details.");
                }
            }
            case "SGD:": {
                Matcher m = SGD_DETAILS.matcher(currentLine);
                if (m.matches()) {
                    float momentum = Float.parseFloat(m.group(1));
                    return new SGD(momentum);
                }  else {
                    throw new IllegalArgumentException("Improper syntax in file for Stochastic Gradient Descent (SGD) optimizer details.");
                }
            }
            default: {
                throw new IllegalArgumentException("Improper syntax in file for optimizer details.");
            }
        }
    }

    /**
     * Parses the line argument to return an activation function object.
     * @param currentLine the current line read.
     * @param ithLayer the ith layer being read that calls this method to parse its corresponding activation function.
     * @return a parsed {@link Activation} object.
     * @throws IllegalArgumentException if {@code currentLine} does not contain appropriate details for
     * an {@link Activation} object.
     */
    private Activation getActivation(String currentLine, int ithLayer) throws IllegalArgumentException {
        switch (currentLine) {
            case "Sigmoid" -> {
                return new Sigmoid();
            }
            case "Softmax" -> {
                return new Softmax();
            }
            case "ReLU" -> {
                return new ReLU();
            }
            default -> {
                throw new IllegalArgumentException("Improper syntax in file for activation function for layer " + (ithLayer + 1) + ".");
            }
        }
    }

    /**
     * Parses several lines of the neural network file to return an array of layer instances
     * for neural network object creation.
     * @param numLayers an integer representing the number of layers parsed for the neural network.
     * @param reader a {@link BufferedReader} object meant for parsing the neural network file.
     * @return a parsed array of {@link NetworkLayer} instances.
     * @throws IOException if the reader is not able to access/parse the file in question.
     * @throws IllegalArgumentException if the current line that the {@code reader} parses is not
     * appropriate or is malformed to be able to construct layers from the read line's details.
     */
    private NetworkLayer[] getLayers(int numLayers, BufferedReader reader) throws IOException, IllegalArgumentException {
        NetworkLayer[] layers = new NetworkLayer[numLayers];

        for (int i = 0; i < numLayers; i++) {
            String line = reader.readLine().trim().replace(" ", "");
            if (!line.matches(INPUTS_NEURONS.pattern())) {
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
            Activation activation = getActivation(line, i);

            NetworkLayer curr = new NetworkLayer(details[0], details[1], activation);
            curr.setWeights(layerWeights);
            curr.setBiases(biases);
            layers[i] = curr;
        }

        return layers;
    }
}
