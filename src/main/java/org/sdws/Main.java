package org.sdws;

import org.sdws.mathematics.*;
import org.sdws.nn.NetworkLayer;
import org.sdws.nn.NeuralNetwork;
import org.sdws.nn.optimizer.*;
import org.sdws.nn.util.NetworkSerializer;
import org.sdws.util.LossAlgorithm;
import org.sdws.visualizer.NeuralVisualizer;

import java.io.File;

public class Main {
    public static void main(String[] args) {
        NetworkLayer first = new NetworkLayer(3,6, new ReLU());
        NetworkLayer second = new NetworkLayer(6,4, new ReLU());
        NetworkLayer softmax = new NetworkLayer(4, 4, new Softmax());
        NeuralNetwork network = new NeuralNetwork(
                0.01f,
                new Adam(0.001f),
                LossAlgorithm.CCELoss,
                first, second, softmax
        );

        NArray data = NArray.FromRows(
                new float[]{-0.8228878f, 0.17324293f, -0.06841123f},
                new float[]{-0.9486228f, -0.84785914f, -0.84727573f},
                new float[]{0.633168f, -0.75513864f, 0.1217463f},
                new float[]{0.2956028f, 0.23604989f, 0.9242351f}
        );
        NArray batchOutput = NArray.FromRows(
                new float[]{1f, 0f, 0f, 0f},
                new float[]{0f, 1f, 0f, 0f},
                new float[]{0f, 0f, 1f, 0f},
                new float[]{0f, 0f, 0f, 1f}
        );

        NetworkSerializer serializer = new NetworkSerializer();
//        serializer.saveToFile(network, "test");
//        network.train(data, batchOutput, 30000, 4);

        NeuralNetwork test = serializer.loadFromFile(new File("networkOutput.jnn"));
        test.train(data, batchOutput, 10000, 4);

        //NeuralVisualizer.run(network);
    }
}
