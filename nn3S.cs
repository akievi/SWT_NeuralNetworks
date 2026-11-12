#nullable disable
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace NeuralNetworks_1
{
    class nn3S
    {
        double[,] wih, who;
        int inodes, hnodes, onodes;
        double[] hidden_inputs;
        double[] hidden_outputs;
        double[] final_inputs;
        double[] final_outputs;
        double[] output_errors;
        double[] hidden_errors;
        double learningRate;
        Random random = new Random();
        nnMath nnMathO = new nnMath();

        public double[,] WIH { get { return wih; } set { wih = value; } }
        public double[,] WHO { get { return who; } set { who = value; } }
        public double[] Hidden_inputs { get { return hidden_inputs; } }
        public double[] Hidden_outputs { get { return hidden_outputs; } }
        public double[] Final_inputs { get { return final_inputs; } }
        public double[] Final_outputs { get { return final_outputs; } }
        public double[] Output_errors { get { return output_errors; } }
        public double[] Hidden_errors { get { return hidden_errors; } }
        
        public nn3S(int inodes, int hnodes, int onodes, double learningRate)
        {
            this.inodes = inodes;
            this.hnodes = hnodes;
            this.onodes = onodes;
            this.learningRate = learningRate;

            createWeightMatrizes();
        }

        private void createWeightMatrizes()
        {
            wih = new double[inodes, hnodes];
            who = new double[hnodes, onodes];

            for (int i = 0; i < inodes; i++)
            {
                for (int j = 0; j < hnodes; j++)
                {
                    wih[i, j] = random.NextDouble() * 2 - 1; // Random weight between -1 and 1
                }
            }

            for (int i = 0; i < hnodes; i++)
            {
                for (int j = 0; j < onodes; j++)
                {
                    who[i, j] = random.NextDouble() * 2 - 1; // Random weight between -1 and 1
                }
            }
        }

        public void queryNN(double[] inputs)
        {
            hidden_inputs = nnMathO.matrixMult(wih, inputs);
            hidden_outputs = nnMathO.activationFunction(hidden_inputs);

            final_inputs = nnMathO.matrixMult(who, hidden_outputs);
            final_outputs = nnMathO.activationFunction(final_inputs);
        }

        public void train(double[] inputs, double[] targets)
        {
            // error calculation
            queryNN(inputs);
            output_errors = new double[targets.Length];

            for (int i = 0; i < targets.Length; i++)
            {
                output_errors[i] = targets[i] - final_outputs[i];
            }
            hidden_errors = nnMathO.matrixMult(nnMathO.transpose(who), output_errors);

            updateWeights(inputs);
        }

        public void updateWeights(double[] inputs)
        {
            // weight correction for hidden- to output-layer
            double[] oneMinusFinalOutputs = new double[final_outputs.Length];
            for (int i = 0; i < final_outputs.Length; i++)
            {
                oneMinusFinalOutputs[i] = 1.0 - final_outputs[i];
            }
            double[] deltaOutput = nnMathO.vectorMult(output_errors, nnMathO.vectorMult(final_outputs, oneMinusFinalOutputs));

            double[,] deltaWHO = nnMathO.fullMatrixMult(hidden_outputs, deltaOutput);
            deltaWHO = nnMathO.matrixScale(deltaWHO, learningRate);
            WHO = nnMathO.matrixSum(who, deltaWHO);

            // weight correction for input- to hidden-layer
            double[] oneMinusHiddenOutputs = new double[hidden_outputs.Length];
            for (int i = 0; i < hidden_outputs.Length; i++)
            {
                oneMinusHiddenOutputs[i] = 1.0 - hidden_outputs[i];
            }
            double[] deltaHidden = nnMathO.vectorMult(hidden_errors, nnMathO.vectorMult(hidden_outputs, oneMinusHiddenOutputs));

            double[,] deltaWIH = nnMathO.fullMatrixMult(inputs, deltaHidden);
            deltaWIH = nnMathO.matrixScale(deltaWIH, learningRate);
            WIH = nnMathO.matrixSum(wih, deltaWIH);
        }

        private static double[] flatten(double[,] m)
        {
            int width = m.GetLength(0);
            int height = m.GetLength(1);
            double[] flat = new double[width * height];
            for (int row = 0; row < height; row++)
                for (int col = 0; col < width; col++)
                    flat[row * width + col] = m[col, row];
            return flat;
        }
    }
}

