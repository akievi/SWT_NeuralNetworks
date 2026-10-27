using System;
using System.Collections.Generic;
using System.Linq;
using System.Net.Security;
using System.Numerics;
using System.Text;
using System.Threading.Tasks;

namespace NeuralNetworks_1
{
    class nnMath
    {
        public double[] matrixMult(double[,] weightMat, double[] inputMat)
        {
            int rows = weightMat.GetLength(1);
            int cols = weightMat.GetLength(0);
            double[] output = new double[rows];
            for (int i = 0; i < rows; i++)
            {
                for (int j = 0; j < cols; j++)
                {
                    output[i] += weightMat[j, i] * inputMat[j];
                }
            }
            return output;
        }

        public double[] activationFunction(double[] matrixMultResult)
        {
            double[] output = new double[matrixMultResult.Length];
            for (int i = 0; i < matrixMultResult.Length; i++)
            {
                output[i] = 1.0 / (1.0 + Math.Exp(-matrixMultResult[i]));
            }
            return output;
        }
    }
}