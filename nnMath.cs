using System;
using System.Collections.Generic;
using System.Linq;
using System.Net.Security;
using System.Numerics;
using System.Text;
using System.Threading.Tasks;
using System.Xml;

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

        public double[,] fullMatrixMult(double[] vec1, double[] vec2)
        {
            double[,] output = new double[vec1.Length, vec2.Length];
            for (int i = 0; i < vec1.Length; i++)
            {
                for (int j = 0; j < vec2.Length; j++)
                {
                    output[i, j] = vec1[i] * vec2[j];
                }
            }
            return output;
        }

        public double[,] transpose(double[,] inputMat)
        {
            double[,] output = new double[inputMat.GetLength(1), inputMat.GetLength(0)];
            for (int i = 0; i < inputMat.GetLength(1); i++)
            {
                for (int j = 0; j < inputMat.GetLength(0); j++)
                {
                    output[i, j] = inputMat[j, i];
                }
            }
            return output;
        }

        public double[] vectorMult(double[] vec1, double[] vec2)
        {
            double[] output = new double[vec1.Length];
            for (int i = 0; i < vec1.Length; i++)
            {
                output[i] = vec1[i] * vec2[i];
            }
            return output;
        }

        public double[,] matrixSum(double[,] mat1, double[,] mat2)
        {
            double[,] output = new double[mat1.GetLength(0), mat1.GetLength(1)];
            for (int i = 0; i < mat1.GetLength(0); i++)
            {
                for (int j = 0; j < mat1.GetLength(1); j++)
                {
                    output[i, j] = mat1[i, j] + mat2[i, j];
                }
            }
            return output;
        }

        public double[,] matrixScale(double[,] mat, double scale)
        {
            double[,] output = new double[mat.GetLength(0), mat.GetLength(1)];
            for (int i = 0; i < mat.GetLength(0); i++)
            {
                for (int j = 0; j < mat.GetLength(1); j++)
                {
                    output[i, j] = mat[i, j] * scale;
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