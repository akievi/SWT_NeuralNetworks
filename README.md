# Neural Networks in C# (TH Köln, WiSe 2026/27)

A three-layer neural network written from scratch in C# with an Avalonia desktop UI. It learns to classify handwritten digits (MNIST) and clothing items (Fashion-MNIST). The project was done for the Software Engineering module (Softwaretechnik) at TH Köln, Faculty 10 (supervisor: Prof. Dr. Algorri), by Inalbek Akiev.

The network is trained with plain backpropagation, without any machine learning library. The UI lets you create a network, train it on a CSV file, save and load the weight matrices, and query it on a test file. Experiments with learning rate, hidden nodes and epochs are documented in the report.

![Test run on 10,000 MNIST images after loading saved weights (performance 0.925)](Abgabe/Bericht/screenshots/P3-P4_test_10K_nach_Laden_perf_0.925.png)

## Stack

- C# on .NET 10, Avalonia 12 (Fluent theme)
- No ML framework: matrix multiplication, sigmoid and backpropagation are implemented in `nnMath.cs` and `nn3S.cs`
- Report in LaTeX, plots with Python (`Abgabe/Bericht/plots.py`)

## Project structure

| Path | Content |
|---|---|
| `nn3S.cs` | The three-layer network: forward pass, backpropagation, weight update |
| `nnMath.cs` | Matrix operations and activation function |
| `MainWindow.axaml(.cs)` | UI: create network, train, test, save and load weights, show images, loss and performance |
| `NextDialog.axaml(.cs)` | Small dialog that pauses training or querying until it is confirmed |
| `Abgabe/` | Submission for labs 3 and 4: report, trained weights, loss curves, all measurements (see its [README](Abgabe/README.md), in German) |

## How to run

1. Install the .NET 10 SDK.
2. `dotnet run` in the repository root.
3. Set the layer sizes and the learning rate, press **Create Network**.
4. **Open Training File**, then **Train Network**. Or load saved weights with **Load Weight Matrices**.
5. **Open Test File**, then **Query Network**.

Data files are CSV: one image per line, first the label (0 to 9), then 784 pixel values (0 to 255). The datasets are not part of this repository, get MNIST and Fashion-MNIST from their original sources.

## Results

Performance is the share of correctly classified images out of 10,000 test images, after training on 60,000 images. Learning rate 0.3, 100 hidden nodes and 1 epoch is the baseline.

| Setting | MNIST | Fashion-MNIST |
|---|---|---|
| Baseline (lr 0.3, 100 hidden, 1 epoch) | 0.9250 | 0.7149 |
| lr 0.1 | 0.9399 | 0.7894 |
| lr 0.6 | 0.9018 | 0.6725 |
| 25 hidden nodes | 0.9097 | 0.7097 |
| 250 hidden nodes | 0.9428 | 0.7010 |
| 3 epochs | 0.9427 | 0.7566 |
| 5 epochs | 0.9481 | 0.7183 |

Main findings from the report:

- The learning rate is the most sensitive setting. On Fashion-MNIST, going from 0.1 to 0.6 costs about 12 percentage points.
- More hidden nodes and more epochs help on MNIST, with diminishing returns. On Fashion-MNIST they help little at lr 0.3.
- A plain fully connected network reaches its limits on Fashion-MNIST. Similar shapes such as shirt, pullover and coat are confused often, because the network sees single pixels and no spatial structure.

Saved and reloaded weights give exactly the same performance as the freshly trained network.

## Known gaps

- Each setting was run once. Because of the random start weights, results scatter between runs. The report says so, and repeated runs with a separate validation set would be the next step.
- The datasets (MNIST, Fashion-MNIST) are not included.
- The UI structure follows the course template. For example, `NextDialog` replaces the lecturer's WPF message box. The lecturer's original files are not included.
- There are no automated tests.
- The report and the `Abgabe` README are in German.
