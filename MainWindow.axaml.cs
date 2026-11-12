using System;
using System.Collections.ObjectModel;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Interactivity;
using System.Globalization;
using System.Linq;
using Avalonia.Platform.Storage;
using System.IO;
using Avalonia;
using Avalonia.Media.Imaging;
using Avalonia.Platform;
using System.Runtime.InteropServices;
using Avalonia.Media;
using System.Collections.Generic;
using System.Threading.Tasks;

namespace NeuralNetworks_1;

public partial class MainWindow : Window
{
    int inodes = 784, hnodes = 100, onodes = 10;
    double[] targets = Array.Empty<double>();
    double learningRate = 0.1;
    nn3S? nn3SO;
    double[] inputs = Array.Empty<double>();
    int trainCount;
    string? trainFile;
    string? testFile;
    string? weightFile;

    // Avalonia's DataGrid has no Items.Add(), rows are added to the ItemsSource collection
    readonly ObservableCollection<nodeRow> rows = new ObservableCollection<nodeRow>();

    public MainWindow()
    {
        InitializeComponent();

        networkDataGrid.ItemsSource = rows;

        // WPF PreviewTextInput = Avalonia TextInput event in the Tunnel phase
        inputTextBox.AddHandler(TextInputEvent, inputTextBox_PreviewTextInput, RoutingStrategies.Tunnel);
        hiddenTextBox.AddHandler(TextInputEvent, hiddenTextBox_PreviewTextInput, RoutingStrategies.Tunnel);
        outputTextBox.AddHandler(TextInputEvent, outputTextBox_PreviewTextInput, RoutingStrategies.Tunnel);
        learningRateTextBox.AddHandler(TextInputEvent, learningRateTextBox_PreviewTextInput, RoutingStrategies.Tunnel);
    }

    private void inputTextBox_PreviewTextInput(object? sender, TextInputEventArgs e)
    {
        e.Handled = !int.TryParse(e.Text, out _);
    }

    private void hiddenTextBox_PreviewTextInput(object? sender, TextInputEventArgs e)
    {
        e.Handled = !int.TryParse(e.Text, out _);
    }

    private void outputTextBox_PreviewTextInput(object? sender, TextInputEventArgs e)
    {
        e.Handled = !int.TryParse(e.Text, out _);
    }

    private void learningRateTextBox_PreviewTextInput(object? sender, TextInputEventArgs e)
    {
        string text = e.Text ?? "";
        e.Handled = !text.All(c => char.IsDigit(c) || c == '.' || c == ',');
    }

    private void createButton_Click(object? sender, RoutedEventArgs e)
    {
        if (!int.TryParse(inputTextBox.Text, out int newInodes) || newInodes <= 0 ||
            !int.TryParse(hiddenTextBox.Text, out int newHnodes) || newHnodes <= 0 ||
            !int.TryParse(outputTextBox.Text, out int newOnodes) || newOnodes <= 0)
        {
            statusTextBlock.Text = "Node counts must be whole numbers greater than 0.";
            return;
        }
        string rateText = (learningRateTextBox.Text ?? "").Replace(',', '.');

        if (!double.TryParse(rateText, NumberStyles.Float, CultureInfo.InvariantCulture, out double newLearningRate)
            || newLearningRate <= 0)
        {
            statusTextBlock.Text = "Learning Rate must be a number greater than 0, e.g. 0.1";
            return;
        }
        inodes = newInodes;
        hnodes = newHnodes;
        onodes = newOnodes;
        learningRate = newLearningRate;
        nn3SO = new nn3S(inodes, hnodes, onodes, learningRate);   // statt fest 0.1

        rows.Clear();
        trainButton.IsEnabled = true;
        queryButton.IsEnabled = true;
        statusTextBlock.Text = "Network created.";
    }

    private async void queryButton_Click(object? sender, RoutedEventArgs e)
    {
        if (nn3SO == null)
        {
            statusTextBlock.Text = "Create a network first.";
            return;
        }
        if (testFile == null)
        {
            statusTextBlock.Text = "Open a test file first.";
            return;
        }

        int richtig = 0;
        int gesamt = 0;

        using (StreamReader sr = new StreamReader(testFile))
        {
            string? line;
            while ((line = sr.ReadLine()) != null && line != "")
            {
                // Netz abfragen
                int label = readInputs(line);
                nn3SO.queryNN(inputs);
                int erkannt = maxIndex(nn3SO.Final_outputs);

                // mitzaehlen und Performance nach jeder Abfrage aktualisieren
                gesamt++;
                if (erkannt == label)
                {
                    richtig++;
                }
                performanceBox.Text = ((double)richtig / gesamt).ToString("0.0000");
                recognizedBox.Text = erkannt.ToString();

                if (gesamt % 1000 == 0)
                {
                    await Task.Delay(1);
                }

                // Bild zeigen und auf OK warten
                if (checkBoxImage.IsChecked == true)
                {
                    showImage(line);
                    await new NextDialog().ShowDialog(this);
                }
            }
        }

        displayResults(false);
        statusTextBlock.Text = "Queried " + gesamt + ", correct " + richtig + ".";
    }
    private int readInputs(string line)
    {
        string[] werte = line.Split(',');
        inputs = new double[inodes];
        for (int i = 1; i < werte.Length; i++)
        {
            inputs[i - 1] = double.Parse(werte[i]) * 0.99 / 255.0 + 0.01; 
        }
        return int.Parse(werte[0]);
    }

    private async void trainButton_Click(object? sender, RoutedEventArgs e)
    {
        if (nn3SO == null)
        {
            return;
        }
        if (trainFile == null)
        {
            statusTextBlock.Text = "Open a training file first.";
            return;
        }
        if (!int.TryParse(epochenBox.Text, out int epochen) || epochen <= 0)
        {
            statusTextBlock.Text = "Epochen must be a whole number greater than 0.";
            return;
        }
        List<string> lossZeilen = new List<string>();
        lossZeilen.Add("images,loss");
        double lossSumme = 0;
        int lossAnzahl = 0;
        
        trainButton.IsEnabled = false;
        queryButton.IsEnabled = false;
        createButton.IsEnabled = false;
        loadWeightButton.IsEnabled = false;
        trainCount = 0;
        for (int epoche = 0; epoche < epochen; epoche++)
        {
            using (StreamReader sr = new StreamReader(trainFile))
            {
                string? line;
                while ((line = sr.ReadLine()) != null && line != "")
                {
                    int label = readInputs(line);
                    targets = new double[onodes];
                    for (int i = 0; i < onodes; i++)
                    {
                        targets[i] = 0.01;
                    }
                    targets[label] = 0.99;
                    nn3SO.train(inputs, targets);
                    trainCount++;

                    lossSumme += outputLoss();
                    lossAnzahl++;
                    if (lossAnzahl == 1000)
                    {
                        lossZeilen.Add(trainCount + "," + (lossSumme / lossAnzahl).ToString("R", CultureInfo.InvariantCulture));
                        lossSumme = 0;
                        lossAnzahl = 0;
                        statusTextBlock.Text = "Training... epoch " + (epoche + 1) + "/" + epochen + ", images: " + trainCount;
                        await Task.Delay(1);
                    }
                    if (checkBoxImage.IsChecked == true)
                    {
                        showImage(line);
                        await new NextDialog().ShowDialog(this);
                    }
                }
            }
        }
        if (lossAnzahl > 0)
        {
            lossZeilen.Add(trainCount + "," + (lossSumme / lossAnzahl).ToString("R", CultureInfo.InvariantCulture));
        }

        trainButton.IsEnabled = true;
        queryButton.IsEnabled = true;
        createButton.IsEnabled = true;
        loadWeightButton.IsEnabled = true;

        displayResults(true);
        saveWeights(epochen);
        statusTextBlock.Text = "Trained " + trainCount + " times. Weights saved at: " + Path.GetFileName(weightFile);

        string lossDatei = weightFile!.Replace("weights_", "loss_").Replace(".txt", ".csv");
        File.WriteAllLines(lossDatei, lossZeilen);

        statusTextBlock.Text = "Trained " + trainCount + " times. Weights saved at: " + Path.GetFileName(weightFile);
    }
    private async void openTrainButton_Click(object? sender, RoutedEventArgs e)
    {
        var files = await StorageProvider.OpenFilePickerAsync(new FilePickerOpenOptions
        {
            Title = "Open Training File",
            AllowMultiple = false,
            FileTypeFilter = new[] { new FilePickerFileType("Text files") { Patterns = new[] { "*.txt", "*.csv" } } }
        });

        if (files.Count == 0)
        {
            return;   // Dialog abgebrochen
        }

        trainFile = files[0].TryGetLocalPath();
        statusTextBlock.Text = "Training file: " + System.IO.Path.GetFileName(trainFile);
    }

    private async void loadWeightButton_Click(object? sender, RoutedEventArgs e)
    {
        var files = await StorageProvider.OpenFilePickerAsync(new FilePickerOpenOptions
        {
            Title = "Load Weight Matrices",
            AllowMultiple = false,
            FileTypeFilter = new[] { new FilePickerFileType("Text files") { Patterns = new[] { "*.txt", "*.csv" } } }
        });
        if (files.Count == 0)
        {
            return;
        }
        string? datei = files[0].TryGetLocalPath();
        if (datei == null)
        {
            return;
        }

        using (StreamReader sr = new StreamReader(datei))
        {
            // Zeile 1: Netzgroesse lesen, daraus die Matrizen anlegen
            string[] groesse = sr.ReadLine()!.Split(',');
            int neuInodes = int.Parse(groesse[0]);
            int neuHnodes = int.Parse(groesse[1]);
            int neuOnodes = int.Parse(groesse[2]);
            double[,] wih = new double[neuInodes, neuHnodes];
            double[,] who = new double[neuHnodes, neuOnodes];

            for (int i = 0; i < neuInodes; i++)
            {
                string[] werte = sr.ReadLine()!.Split(',');
                for (int j = 0; j < neuHnodes; j++)
                {
                    wih[i, j] = double.Parse(werte[j], CultureInfo.InvariantCulture);
                }
            }

            for (int i = 0; i < neuHnodes; i++)
            {
                string[] werte = sr.ReadLine()!.Split(',');
                for (int j = 0; j < neuOnodes; j++)
                {
                    who[i, j] = double.Parse(werte[j], CultureInfo.InvariantCulture);
                }
            }

            inodes = neuInodes;
            hnodes = neuHnodes;
            onodes = neuOnodes;
            nn3SO = new nn3S(inodes, hnodes, onodes, learningRate);
            nn3SO.WIH = wih;
            nn3SO.WHO = who;
        }

        inputTextBox.Text = inodes.ToString();
        hiddenTextBox.Text = hnodes.ToString();
        outputTextBox.Text = onodes.ToString();
        weightFile = datei;
        trainButton.IsEnabled = true;
        queryButton.IsEnabled = true;
        statusTextBlock.Text = "Weights loaded: " + Path.GetFileName(datei);
    }

    private async void openTestButton_Click(object? sender, RoutedEventArgs e)
    {
        var files = await StorageProvider.OpenFilePickerAsync(new FilePickerOpenOptions
        {
            Title = "Open Testing File",
            AllowMultiple = false,
            FileTypeFilter = new[] { new FilePickerFileType("Text files") { Patterns = new[] { "*.txt", "*.csv" } } }
        });

        if (files.Count == 0)
        {
            return;   // Dialog abgebrochen
        }

        testFile = files[0].TryGetLocalPath();
        statusTextBlock.Text = "Test file: " + System.IO.Path.GetFileName(testFile);
    }

    private void displayResults(bool trained)
    {
        if (nn3SO == null)
            return;

        rows.Clear();
        int rowCount = Math.Max(inodes, Math.Max(hnodes, onodes));
        for (int i = 0; i < rowCount; i++)
        {
            nodeRow data = new nodeRow();

            if (i < inodes)
            {
                data.inputValue = inputs[i].ToString();
            }
            if (i < hnodes)
            {
                data.inputHidden = String.Format(" {0:0.##} ", nn3SO.Hidden_inputs[i]);
                data.outputHidden = String.Format(" {0:0.##} ", nn3SO.Hidden_outputs[i]);
                if (trained)
                {
                    data.errorHidden = String.Format(" {0:0.##} ", nn3SO.Hidden_errors[i]);
                }
            }
            if (i < onodes)
            {
                data.inputOutput = String.Format(" {0:0.##} ", nn3SO.Final_inputs[i]);
                data.outputLayer = String.Format(" {0:0.##} ", nn3SO.Final_outputs[i]);
                if (trained)
                {
                    data.target = targets[i].ToString();
                    data.errorOutput = String.Format(" {0:0.##} ", nn3SO.Output_errors[i]);
                }
            }
            rows.Add(data);
        }
    }
    // Zeigt die Ziffer aus einer Datenzeile als 28x28-Graustufenbild an
    private void showImage(string line)
    {
        string[] werte = line.Split(',');
        WriteableBitmap bild = new WriteableBitmap(new PixelSize(28, 28), new Vector(96, 96),
                                                    PixelFormat.Bgra8888, AlphaFormat.Opaque);
        using (ILockedFramebuffer speicher = bild.Lock())
        {
            // pro Bildzeile: 28 Pixel mit je 4 Bytes (Blau, Gruen, Rot, Deckkraft)
            byte[] zeile = new byte[28 * 4];
            for (int y = 0; y < 28; y++)
            {
                for (int x = 0; x < 28; x++)
                {
                    // werte[0] ist das Label, die Pixel beginnen bei werte[1]
                    byte grau = (byte)int.Parse(werte[1 + y * 28 + x]);
                    zeile[x * 4 + 0] = grau;   // Blau
                    zeile[x * 4 + 1] = grau;   // Gruen
                    zeile[x * 4 + 2] = grau;   // Rot
                    zeile[x * 4 + 3] = 255;    // voll deckend
                }
                // Bildzeile y an ihre Stelle im Bildspeicher kopieren
                Marshal.Copy(zeile, 0, speicher.Address + y * speicher.RowBytes, zeile.Length);
            }
        }
        numberImage.Source = bild;
    }
    private int maxIndex(double [] values)
    {
        int highestValueIndex = 0;
        double highestValue = 0.0;
        for (int i = 0; i < values.Length; i++)
        {
            if (values[i] > highestValue)
            {
                highestValue = values[i];
                highestValueIndex = i;
            }
        }
        return highestValueIndex;
    }
    private void saveWeights(int epochen)
    {
        if (nn3SO == null || trainFile == null)
        {
            return;
        }

        string ordner = Path.GetDirectoryName(trainFile)!;
        string name = "weights_" + inodes + "-" + hnodes + "-" + onodes
                    + "_lr" + learningRate.ToString(CultureInfo.InvariantCulture)
                    + "_ep" + epochen
                    + "_" + Path.GetFileNameWithoutExtension(trainFile) + ".txt";
        weightFile = Path.Combine(ordner, name);

        using (StreamWriter sw = new StreamWriter(weightFile))
        {
            sw.WriteLine(inodes + "," + hnodes + "," + onodes);

            for (int i = 0; i < inodes; i++)
            {
                string[] werte = new string[hnodes];
                for (int j = 0; j < hnodes; j++)
                {
                    werte[j] = nn3SO.WIH[i, j].ToString("R", CultureInfo.InvariantCulture);
                }
                sw.WriteLine(string.Join(",", werte));
            }

            for (int i = 0; i < hnodes; i++)
            {
                string[] werte = new string[onodes];
                for (int j = 0; j < onodes; j++)
                {
                    werte[j] = nn3SO.WHO[i, j].ToString("R", CultureInfo.InvariantCulture);
                }
                sw.WriteLine(string.Join(",", werte));
            }
        }
    }
    private double outputLoss()
    {
        double absOutputLossSum = 0;
        if (nn3SO != null)
        {
            for (int i = 0; i < nn3SO.Output_errors.Length; i++)
            {
                absOutputLossSum += Math.Abs(nn3SO.Output_errors[i]);
            }
        }
        return absOutputLossSum;
    }
}

public class nodeRow
{
    public string inputValue { get; set; } = "";
    public string weightsIH { get; set; } = "";
    public string inputHidden { get; set; } = "";
    public string outputHidden { get; set; } = "";
    public string weightsHO { get; set; } = "";
    public string errorHidden { get; set; } = "";
    public string inputOutput { get; set; } = "";
    public string outputLayer { get; set; } = "";
    public string target { get; set; } = "";
    public string errorOutput { get; set; } = "";
}
