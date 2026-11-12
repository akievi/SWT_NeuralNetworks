using Avalonia.Controls;
using Avalonia.Interactivity;

namespace NeuralNetworks_1;

public partial class NextDialog : Window
{
    public NextDialog()
    {
        InitializeComponent();
    }

    private void okButton_Click(object? sender, RoutedEventArgs e)
    {
        Close();
    }
}
