# Abgabe Neural Networks, Labore 3 und 4

Inalbek Akiev, Softwaretechnik WS 2026/27

| Inhalt | Ort |
|---|---|
| C#-Projekt | Hauptverzeichnis des Repositorys (`NeuralNetworks-1.csproj`) |
| Bericht (PDF) | [`Bericht/Bericht_NeuralNetworks_Lab3-4.pdf`](Bericht/Bericht_NeuralNetworks_Lab3-4.pdf) |
| Gewichte, 60.000 MNIST-Bilder (Projekt 3) | [`Gewichte/MNIST/weights_784-100-10_lr0.3_ep1_mnist_train.txt`](Gewichte/MNIST/weights_784-100-10_lr0.3_ep1_mnist_train.txt) |
| Gewichte aller weiteren Versuche | [`Gewichte/MNIST`](Gewichte/MNIST), [`Gewichte/Fashion`](Gewichte/Fashion) |
| Loss-Verläufe (Mittel je 1000 Bilder) | [`Loss/MNIST`](Loss/MNIST), [`Loss/Fashion`](Loss/Fashion) |
| Alle Messwerte | [`Ergebnisse.csv`](Ergebnisse.csv) |
| LaTeX-Quelle, Diagramme, Screenshots | [`Bericht/`](Bericht) |

Die Dateinamen enthalten alle Einstellungen eines Laufs:
`weights_<Input>-<Hidden>-<Output>_lr<Lernrate>_ep<Epochen>_<Trainingsdatei>.txt`

Gewichte laden: Programm starten, *Load Weight Matrices*, Datei wählen, danach *Open Test File* und *Query Network*.

## Ergebnisse (Performance auf 10.000 Testbildern)

| Einstellung | MNIST | Fashion-MNIST |
|---|---|---|
| lr 0,3 / 100 Hidden / 1 Epoche (Basis) | 0,9250 | 0,7149 |
| lr 0,1 | 0,9399 | 0,7894 |
| lr 0,6 | 0,9018 | 0,6725 |
| 25 Hidden | 0,9097 | 0,7097 |
| 250 Hidden | 0,9428 | 0,7010 |
| 3 Epochen | 0,9427 | 0,7566 |
| 5 Epochen | 0,9481 | 0,7183 |
