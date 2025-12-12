namespace CovidLiver;

class Program
{
    static void Main()
    {
        var trainer = new Trainer();
        trainer.Train("Data/liver_ml_ready_500.csv");

        var exporter = new OnnxExporter();
        exporter.Export("liverModel.zip", "liverModel.onnx");

        var predictor = new Predictor();
        predictor.Predict();
    }
}
