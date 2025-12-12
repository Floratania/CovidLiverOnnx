using Microsoft.ML;

namespace CovidLiver;

public class Predictor
{
    private readonly MLContext ml = new();

    public void Predict()
    {
        var model = ml.Model.Load("liverModel.zip", out _);
        var engine = ml.Model.CreatePredictionEngine<ModelInput, ModelOutput>(model);

        var sample = new ModelInput
        {
            Cancer = 1,
            Year = 1,
            Month = 10,
            Mode = 0,
            Age = 65,
            Gender = 0,
            Cirrhosis = 0,
            Size = 81,
            TNM_Stage = 4,
            Treatment = 1,
            Survival = 11.27f
        };

        var result = engine.Predict(sample);
        Console.WriteLine(result.Prediction ? "Alive" : "Dead");
    }
}
