using Microsoft.ML;
using Microsoft.ML.Data;
using System;

namespace CovidLiver;

public class Trainer
{
    private readonly MLContext ml = new(seed: 42);
    public string ModelPath = "liverModel.zip";

    public void Train(string csvPath)
    {
        Console.WriteLine("Loading data...");

        IDataView data = ml.Data.LoadFromTextFile<ModelInputTrain>(
                path: csvPath,
                hasHeader: true,
                separatorChar: ',',
                allowQuoting: true,
                trimWhitespace: true
            );


        Console.WriteLine("Building pipeline...");

        var pipeline =
            ml.Transforms.ReplaceMissingValues(new[]
            {
                new InputOutputColumnPair("Age"),
                new InputOutputColumnPair("Size"),
                new InputOutputColumnPair("Survival")
            })

            .Append(ml.Transforms.NormalizeMinMax(new[]
            {
                new InputOutputColumnPair("Age"),
                new InputOutputColumnPair("Size"),
                new InputOutputColumnPair("Survival")
            }))

            .Append(ml.Transforms.Concatenate(
                "Features",
                "Cancer", "Year", "Month", "Mode", "Age",
                "Gender", "Cirrhosis", "Size",
                "TNM_Stage", "Treatment", "Survival"
            ))

            .Append(
                ml.BinaryClassification.Trainers
                    .SdcaLogisticRegression(
                        labelColumnName: "Label",
                        featureColumnName: "Features"
                    )
            );

        Console.WriteLine("Cross-validating...");

        var cvResults = ml.BinaryClassification.CrossValidate(
            data,
            pipeline,
            numberOfFolds: 5,
            labelColumnName: "Label"
        );

        var avgAccuracy = cvResults.Average(r => r.Metrics.Accuracy);
        var avgF1 = cvResults.Average(r => r.Metrics.F1Score);

        Console.ForegroundColor = ConsoleColor.Cyan;
        Console.WriteLine($"CV Accuracy: {avgAccuracy:P2}");
        Console.WriteLine($"CV F1:       {avgF1:P2}");
        Console.ResetColor();

        Console.WriteLine("Training final model on full dataset...");
        var model = pipeline.Fit(data);

        ml.Model.Save(model, data.Schema, ModelPath);
        Console.WriteLine("Model saved successfully.");
    }
}
