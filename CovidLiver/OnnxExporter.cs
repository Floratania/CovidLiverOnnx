using Microsoft.ML;

namespace CovidLiver;

public class OnnxExporter
{
    private readonly MLContext ml = new();

    public void Export(string modelZipPath, string onnxPath)
    {
        var model = ml.Model.Load(modelZipPath, out var schema);

   
        var emptyData = ml.Data.LoadFromEnumerable<ModelInput>(
            Array.Empty<ModelInput>()
        );

        using var fs = File.Create(onnxPath);

    
        ml.Model.ConvertToOnnx(model, emptyData, fs);

        Console.WriteLine(" ONNX exported with raw numeric inputs");
    }
}
