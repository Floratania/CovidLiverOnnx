using CovidLiver.Web.Dto;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace CovidLiver.Web.Services;

public class OnnxPredictionService
{
    private readonly InferenceSession _session;

    public OnnxPredictionService(IWebHostEnvironment env)
    {
        var modelPath = Path.Combine(
            env.ContentRootPath,
            "Onnx",
            "liverModel.onnx"
        );

        _session = new InferenceSession(modelPath);
    }

    private static NamedOnnxValue FloatInput(string name, float value)
    {
        var tensor = new DenseTensor<float>(new[] { value }, new[] { 1, 1 });
        return NamedOnnxValue.CreateFromTensor(name, tensor);
    }

    public object Predict(LiverRequest r)
    {
        var inputs = new List<NamedOnnxValue>
    {
        FloatInput("Cancer", r.Cancer),
        FloatInput("Year", r.Year),
        FloatInput("Month", r.Month),
        FloatInput("Mode", r.Mode),
        FloatInput("Age", r.Age),
        FloatInput("Gender", r.Gender),
        FloatInput("Cirrhosis", r.Cirrhosis),
        FloatInput("Size", r.Size),
        FloatInput("TNM_Stage", r.TNM_Stage),
        FloatInput("Treatment", r.Treatment),
        FloatInput("Survival", r.Survival),
    };

        using var results = _session.Run(inputs);

     
        var score = results.First()
                           .AsEnumerable<float>()
                           .First();

  
        float probability = 1f / (1f + MathF.Exp(-score));

        bool alive = probability >= 0.5f;

        return new
        {
            Prediction = alive ? "Alive" : "Dead",
            Probability = probability
        };
    }

}
