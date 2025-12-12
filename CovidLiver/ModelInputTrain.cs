using Microsoft.ML.Data;

namespace CovidLiver;

public class ModelInputTrain : ModelInput
{
    [LoadColumn(0)]
    public bool Label { get; set; }
}
