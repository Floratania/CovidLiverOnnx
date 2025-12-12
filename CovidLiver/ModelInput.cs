using Microsoft.ML.Data;

namespace CovidLiver;

public class ModelInput
{
    [LoadColumn(1)] public float Cancer { get; set; }
    [LoadColumn(2)] public float Year { get; set; }
    [LoadColumn(3)] public float Month { get; set; }
    [LoadColumn(4)] public float Mode { get; set; }
    [LoadColumn(5)] public float Age { get; set; }
    [LoadColumn(6)] public float Gender { get; set; }
    [LoadColumn(7)] public float Cirrhosis { get; set; }
    [LoadColumn(8)] public float Size { get; set; }
    [LoadColumn(9)] public float TNM_Stage { get; set; }
    [LoadColumn(10)] public float Treatment { get; set; }
    [LoadColumn(11)] public float Survival { get; set; }
}
