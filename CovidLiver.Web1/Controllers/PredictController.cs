using CovidLiver.Web.Dto;
using CovidLiver.Web.Services;
using Microsoft.AspNetCore.Mvc;

namespace CovidLiver.Web.Controllers;

[ApiController]
[Route("api/predict")]
public class PredictController : ControllerBase
{
    private readonly OnnxPredictionService _service;

    public PredictController(OnnxPredictionService service)
    {
        _service = service;
    }

    [HttpPost]
    public IActionResult Predict([FromBody] LiverRequest request)
    {
        var result = _service.Predict(request);
        return Ok(result);
    }
}
