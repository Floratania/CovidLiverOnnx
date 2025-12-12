using CovidLiver.Web.Services;

var builder = WebApplication.CreateBuilder(args);

// 🔹 Controllers
builder.Services.AddControllers();

// ❌ ПОВНІСТЮ ПРИБРАТИ SWAGGER
// builder.Services.AddEndpointsApiExplorer();
// builder.Services.AddSwaggerGen();

// 🔹 ONNX service
builder.Services.AddSingleton<OnnxPredictionService>();

var app = builder.Build();

app.UseHttpsRedirection();

app.UseDefaultFiles();
app.UseStaticFiles();

app.MapControllers();
app.Run();

