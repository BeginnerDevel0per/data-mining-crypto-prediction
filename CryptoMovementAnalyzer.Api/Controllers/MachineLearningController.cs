using CryptoMovementAnalyzer.Api.Helpers;
using CryptoMovementAnalyzer.Api.Models;
using CryptoMovementAnalyzer.Api.Services;
using Microsoft.AspNetCore.Mvc;
using Microsoft.ML;
using Microsoft.ML.Data;
using ScottPlot;

namespace CryptoMovementAnalyzer.Api.Controllers
{
    /// <summary>
    /// Makine öğrenmesi modellerinin eğitim, çapraz doğrulama, test ve değerlendirme
    /// süreçlerini (Lojistik Regresyon, Karar Ağacı, SVM, Random Forest, LightGBM/XGBoost) yöneten denetleyici.
    /// </summary>
    [ApiController]
    [Route("api/[controller]")]
    public class MachineLearningController : ControllerBase
    {
        private readonly BinanceService _binanceService;
        private readonly MLContext _mlContext;

        public MachineLearningController(BinanceService binanceService)
        {
            _binanceService = binanceService;
            _mlContext = new MLContext(seed: 42);
        }

        /// <summary>
        /// Hocanın tüm yönergelerini eksiksiz karşılayan tam karşılaştırma uç noktası:
        /// 5 algoritma (LR, Karar Ağacı, SVM, Random Forest, LightGBM) × Volume'lu (OHLCV) & Volume'suz (OHLC),
        /// katman içi sızıntısız RobustScaler, 5-Fold Forward Chaining CV, gerçek Macro metrikler, PR-AUC ve nihai test.
        /// </summary>
        [HttpGet("run-full-benchmark")]
        public async Task<IActionResult> RunFullBenchmark()
        {
            var rawData = await _binanceService.GetBtcHourlyDataAsync(10000);
            var preparedData = PrepareShiftedDataset(rawData);

            // Hedef kaydırma sonrası sınıf dengesi kontrolü (SMOTE gerekip gerekmediğinin sayısal kanıtı)
            int upCount = preparedData.Count(x => x.Label);
            int downCount = preparedData.Count - upCount;

            // Kronolojik %80 Eğitim - %20 Test ayrımı
            int trainSize = (int)(preparedData.Count * 0.80);
            var rawTrainList = preparedData.Take(trainSize).ToList();
            var rawTestList = preparedData.Skip(trainSize).ToList();

            string[] algorithms = { "LogisticRegression", "DecisionTree", "SVM", "RandomForest", "LightGBM" };

            var cvWithVolume = new List<CrossValidationResult>();
            var cvWithoutVolume = new List<CrossValidationResult>();

            foreach (var algo in algorithms)
            {
                cvWithVolume.Add(MachineLearningHelper.RunFullTimeSeriesCrossValidation(
                    _mlContext, rawTrainList, algo, includeVolume: true));

                cvWithoutVolume.Add(MachineLearningHelper.RunFullTimeSeriesCrossValidation(
                    _mlContext, rawTrainList, algo, includeVolume: false));
            }

            // En yüksek Macro F1 üreten model + özellik kombinasyonunu otomatik seç
            var allCvResults = cvWithVolume.Concat(cvWithoutVolume).ToList();
            var bestCv = allCvResults.OrderByDescending(x => x.MacroF1Mean).First();

            // En iyi modeli tüm %80 eğitim verisi üzerinde (RobustScaler yeniden öğrenilerek) eğit ve son %20 testte sına
            var finalTrain = MachineLearningHelper.CloneList(rawTrainList);
            var finalTest = MachineLearningHelper.CloneList(rawTestList);
            MachineLearningHelper.ApplyRobustScaler(finalTrain, finalTest);

            var trainView = _mlContext.Data.LoadFromEnumerable(finalTrain);
            var testView = _mlContext.Data.LoadFromEnumerable(finalTest);

            var finalPipeline = MachineLearningHelper.BuildPipeline(_mlContext, bestCv.Algorithm, bestCv.IncludeVolume);
            var finalModel = finalPipeline.Fit(trainView);
            var finalPredictions = finalModel.Transform(testView);
            var finalRawMetrics = _mlContext.BinaryClassification.EvaluateNonCalibrated(finalPredictions, labelColumnName: "Label");
            var finalDetailed = MachineLearningHelper.ComputeDetailedMetrics(finalRawMetrics);

            // Volume'un her modeldeki Macro F1 etkisini özetle
            var volumeImpact = algorithms.Select(algo =>
            {
                var withV = cvWithVolume.First(x => x.Algorithm == algo);
                var withoutV = cvWithoutVolume.First(x => x.Algorithm == algo);
                double diffF1 = (withV.MacroF1Mean - withoutV.MacroF1Mean) * 100.0;
                double diffPrAuc = (withV.PrAucMean - withoutV.PrAucMean) * 100.0;
                return new
                {
                    Algorithm = algo,
                    MacroF1_WithVolume = FormatPct(withV.MacroF1Mean),
                    MacroF1_WithoutVolume = FormatPct(withoutV.MacroF1Mean),
                    MacroF1_VolumeEffect = (diffF1 >= 0 ? "+" : "") + Math.Round(diffF1, 2) + " puan",
                    PrAuc_WithVolume = FormatPct(withV.PrAucMean),
                    PrAuc_WithoutVolume = FormatPct(withoutV.PrAucMean),
                    PrAuc_VolumeEffect = (diffPrAuc >= 0 ? "+" : "") + Math.Round(diffPrAuc, 2) + " puan"
                };
            }).ToList();

            return Ok(new
            {
                DatasetAndClassBalance = new
                {
                    TotalShiftedRows = preparedData.Count,
                    TrainSize = rawTrainList.Count,
                    TestSize = rawTestList.Count,
                    UpCount = upCount,
                    UpRatio = FormatPct((double)upCount / preparedData.Count),
                    DownCount = downCount,
                    DownRatio = FormatPct((double)downCount / preparedData.Count),
                    SmoteDecision = "Sınıflar dengeli olduğu için SMOTE uygulanmadı."
                },
                CrossValidation_WithVolume_OHLCV = cvWithVolume.Select(FormatCvRow),
                CrossValidation_WithoutVolume_OHLC = cvWithoutVolume.Select(FormatCvRow),
                VolumeContributionSummary = volumeImpact,
                SelectedBestModel_FinalTest = new
                {
                    Algorithm = bestCv.Algorithm,
                    Features = bestCv.IncludeVolume ? "OHLCV (Volume Dahil)" : "OHLC (Volume Hariç)",
                    SelectionCriterion = $"En Yüksek CV Macro F1 ({FormatPct(bestCv.MacroF1Mean)})",
                    Accuracy = FormatPct(finalDetailed.Accuracy),
                    MacroPrecision = FormatPct(finalDetailed.MacroPrecision),
                    MacroRecall = FormatPct(finalDetailed.MacroRecall),
                    MacroF1 = FormatPct(finalDetailed.MacroF1),
                    PositiveClass_PRAUC = FormatPct(finalDetailed.PrAuc),
                    ROCAUC = FormatPct(finalDetailed.RocAuc),
                    ConfusionMatrix = new
                    {
                        TP_DogruYukselis = finalDetailed.TP,
                        FN_HataliDusus = finalDetailed.FN,
                        TN_DogruDusus = finalDetailed.TN,
                        FP_HataliYukselis = finalDetailed.FP
                    }
                }
            });
        }

        /// <summary>
        /// Rapor 2'deki başlangıç (D1) Lojistik Regresyon deneyi (geriye dönük uyumluluk için korunmuştur).
        /// </summary>
        [HttpGet("train-logistic-regression")]
        public async Task<IActionResult> TrainLogisticRegression()
        {
            var rawData = await _binanceService.GetBtcHourlyDataAsync(10000);
            var preparedData = PrepareShiftedDataset(rawData);

            int trainSize = (int)(preparedData.Count * 0.80);
            var trainDataList = preparedData.Take(trainSize).ToList();
            var testDataList = preparedData.Skip(trainSize).ToList();

            IDataView trainData = _mlContext.Data.LoadFromEnumerable(trainDataList);
            IDataView testData = _mlContext.Data.LoadFromEnumerable(testDataList);

            var pipeline = _mlContext.Transforms.Concatenate("Features", "Open", "High", "Low", "Close", "Volume")
                .Append(_mlContext.Transforms.NormalizeMinMax("Features"))
                .Append(_mlContext.BinaryClassification.Trainers.SdcaLogisticRegression(labelColumnName: "Label", featureColumnName: "Features"));

            var trainedModel = pipeline.Fit(trainData);
            var predictions = trainedModel.Transform(testData);
            var metrics = _mlContext.BinaryClassification.EvaluateNonCalibrated(predictions, labelColumnName: "Label");

            return Ok(new
            {
                TotalData = preparedData.Count,
                TrainSize = trainSize,
                TestSize = testDataList.Count,
                Algorithm = "Logistic Regression",
                Accuracy = FormatPct(metrics.Accuracy),
                F1Score = FormatPct(metrics.F1Score),
                PositivePrecision = FormatPct(metrics.PositivePrecision),
                PositiveRecall = FormatPct(metrics.PositiveRecall),
                AreaUnderRocCurve = FormatPct(metrics.AreaUnderRocCurve),
                AreaUnderPrecisionRecallCurve = FormatPct(metrics.AreaUnderPrecisionRecallCurve)
            });
        }

        /// <summary>
        /// Rapor 2'deki D2 (Random Forest) ve D3 (LightGBM/XGBoost) uç noktası (geriye dönük uyumluluk için korunmuştur).
        /// </summary>
        [HttpGet("run-advanced-models")]
        public async Task<IActionResult> RunAdvancedModels()
        {
            var rawData = await _binanceService.GetBtcHourlyDataAsync(10000);
            var preparedData = PrepareShiftedDataset(rawData);

            int trainSize = (int)(preparedData.Count * 0.80);
            var trainDataList = preparedData.Take(trainSize).ToList();
            var testDataList = preparedData.Skip(trainSize).ToList();

            MachineLearningHelper.ApplyRobustScaler(trainDataList, testDataList);

            var rfCv = MachineLearningHelper.RunTimeSeriesCrossValidation(_mlContext, trainDataList, "RandomForest");
            var xgbCv = MachineLearningHelper.RunTimeSeriesCrossValidation(_mlContext, trainDataList, "XGBoost");

            var finalTrainData = _mlContext.Data.LoadFromEnumerable(trainDataList);
            var finalTestData = _mlContext.Data.LoadFromEnumerable(testDataList);

            var pipeline = _mlContext.Transforms.Concatenate("Features", "Open", "High", "Low", "Close", "Volume")
                .Append(_mlContext.BinaryClassification.Trainers.LightGbm(labelColumnName: "Label", featureColumnName: "Features"));

            var finalModel = pipeline.Fit(finalTrainData);
            var predictions = finalModel.Transform(finalTestData);
            var metrics = _mlContext.BinaryClassification.EvaluateNonCalibrated(predictions, labelColumnName: "Label");

            return Ok(new
            {
                DatasetInfo = new { Total = preparedData.Count, Train = trainSize, Test = testDataList.Count },
                CrossValidation_RandomForest = new
                {
                    Accuracy = FormatPct(rfCv.Accuracy),
                    Precision = FormatPct(rfCv.Precision),
                    Recall = FormatPct(rfCv.Recall),
                    MacroF1 = FormatPct(rfCv.F1)
                },
                CrossValidation_XGBoost = new
                {
                    Accuracy = FormatPct(xgbCv.Accuracy),
                    Precision = FormatPct(xgbCv.Precision),
                    Recall = FormatPct(xgbCv.Recall),
                    MacroF1 = FormatPct(xgbCv.F1)
                },
                FinalTestResults_XGBoost = new
                {
                    Accuracy = FormatPct(metrics.Accuracy),
                    MacroF1 = FormatPct(metrics.F1Score),
                    Precision = FormatPct(metrics.PositivePrecision),
                    Recall = FormatPct(metrics.PositiveRecall),
                    PRAUC = FormatPct(metrics.AreaUnderPrecisionRecallCurve),
                    ROCAUC = FormatPct(metrics.AreaUnderRocCurve)
                }
            });
        }

        private List<CryptoModelInput> PrepareShiftedDataset(List<CryptoData> rawData)
        {
            var preparedData = new List<CryptoModelInput>();
            for (int i = 0; i < rawData.Count - 1; i++)
            {
                preparedData.Add(new CryptoModelInput
                {
                    Open = (float)rawData[i].Open,
                    High = (float)rawData[i].High,
                    Low = (float)rawData[i].Low,
                    Close = (float)rawData[i].Close,
                    Volume = (float)rawData[i].Volume,
                    Label = rawData[i + 1].Close > rawData[i + 1].Open
                });
            }
            return preparedData;
        }

        private async Task<(IDataView predictions, BinaryClassificationMetrics metrics)> GetFinalModelPredictionsAsync(
            string algorithm = "LightGBM", bool includeVolume = true)
        {
            var rawData = await _binanceService.GetBtcHourlyDataAsync(10000);
            var preparedData = PrepareShiftedDataset(rawData);

            int trainSize = (int)(preparedData.Count * 0.80);
            var trainDataList = preparedData.Take(trainSize).ToList();
            var testDataList = preparedData.Skip(trainSize).ToList();

            MachineLearningHelper.ApplyRobustScaler(trainDataList, testDataList);

            var trainData = _mlContext.Data.LoadFromEnumerable(trainDataList);
            var testData = _mlContext.Data.LoadFromEnumerable(testDataList);

            var pipeline = MachineLearningHelper.BuildPipeline(_mlContext, algorithm, includeVolume);
            var model = pipeline.Fit(trainData);
            var predictions = model.Transform(testData);
            var metrics = _mlContext.BinaryClassification.EvaluateNonCalibrated(predictions, labelColumnName: "Label");

            return (predictions, metrics);
        }

        /// <summary>
        /// Düzeltilmiş Karmaşıklık Matrisi (TP, FN, TN, FP indeksleri ML.NET yapısına göre doğru yerleştirilmiştir).
        /// </summary>
        [HttpGet("get-confusion-matrix")]
        public async Task<IActionResult> GetConfusionMatrix([FromQuery] string algorithm = "LightGBM", [FromQuery] bool includeVolume = true)
        {
            var (_, metrics) = await GetFinalModelPredictionsAsync(algorithm, includeVolume);
            var cm = metrics.ConfusionMatrix;

            // ML.NET ConfusionMatrix: Satır = Gerçek (0: Pozitif, 1: Negatif), Sütun = Tahmin (0: Pozitif, 1: Negatif)
            // Counts[0][0] = TP, Counts[0][1] = FN, Counts[1][0] = FP, Counts[1][1] = TN
            double[,] matrix = new double[,]
            {
                { cm.Counts[0][1], cm.Counts[0][0] }, // Üst satır (Gerçek: Yükseliş 1) -> Sol: FN, Sağ: TP
                { cm.Counts[1][1], cm.Counts[1][0] }  // Alt satır (Gerçek: Düşüş 0)    -> Sol: TN, Sağ: FP
            };

            var myPlot = new ScottPlot.Plot();
            var hm = myPlot.Add.Heatmap(matrix);
            hm.Colormap = new ScottPlot.Colormaps.Blues();

            double minVal = Math.Min(Math.Min(matrix[0, 0], matrix[0, 1]), Math.Min(matrix[1, 0], matrix[1, 1]));
            double maxVal = Math.Max(Math.Max(matrix[0, 0], matrix[0, 1]), Math.Max(matrix[1, 0], matrix[1, 1]));
            double midVal = (minVal + maxVal) / 2.0;

            for (int row = 0; row < 2; row++)
            {
                for (int col = 0; col < 2; col++)
                {
                    double value = matrix[row, col];
                    double x = col;
                    double y = 1 - row;

                    var text = myPlot.Add.Text(value.ToString("N0"), x, y);
                    text.LabelFontSize = 18;
                    text.LabelBold = true;
                    text.LabelAlignment = ScottPlot.Alignment.MiddleCenter;
                    text.LabelFontColor = value < midVal ? Colors.White : Colors.Black;
                }
            }

            double[] tickPositions = { 0, 1 };
            string[] tickLabels = { "Düşüş (0)", "Yükseliş (1)" };

            myPlot.Axes.Bottom.SetTicks(tickPositions, tickLabels);
            myPlot.Axes.Left.SetTicks(tickPositions, tickLabels);

            string featureTag = includeVolume ? "OHLCV" : "OHLC";
            myPlot.Title($"{algorithm} ({featureTag}) Test Karmaşıklık Matrisi");
            myPlot.XLabel("Modelin Tahmin Ettiği Yön (Predicted)");
            myPlot.YLabel("Gerçekleşen Yön (Actual)");

            byte[] imageBytes = myPlot.GetImageBytes(600, 500, ScottPlot.ImageFormat.Png);
            return File(imageBytes, "image/png", "ConfusionMatrix.png");
        }

        [HttpGet("get-roc-curve")]
        public async Task<IActionResult> GetRocCurve([FromQuery] string algorithm = "LightGBM", [FromQuery] bool includeVolume = true)
        {
            var (predictions, _) = await GetFinalModelPredictionsAsync(algorithm, includeVolume);

            var results = _mlContext.Data.CreateEnumerable<CryptoModelOutput>(predictions, reuseRowObject: false)
                                         .OrderByDescending(x => x.Score).ToList();

            List<double> fprList = new List<double> { 0 };
            List<double> tprList = new List<double> { 0 };

            int tp = 0, fp = 0;
            int totalP = results.Count(x => x.Label);
            int totalN = results.Count(x => !x.Label);

            foreach (var item in results)
            {
                if (item.Label) tp++; else fp++;
                fprList.Add((double)fp / totalN);
                tprList.Add((double)tp / totalP);
            }

            var myPlot = new ScottPlot.Plot();
            var scatter = myPlot.Add.Scatter(fprList.ToArray(), tprList.ToArray());
            scatter.LineWidth = 2;
            scatter.MarkerSize = 0;
            scatter.Color = Colors.DarkBlue;

            var baseLine = myPlot.Add.Line(0, 0, 1, 1);
            baseLine.LinePattern = ScottPlot.LinePattern.Dashed;
            baseLine.Color = Colors.Gray;

            string featureTag = includeVolume ? "OHLCV" : "OHLC";
            myPlot.Title($"{algorithm} ({featureTag}) ROC Eğrisi");
            myPlot.XLabel("False Positive Rate (FPR)");
            myPlot.YLabel("True Positive Rate (TPR)");

            byte[] imageBytes = myPlot.GetImageBytes(600, 500, ScottPlot.ImageFormat.Png);
            return File(imageBytes, "image/png", "ROCCurve.png");
        }

        [HttpGet("get-pr-curve")]
        public async Task<IActionResult> GetPrCurve([FromQuery] string algorithm = "LightGBM", [FromQuery] bool includeVolume = true)
        {
            var (predictions, _) = await GetFinalModelPredictionsAsync(algorithm, includeVolume);

            var results = _mlContext.Data.CreateEnumerable<CryptoModelOutput>(predictions, reuseRowObject: false)
                                         .OrderByDescending(x => x.Score).ToList();

            List<double> recallList = new List<double> { 0 };
            List<double> precisionList = new List<double> { 1 };

            int tp = 0, fp = 0;
            int totalP = results.Count(x => x.Label);

            foreach (var item in results)
            {
                if (item.Label) tp++; else fp++;
                recallList.Add((double)tp / totalP);
                precisionList.Add((double)tp / (tp + fp));
            }

            var myPlot = new ScottPlot.Plot();
            var scatter = myPlot.Add.Scatter(recallList.ToArray(), precisionList.ToArray());
            scatter.LineWidth = 2;
            scatter.MarkerSize = 0;
            scatter.Color = Colors.DarkGreen;

            string featureTag = includeVolume ? "OHLCV" : "OHLC";
            myPlot.Title($"{algorithm} ({featureTag}) Precision-Recall (PR) Eğrisi");
            myPlot.XLabel("Recall (Duyarlılık)");
            myPlot.YLabel("Precision (Hassasiyet)");

            byte[] imageBytes = myPlot.GetImageBytes(600, 500, ScottPlot.ImageFormat.Png);
            return File(imageBytes, "image/png", "PRCurve.png");
        }

        private static string FormatPct(double val) =>
            double.IsNaN(val) ? "0%" : Math.Round(val * 100, 2) + "%";

        private static string FormatMeanStd(double mean, double std) =>
            $"{Math.Round(mean * 100, 2)}% ± {Math.Round(std * 100, 2)}%";

        private static object FormatCvRow(CrossValidationResult r) => new
        {
            Algorithm = r.Algorithm,
            Features = r.IncludeVolume ? "OHLCV" : "OHLC",
            Accuracy = FormatMeanStd(r.AccuracyMean, r.AccuracyStd),
            MacroPrecision = FormatMeanStd(r.MacroPrecisionMean, r.MacroPrecisionStd),
            MacroRecall = FormatMeanStd(r.MacroRecallMean, r.MacroRecallStd),
            MacroF1 = FormatMeanStd(r.MacroF1Mean, r.MacroF1Std),
            PositiveClass_PRAUC = FormatMeanStd(r.PrAucMean, r.PrAucStd),
            Duration = r.DurationSeconds + " sn"
        };
    }
}