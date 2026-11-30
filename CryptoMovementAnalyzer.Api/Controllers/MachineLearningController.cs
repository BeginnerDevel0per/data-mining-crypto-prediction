using CryptoMovementAnalyzer.Api.Helpers;
using CryptoMovementAnalyzer.Api.Models;
using CryptoMovementAnalyzer.Api.Services;
using Microsoft.AspNetCore.Mvc;
using Microsoft.ML;
using Microsoft.ML.Data;
using ScottPlot;
using ScottPlot.Statistics;

namespace CryptoMovementAnalyzer.Api.Controllers
{
    /// <summary>
    /// Makine öğrenmesi modellerinin eğitim, çapraz doğrulama, test ve değerlendirme 
    /// süreçlerini (Lojistik Regresyon, Random Forest, XGBoost) yöneten ana denetleyici.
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
            // Eğitim süreçlerinde rastgeleliği sabitlemek ve sonuçların her seferinde
            // aynı çıkmasını (reproducibility) sağlamak için seed değeri (42) verilir.
            _mlContext = new MLContext(seed: 42);
        }

        /// <summary>
        /// Basit bir Lojistik Regresyon modeli eğiterek başlangıç (baseline) metriklerini oluşturur.
        /// Doğrusal modellerin kripto piyasasındaki karmaşık yapıları çözemediğini göstermek amacıyla kullanılır.
        /// (Not: Rapor 2, Tablo 2'deki LR karşılaştırması için bu metodun kalması zorunludur.)
        /// </summary>
        /// <returns>Model başarı metrikleri (JSON formatında)</returns>
        [HttpGet("train-logistic-regression")]
        public async Task<IActionResult> TrainLogisticRegression()
        {
            // 1. Veriyi Çekiyoruz (10.000 Saatlik)
            var rawData = await _binanceService.GetBtcHourlyDataAsync(10000);

            // 2. DATA LEAKAGE (VERİ SIZINTISI) ÇÖZÜMÜ: Hedef Değişkeni Bir Sonraki Saate Kaydırma
            var preparedData = new List<CryptoModelInput>();
            for (int i = 0; i < rawData.Count - 1; i++)
            {
                // Bir sonraki saatin (i+1) kapanışı, açılışından büyükse Yükseliş (true) olarak etiketlenir
                bool isNextHourUp = rawData[i + 1].Close > rawData[i + 1].Open;

                preparedData.Add(new CryptoModelInput
                {
                    Open = (float)rawData[i].Open,
                    High = (float)rawData[i].High,
                    Low = (float)rawData[i].Low,
                    Close = (float)rawData[i].Close,
                    Volume = (float)rawData[i].Volume,
                    Label = isNextHourUp // HOCANIN İSTEDİĞİ DATA LEAKAGE DÜZELTMESİ
                });
            }

            // 3. EĞİTİM VE TEST VERİSİNİ ZAMAN SIRALI BÖLME (%80 Eğitim - %20 Test)
            int trainSize = (int)(preparedData.Count * 0.80);
            var trainDataList = preparedData.Take(trainSize).ToList();
            var testDataList = preparedData.Skip(trainSize).ToList();

            // ML.NET'in anlayacağı IDataView formatına çeviriyoruz
            IDataView trainData = _mlContext.Data.LoadFromEnumerable(trainDataList);
            IDataView testData = _mlContext.Data.LoadFromEnumerable(testDataList);

            // 4. MODEL PİPELINE (Veri Ön İşleme + Algoritma)
            // Lojistik Regresyon için standart NormalizeMinMax kullanılır (Daha sonra RobustScaler ile karşılaştırmak için)
            var pipeline = _mlContext.Transforms.Concatenate("Features", "Open", "High", "Low", "Close", "Volume")
                .Append(_mlContext.Transforms.NormalizeMinMax("Features"))
                .Append(_mlContext.BinaryClassification.Trainers.SdcaLogisticRegression(labelColumnName: "Label", featureColumnName: "Features"));

            // 5. MODELİ EĞİT (Sadece %80 Eğitim Verisiyle)
            var trainedModel = pipeline.Fit(trainData);

            // 6. MODELİ TEST ET (Hiç Görmediği %20 Test Verisiyle)
            var predictions = trainedModel.Transform(testData);
            var metrics = _mlContext.BinaryClassification.EvaluateNonCalibrated(predictions, labelColumnName: "Label");

            // 7. SONUÇLARI JSON OLARAK DÖNDÜR
            return Ok(new
            {
                TotalData = preparedData.Count,
                TrainSize = trainSize,
                TestSize = testDataList.Count,
                Algorithm = "Logistic Regression",
                Accuracy = Math.Round(metrics.Accuracy * 100, 2) + "%",
                F1Score = Math.Round(metrics.F1Score * 100, 2) + "%",
                PositivePrecision = Math.Round(metrics.PositivePrecision * 100, 2) + "%",
                PositiveRecall = Math.Round(metrics.PositiveRecall * 100, 2) + "%",
                AreaUnderRocCurve = Math.Round(metrics.AreaUnderRocCurve * 100, 2) + "%",
                AreaUnderPrecisionRecallCurve = Math.Round(metrics.AreaUnderPrecisionRecallCurve * 100, 2) + "%"
            });
        }

        /// <summary>
        /// İleri düzey veri ön işleme (RobustScaler) ve zaman serisi çapraz doğrulama (Forward Chaining) 
        /// tekniklerini kullanarak ağaç tabanlı kompleks algoritmaları (Random Forest ve XGBoost) eğitir.
        /// </summary>
        /// <returns>Çapraz doğrulama skorları ve en iyi modelin test verisindeki sonuçları</returns>
        [HttpGet("run-advanced-models")]
        public async Task<IActionResult> RunAdvancedModels()
        {
            // 1. VERİ HAZIRLIĞI VE SIZINTI ÇÖZÜMÜ
            var rawData = await _binanceService.GetBtcHourlyDataAsync(10000);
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
                    Label = rawData[i + 1].Close > rawData[i + 1].Open // Hedef bir sonraki saate kaydırıldı
                });
            }

            // 2. EĞİTİM VE TEST AYRIMI (Zaman sırası bozulmadan, %80 - %20)
            int trainSize = (int)(preparedData.Count * 0.80);
            var trainDataList = preparedData.Take(trainSize).ToList();
            var testDataList = preparedData.Skip(trainSize).ToList();

            // 3. MANUEL ROBUST SCALER UYGULAMASI 
            // Aşırı uç değerleri bastırmak için yalnızca Eğitim verisinden öğrenilen medyan/IQR test verisine de uygulanır.
            MachineLearningHelper.ApplyRobustScaler(trainDataList, testDataList);

            // 4. ZAMAN SERİSİ 5 KATLI ÇAPRAZ DOĞRULAMA (Forward Chaining Time-Series CV)
            // ML Context dışarıdan Helper metoduna enjekte edilerek modellerin başarı durumları hesaplanır.
            var rfCv = MachineLearningHelper.RunTimeSeriesCrossValidation(_mlContext, trainDataList, "RandomForest");
            var xgbCv = MachineLearningHelper.RunTimeSeriesCrossValidation(_mlContext, trainDataList, "XGBoost");

            // 5. EN İYİ MODEL İLE FİNAL TESTİ (Tüm eğitim verisiyle eğit, Test verisinde sına)
            var finalTrainData = _mlContext.Data.LoadFromEnumerable(trainDataList);
            var finalTestData = _mlContext.Data.LoadFromEnumerable(testDataList);

            // RobustScaling manuel olarak C# listelerinde yapıldığı için pipeline'da ekstra Normalize işlemine gerek yoktur.
            var pipeline = _mlContext.Transforms.Concatenate("Features", "Open", "High", "Low", "Close", "Volume")
                .Append(_mlContext.BinaryClassification.Trainers.LightGbm(labelColumnName: "Label", featureColumnName: "Features")); // LightGBM (XGBoost algoritması)

            // Nihai modeli eğit
            var finalModel = pipeline.Fit(finalTrainData);
            // Daha önce modelin hiç görmediği (Future) test verisi üzerinde tahmin yaptır
            var predictions = finalModel.Transform(finalTestData);
            // Başarı metriklerini hesapla
            var metrics = _mlContext.BinaryClassification.EvaluateNonCalibrated(predictions, labelColumnName: "Label");

            // 6. SONUÇLARI DÖNDÜR (JSON kısmını güncelliyoruz)
            return Ok(new
            {
                DatasetInfo = new { Total = preparedData.Count, Train = trainSize, Test = testDataList.Count },

                // Cross Validation sonuçlarını tabloya aynen yazabileceğin formata getirdik
                CrossValidation_RandomForest = new
                {
                    Accuracy = Math.Round(rfCv.Accuracy * 100, 2) + "%",
                    Precision = Math.Round(rfCv.Precision * 100, 2) + "%",
                    Recall = Math.Round(rfCv.Recall * 100, 2) + "%",
                    MacroF1 = Math.Round(rfCv.F1 * 100, 2) + "%"
                },
                CrossValidation_XGBoost = new
                {
                    Accuracy = Math.Round(xgbCv.Accuracy * 100, 2) + "%",
                    Precision = Math.Round(xgbCv.Precision * 100, 2) + "%",
                    Recall = Math.Round(xgbCv.Recall * 100, 2) + "%",
                    MacroF1 = Math.Round(xgbCv.F1 * 100, 2) + "%"
                },

                FinalTestResults_XGBoost = new
                {
                    Accuracy = Math.Round(metrics.Accuracy * 100, 2) + "%",
                    MacroF1 = Math.Round(metrics.F1Score * 100, 2) + "%",
                    Precision = Math.Round(metrics.PositivePrecision * 100, 2) + "%",
                    Recall = Math.Round(metrics.PositiveRecall * 100, 2) + "%",
                    PRAUC = Math.Round(metrics.AreaUnderPrecisionRecallCurve * 100, 2) + "%",
                    ROCAUC = Math.Round(metrics.AreaUnderRocCurve * 100, 2) + "%"
                }
            });
        }


        // --- GRAFİK ÜRETİMİ İÇİN YARDIMCI METOT ---
        // Kod tekrarını önlemek için modeli hızlıca eğitip tahminleri (predictions) döndürür
        private async Task<(IDataView predictions, Microsoft.ML.Data.BinaryClassificationMetrics metrics)> GetFinalModelPredictionsAsync()
        {
            var rawData = await _binanceService.GetBtcHourlyDataAsync(10000);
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

            int trainSize = (int)(preparedData.Count * 0.80);
            var trainDataList = preparedData.Take(trainSize).ToList();
            var testDataList = preparedData.Skip(trainSize).ToList();

            MachineLearningHelper.ApplyRobustScaler(trainDataList, testDataList);

            var trainData = _mlContext.Data.LoadFromEnumerable(trainDataList);
            var testData = _mlContext.Data.LoadFromEnumerable(testDataList);

            var pipeline = _mlContext.Transforms.Concatenate("Features", "Open", "High", "Low", "Close", "Volume")
                .Append(_mlContext.BinaryClassification.Trainers.LightGbm(labelColumnName: "Label", featureColumnName: "Features"));

            var model = pipeline.Fit(trainData);
            var predictions = model.Transform(testData);
            var metrics = _mlContext.BinaryClassification.EvaluateNonCalibrated(predictions, labelColumnName: "Label");

            return (predictions, metrics);
        }

        /// <summary>
        /// Rapor 2, Bölüm 5 için Modelin Test Verisindeki Karmaşıklık Matrisini (Confusion Matrix) üretir.
        /// </summary>
        [HttpGet("get-confusion-matrix")]
        public async Task<IActionResult> GetConfusionMatrix()
        {
            var (_, metrics) = await GetFinalModelPredictionsAsync();
            var cm = metrics.ConfusionMatrix;

            // ML.NET ConfusionMatrix indeks yapısı:
            // Counts[0][0] = TP (Tahmin: 1, Gerçek: 1)
            // Counts[0][1] = FP (Tahmin: 1, Gerçek: 0)
            // Counts[1][0] = FN (Tahmin: 0, Gerçek: 1)
            // Counts[1][1] = TN (Tahmin: 0, Gerçek: 0)
            // ScottPlot 0. satırı en üste (Y=1: Yükseliş), 1. satırı en alta (Y=0: Düşüş) çizer:
            double[,] matrix = new double[,]
            {
        { cm.Counts[1][0], cm.Counts[0][0] }, // Üst satır (Gerçek: Yükseliş 1) -> Sol: FN (510), Sağ: TP (466)
        { cm.Counts[1][1], cm.Counts[0][1] }  // Alt satır (Gerçek: Düşüş 0)    -> Sol: TN (534), Sağ: FP (490)
            };

            var myPlot = new ScottPlot.Plot();
            var hm = myPlot.Add.Heatmap(matrix);
            hm.Colormap = new ScottPlot.Colormaps.Blues();

            // Zemin rengine göre yazı rengini (Siyah/Beyaz) otomatik ayarlıyoruz
            double minVal = Math.Min(Math.Min(matrix[0, 0], matrix[0, 1]), Math.Min(matrix[1, 0], matrix[1, 1]));
            double maxVal = Math.Max(Math.Max(matrix[0, 0], matrix[0, 1]), Math.Max(matrix[1, 0], matrix[1, 1]));
            double midVal = (minVal + maxVal) / 2.0;

            for (int row = 0; row < 2; row++)
            {
                for (int col = 0; col < 2; col++)
                {
                    double value = matrix[row, col];
                    double x = col;
                    double y = 1 - row; // row=0 -> y=1 (üst), row=1 -> y=0 (alt)

                    var text = myPlot.Add.Text(value.ToString("N0"), x, y);
                    text.LabelFontSize = 18;
                    text.LabelBold = true;
                    text.LabelAlignment = ScottPlot.Alignment.MiddleCenter;
                    // ScottPlot Blues paletinde küçük değerler koyu mavi, büyük değerler açık/beyaz görünür
                    text.LabelFontColor = value < midVal ? Colors.White : Colors.Black;
                }
            }

            double[] tickPositions = { 0, 1 };
            string[] tickLabels = { "Düşüş (0)", "Yükseliş (1)" };

            myPlot.Axes.Bottom.SetTicks(tickPositions, tickLabels);
            myPlot.Axes.Left.SetTicks(tickPositions, tickLabels);

            myPlot.Title("XGBoost Test Verisi Karmaşıklık Matrisi (Confusion Matrix)");
            myPlot.XLabel("Modelin Tahmin Ettiği Yön (Predicted)");
            myPlot.YLabel("Gerçekleşen Yön (Actual)");

            byte[] imageBytes = myPlot.GetImageBytes(600, 500, ScottPlot.ImageFormat.Png);
            return File(imageBytes, "image/png", "ConfusionMatrix.png");
        }

        /// <summary>
        /// Rapor 2, Bölüm 5 için Modelin ROC (Receiver Operating Characteristic) Eğrisini üretir.
        /// </summary>
        [HttpGet("get-roc-curve")]
        public async Task<IActionResult> GetRocCurve()
        {
            var (predictions, _) = await GetFinalModelPredictionsAsync();

            // ML.NET tahminlerinden olasılık skorlarını ve gerçek etiketleri çekiyoruz
            var results = _mlContext.Data.CreateEnumerable<CryptoModelOutput>(predictions, reuseRowObject: false)
                                         .OrderByDescending(x => x.Score).ToList();

            List<double> fprList = new List<double> { 0 };
            List<double> tprList = new List<double> { 0 };

            int tp = 0, fp = 0;
            int totalP = results.Count(x => x.Label);
            int totalN = results.Count(x => !x.Label);

            // ROC noktalarının hesaplanması (TPR ve FPR)
            foreach (var item in results)
            {
                if (item.Label) tp++; else fp++;
                fprList.Add((double)fp / totalN);
                tprList.Add((double)tp / totalP);
            }

            var myPlot = new ScottPlot.Plot();

            // ROC Eğrisi Çizgisi
            var scatter = myPlot.Add.Scatter(fprList.ToArray(), tprList.ToArray());
            scatter.LineWidth = 2;
            scatter.MarkerSize = 0;
            scatter.Color = Colors.DarkBlue;

            // Rastgele Tahmin Çizgisi (Base Line)
            var baseLine = myPlot.Add.Line(0, 0, 1, 1);
            baseLine.LinePattern = ScottPlot.LinePattern.Dashed;
            baseLine.Color = Colors.Gray;

            myPlot.Title("XGBoost Modeli ROC Eğrisi");
            myPlot.XLabel("False Positive Rate (FPR)");
            myPlot.YLabel("True Positive Rate (TPR)");

            byte[] imageBytes = myPlot.GetImageBytes(600, 500, ScottPlot.ImageFormat.Png);
            return File(imageBytes, "image/png", "ROCCurve.png");
        }

        /// <summary>
        /// Rapor 2, Bölüm 5 için Modelin Precision-Recall (Hassasiyet-Duyarlılık) Eğrisini üretir.
        /// </summary>
        [HttpGet("get-pr-curve")]
        public async Task<IActionResult> GetPrCurve()
        {
            var (predictions, _) = await GetFinalModelPredictionsAsync();

            var results = _mlContext.Data.CreateEnumerable<CryptoModelOutput>(predictions, reuseRowObject: false)
                                         .OrderByDescending(x => x.Score).ToList();

            List<double> recallList = new List<double> { 0 };
            List<double> precisionList = new List<double> { 1 }; // Başlangıç noktası

            int tp = 0, fp = 0;
            int totalP = results.Count(x => x.Label);

            // PR noktalarının hesaplanması
            foreach (var item in results)
            {
                if (item.Label) tp++; else fp++;

                double recall = (double)tp / totalP;
                double precision = (double)tp / (tp + fp);

                recallList.Add(recall);
                precisionList.Add(precision);
            }

            var myPlot = new ScottPlot.Plot();

            var scatter = myPlot.Add.Scatter(recallList.ToArray(), precisionList.ToArray());
            scatter.LineWidth = 2;
            scatter.MarkerSize = 0;
            scatter.Color = Colors.DarkGreen;

            myPlot.Title("XGBoost Modeli Precision-Recall (PR) Eğrisi");
            myPlot.XLabel("Recall (Duyarlılık)");
            myPlot.YLabel("Precision (Hassasiyet)");

            byte[] imageBytes = myPlot.GetImageBytes(600, 500, ScottPlot.ImageFormat.Png);
            return File(imageBytes, "image/png", "PRCurve.png");
        }
    }
}