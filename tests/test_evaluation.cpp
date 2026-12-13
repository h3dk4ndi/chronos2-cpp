#include <gtest/gtest.h>
#include <cmath>
#include "evaluation.hpp"

TEST(QLikeTest, PerfectPrediction) {
    EXPECT_DOUBLE_EQ(QLike(1.0, 1.0), 0.0);
}

TEST(QLikeTest, Underprediction) {
    EXPECT_NEAR(
        QLike(std::log(2.0), std::log(1.0)),
        0.30685281944,
        1e-10
    );
}

TEST(QLikeTest, Overprediction) {
    EXPECT_NEAR(
        QLike(std::log(1.0), std::log(2.0)),
        0.19314718056,
        1e-10
    );
}

TEST(QLikeTest, ScaleInvariance) {
    EXPECT_NEAR(
        QLike(std::log(2.0), std::log(1.0)),
        QLike(std::log(20.0), std::log(10.0)),
        1e-10
    );
}

TEST(QLikeTest, NonNegativity) {
    for (double d = -10.0; d <= 10.0; d += 0.1) {
        EXPECT_GE(QLike(d, 0.0), 0.0);
    }
}

TEST(QLikeTest, NumericalStability) {
    double d = 1e-8;
    double expected = 0.5 * d * d;

    EXPECT_NEAR(
        QLike(d, 0.0),
        expected,
        1e-20
    );
}

TEST(QLikeTest, NegativeNearZero) {
    const double d = -1e-8;

    EXPECT_NEAR(
        QLike(d, 0.0),
        0.5 * d * d,
        1e-20
    );
}

TEST(QLikeTest, ExtremeOverprediction) {
    EXPECT_NEAR(
        QLike(-1000.0, 0.0),
        999.0,
        1e-10
    );
}

TEST(QLikeTest, ExtremeUnderprediction) {
    EXPECT_TRUE(
        std::isinf(QLike(1000.0, 0.0))
    );
}

TEST(TrailMeanTest, BasicMean) {
    std::vector<double> x = {1, 2, 3, 4, 5};

    EXPECT_DOUBLE_EQ(TrailMean(x, 4, 3), 4.0);
}

TEST(TrailMeanTest, SingleObservation) {
    std::vector<double> x = {1, 2, 3};

    EXPECT_DOUBLE_EQ(TrailMean(x, 2, 1), 3.0);
}

TEST(TrailMeanTest, EntireWindow) {
    std::vector<double> x = {1, 2, 3, 4, 5};

    EXPECT_DOUBLE_EQ(TrailMean(x, 4, 5), 3.0);
}

TEST(TrailMeanTest, InsufficientHistory) {
    std::vector<double> x = {1, 2, 3};

    EXPECT_TRUE(std::isnan(TrailMean(x, 1, 3)));
}

TEST(TrailMeanTest, NoLookAhead) {
    std::vector<double> x = {1, 2, 3, 100, 200};

    EXPECT_DOUBLE_EQ(TrailMean(x, 2, 3), 2.0);
}

TEST(TrailMeanTest, MissingObservation) {
    const double nan =
        std::numeric_limits<double>::quiet_NaN();

    std::vector<double> x = {1, nan, 3};

    EXPECT_TRUE(std::isnan(TrailMean(x, 2, 3)));
}

TEST(TrailMeanTest, NegativeObservations) {
    std::vector<double> x = {-3, -2, -1};

    EXPECT_DOUBLE_EQ(TrailMean(x, 2, 3), -2.0);
}

TEST(TrailMeanTest, ZeroLength) {
    std::vector<double> x = {1, 2, 3};

    EXPECT_TRUE(std::isnan(TrailMean(x, 2, 0)));
}

TEST(TrailMeanTest, OutOfBounds) {
    std::vector<double> x = {1, 2, 3};

    EXPECT_TRUE(std::isnan(TrailMean(x, 3, 2)));
}

TEST(TrailMeanTest, EmptyVector) {
    std::vector<double> x;

    EXPECT_TRUE(std::isnan(TrailMean(x, 0, 1)));
}

TEST(TrailMeanTest, InfiniteObservation) {
    const double inf =
        std::numeric_limits<double>::infinity();

    std::vector<double> x = {1, inf, 3};

    EXPECT_TRUE(std::isnan(TrailMean(x, 2, 3)));
}

TEST(HarRowTest, CorrectRegressors) {
    std::vector<double> x;

    for (int i = 1; i <= 22; ++i)
        x.push_back(static_cast<double>(i));

    double out[4] = {};

    ASSERT_TRUE(HarRow(x, 21, out));

    EXPECT_DOUBLE_EQ(out[0], 1.0);
    EXPECT_DOUBLE_EQ(out[1], 22.0);
    EXPECT_DOUBLE_EQ(out[2], 20.0);
    EXPECT_DOUBLE_EQ(out[3], 11.5);
}

TEST(HarRowTest, InsufficientHistory) {
    std::vector<double> x(21, 1.0);
    double out[4] = {};

    EXPECT_FALSE(HarRow(x, 20, out));
}

TEST(HarRowTest, NoLookAhead) {
    std::vector<double> x(22, 2.0);

    // Append extreme future observations.
    x.push_back(10000.0);
    x.push_back(20000.0);

    double out[4] = {};

    ASSERT_TRUE(HarRow(x, 21, out));

    EXPECT_DOUBLE_EQ(out[0], 1.0);
    EXPECT_DOUBLE_EQ(out[1], 2.0);
    EXPECT_DOUBLE_EQ(out[2], 2.0);
    EXPECT_DOUBLE_EQ(out[3], 2.0);
}

TEST(HarRowTest, MissingObservation) {
    std::vector<double> x(22, 1.0);

    x[0] = std::numeric_limits<double>::quiet_NaN();

    double out[4] = {};

    EXPECT_FALSE(HarRow(x, 21, out));
}

TEST(HarRowTest, OutOfBounds) {
    std::vector<double> x(22, 1.0);
    double out[4] = {};

    EXPECT_FALSE(HarRow(x, 22, out));
}

TEST(HarRowTest, EmptyVector) {
    std::vector<double> x;
    double out[4] = {};

    EXPECT_FALSE(HarRow(x, 0, out));
}

TEST(HarPredictTest, CorrectPrediction) {
    const double beta[4] = {0.5, 0.2, 0.3, 0.5};
    const double x[4] = {1.0, 22.0, 20.0, 11.5};

    EXPECT_NEAR(HarPredict(beta, x), 16.65, 1e-12);
}

TEST(HarPredictTest, ZeroCoefficients) {
    const double beta[4] = {0.0, 0.0, 0.0, 0.0};
    const double x[4] = {1.0, 22.0, 20.0, 11.5};

    EXPECT_DOUBLE_EQ(HarPredict(beta, x), 0.0);
}

TEST(HarPredictTest, InterceptOnly) {
    const double beta[4] = {2.5, 0.0, 0.0, 0.0};
    const double x[4] = {1.0, 22.0, 20.0, 11.5};

    EXPECT_DOUBLE_EQ(HarPredict(beta, x), 2.5);
}

TEST(HarPredictTest, NegativeCoefficients) {
    const double beta[4] = {1.0, -0.5, 0.25, -0.25};
    const double x[4] = {1.0, 4.0, 8.0, 12.0};

    EXPECT_DOUBLE_EQ(HarPredict(beta, x), -2.0);
}

TEST(HarPredictTest, DesignRowIntegration) {
    std::vector<double> logrv;

    for (int i = 1; i <= 22; ++i)
        logrv.push_back(static_cast<double>(i));

    double x[4] = {};
    const double beta[4] = {0.5, 0.2, 0.3, 0.5};

    ASSERT_TRUE(HarRow(logrv, 21, x));

    EXPECT_NEAR(HarPredict(beta, x), 16.65, 1e-12);
}

namespace {

std::vector<double> SyntheticRV() {
    std::vector<double> x(180);

    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = std::sin(0.31 * i)
             + 0.4 * std::cos(0.73 * i);
    }

    return x;
}

std::vector<double> SyntheticTarget(
    const std::vector<double>& x
) {
    std::vector<double> y(
        x.size(),
        std::numeric_limits<double>::quiet_NaN()
    );

    for (size_t t = 21; t < x.size(); ++t) {
        double weekly = 0.0;
        double monthly = 0.0;

        for (size_t j = 0; j < 5; ++j)
            weekly += x[t - j];

        for (size_t j = 0; j < 22; ++j)
            monthly += x[t - j];

        weekly /= 5.0;
        monthly /= 22.0;

        y[t] = 0.5
             + 0.2 * x[t]
             + 0.3 * weekly
             + 0.4 * monthly;
    }

    return y;
}

}

TEST(HarFitTest, RecoverKnownCoefficients) {
    const auto x = SyntheticRV();
    const auto y = SyntheticTarget(x);

    double beta[4] = {};

    ASSERT_TRUE(HarFit(x, y, 21, 160, beta));

    EXPECT_NEAR(beta[0], 0.5, 1e-9);
    EXPECT_NEAR(beta[1], 0.2, 1e-9);
    EXPECT_NEAR(beta[2], 0.3, 1e-9);
    EXPECT_NEAR(beta[3], 0.4, 1e-9);
}

TEST(HarFitTest, InsufficientObservations) {
    const auto x = SyntheticRV();
    const auto y = SyntheticTarget(x);

    double beta[4] = {};

    EXPECT_FALSE(HarFit(x, y, 21, 120, beta));
}

TEST(HarFitTest, MissingTarget) {
    const auto x = SyntheticRV();
    auto y = SyntheticTarget(x);

    y[40] = std::numeric_limits<double>::quiet_NaN();

    double beta[4] = {};

    ASSERT_TRUE(HarFit(x, y, 21, 160, beta));

    EXPECT_NEAR(beta[0], 0.5, 1e-9);
    EXPECT_NEAR(beta[1], 0.2, 1e-9);
    EXPECT_NEAR(beta[2], 0.3, 1e-9);
    EXPECT_NEAR(beta[3], 0.4, 1e-9);
}

TEST(HarFitTest, RankDeficientMatrix) {
    std::vector<double> x(180, 1.0);
    std::vector<double> y(180, 2.0);

    double beta[4] = {};

    EXPECT_FALSE(HarFit(x, y, 21, 160, beta));
}

TEST(HarFitTest, EmptyInput) {
    std::vector<double> x;
    std::vector<double> y;

    double beta[4] = {};

    EXPECT_FALSE(HarFit(x, y, 0, 0, beta));
}

TEST(HarFitTest, TargetOutOfBounds) {
    const auto x = SyntheticRV();
    std::vector<double> y(50, 1.0);

    double beta[4] = {};

    EXPECT_FALSE(HarFit(x, y, 21, 160, beta));
}

TEST(HarFitTest, ReversedInterval) {
    const auto x = SyntheticRV();
    const auto y = SyntheticTarget(x);

    double beta[4] = {};

    EXPECT_FALSE(HarFit(x, y, 160, 21, beta));
}

TEST(HarFitTest, PredictorOutOfBounds) {
    const auto x = SyntheticRV();
    const auto y = SyntheticTarget(x);

    double beta[4] = {};

    EXPECT_FALSE(HarFit(x, y, 21, 200, beta));
}

TEST(DMTest, KnownStatistic) {
    const std::vector<double> a = {1, 2, 3, 4, 5};
    const std::vector<double> b = {0, 0, 0, 0, 0};

    const auto r = DieboldMariano(a, b, 1);

    EXPECT_EQ(r.n, 5u);
    EXPECT_NEAR(r.stat, 4.242640687119286, 1e-10);
}

TEST(DMTest, KnownPValue) {
    const std::vector<double> a = {1, 2, 3, 4, 5};
    const std::vector<double> b = {0, 0, 0, 0, 0};

    const auto r = DieboldMariano(a, b, 1);

    EXPECT_NEAR(r.pvalue, 0.013235599563683, 1e-10);
}

TEST(DMTest, ModelSymmetry) {
    const std::vector<double> a = {1, 2, 3, 4, 5};
    const std::vector<double> b = {0, 0, 0, 0, 0};

    const auto ab = DieboldMariano(a, b, 1);
    const auto ba = DieboldMariano(b, a, 1);

    EXPECT_NEAR(ab.stat, -ba.stat, 1e-12);
    EXPECT_NEAR(ab.pvalue, ba.pvalue, 1e-12);
}

TEST(DMTest, ZeroMeanDifferential) {
    const std::vector<double> a = {1, 2, 3, 4, 5};
    const std::vector<double> b = {3, 3, 3, 3, 3};

    const auto r = DieboldMariano(a, b, 1);

    EXPECT_NEAR(r.stat, 0.0, 1e-12);
    EXPECT_NEAR(r.pvalue, 1.0, 1e-12);
}

TEST(DMTest, ScaleInvariance) {
    const std::vector<double> a = {1, 2, 3, 4, 5};
    const std::vector<double> b = {0, 0, 0, 0, 0};
    const std::vector<double> scaled = {10, 20, 30, 40, 50};

    const auto r1 = DieboldMariano(a, b, 1);
    const auto r2 = DieboldMariano(scaled, b, 1);

    EXPECT_NEAR(r1.stat, r2.stat, 1e-12);
    EXPECT_NEAR(r1.pvalue, r2.pvalue, 1e-12);
}

TEST(DMTest, OverlappingForecasts) {
    const std::vector<double> a = {1, 2, 3, 4, 5};
    const std::vector<double> b = {0, 0, 0, 0, 0};

    const auto r = DieboldMariano(a, b, 2);

    EXPECT_NEAR(r.stat, 2.777460299317654, 1e-10);
    EXPECT_NEAR(r.pvalue, 0.049948092252852, 1e-10);
}