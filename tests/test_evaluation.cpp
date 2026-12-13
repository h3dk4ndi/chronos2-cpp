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