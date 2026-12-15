// toolboxes/comm/tests/cyclgen_test.cpp
//
// Regression guard for cyclgen (Error Correction Codes). Reference
// matrices from the MATLAB R2025b probe (cyclgen(7,[1 0 1 1])).

#include <numkit/comm.hpp>
#include <numkit/bundle/standard_engine.hpp>
#include <gtest/gtest.h>

using namespace numkit;

class CyclgenTest : public ::testing::Test
{
public:
    StandardEngine engine;
    void SetUp() override {}
    Value eval(const std::string &c) { return engine.eval(c); }
    double evalScalar(const std::string &c) { return eval(c).toScalar(); }
};

// Systematic (7,4) cyclic code from generator polynomial 1+x^2+x^3.
TEST_F(CyclgenTest, System74)
{
    eval("[h, g, k] = cyclgen(7, [1 0 1 1]);");
    EXPECT_DOUBLE_EQ(evalScalar("k"), 4.0);
    EXPECT_EQ(static_cast<int>(evalScalar("size(h,1)")), 3);
    EXPECT_EQ(static_cast<int>(evalScalar("size(g,1)")), 4);
    EXPECT_DOUBLE_EQ(evalScalar(
        "isequal(h, [1 0 0 1 1 1 0; 0 1 0 0 1 1 1; 0 0 1 1 1 0 1])"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar(
        "isequal(g, [1 0 1 1 0 0 0; 1 1 1 0 1 0 0; "
        "1 1 0 0 0 1 0; 0 1 1 0 0 0 1])"), 1.0);
    // Systematic: last k columns of g form I_k.
    EXPECT_DOUBLE_EQ(evalScalar("isequal(g(:,4:7), eye(4))"), 1.0);
    // Orthogonality.
    EXPECT_DOUBLE_EQ(evalScalar("all(all(mod(g*h',2) == 0))"), 1.0);
}

// Non-systematic form: cyclic shifts of the (reversed) parity / generator
// polynomials.
TEST_F(CyclgenTest, NonSystem74)
{
    eval("[h, g, k] = cyclgen(7, [1 0 1 1], 'nonsystem');");
    EXPECT_DOUBLE_EQ(evalScalar(
        "isequal(h, [1 1 1 0 1 0 0; 0 1 1 1 0 1 0; 0 0 1 1 1 0 1])"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar(
        "isequal(g, [1 0 1 1 0 0 0; 0 1 0 1 1 0 0; "
        "0 0 1 0 1 1 0; 0 0 0 1 0 1 1])"), 1.0);
    // Each generator row is the previous one cyclically shifted right.
    EXPECT_DOUBLE_EQ(evalScalar("all(all(mod(g*h',2) == 0))"), 1.0);
}

TEST_F(CyclgenTest, Errors)
{
    // generator polynomial that does not divide x^7-1
    EXPECT_ANY_THROW(eval("cyclgen(7, [1 1 1]);"));
}

// Direct C++ API.
TEST_F(CyclgenTest, PublicApi)
{
    eval("p = [1 0 1 1];");
    auto [h, g, k] = comm::cyclgen<3>(Value::scalar(7.0), *engine.getVariable("p"),
                                      Value::fromString("system"), engine.allocator());
    EXPECT_DOUBLE_EQ(k.toScalar(), 4.0);
    ASSERT_EQ(h.dims().rows(), 3u);
    ASSERT_EQ(h.dims().cols(), 7u);
    ASSERT_EQ(g.dims().rows(), 4u);
    // h(1,1) = 1 (identity block start)
    EXPECT_DOUBLE_EQ(h.data<keel::f64>()[0], 1.0);
}
