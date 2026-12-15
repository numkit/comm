// Standalone C++ API tests for flattened `<numkit/comm.hpp>` without Engine.

#include <gtest/gtest.h>
#include <numkit/comm.hpp>
#include <numkit/sys/rng_context.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/object.hpp>

namespace {

using numkit::Value;
using numkit::ValueType;
namespace comm = numkit::comm;

Value makeRow(const keel::f64 *vals, keel::usize n)
{
    Value out = Value::matrix(1, n, ValueType::DOUBLE);
    for (keel::usize i = 0; i < n; ++i) out.dataMut<keel::f64>()[i] = vals[i];
    return out;
}

TEST(CommCppApiTest, ModulationRoundTrips)
{
    const keel::f64 symVals[] = {0.0, 1.0, 2.0, 3.0};
    const Value syms = makeRow(symVals, 4u);

    const Value pskTx = comm::pskmod(syms, Value::scalar(4.0));
    const Value pskRx = comm::pskdemod(pskTx, Value::scalar(4.0));
    for (keel::usize i = 0; i < 4u; ++i) EXPECT_DOUBLE_EQ(pskRx.data<keel::f64>()[i], symVals[i]);

    const Value qamTx = comm::qammod(syms, Value::scalar(16.0));
    const Value qamRx = comm::qamdemod(qamTx, Value::scalar(16.0));
    for (keel::usize i = 0; i < 4u; ++i) EXPECT_DOUBLE_EQ(qamRx.data<keel::f64>()[i], symVals[i]);

    const Value fskTx = comm::fskmod(syms, Value::scalar(4.0), Value::scalar(1.0), Value::scalar(8.0), Value::scalar(16.0));
    const Value fskRx = comm::fskdemod(fskTx, Value::scalar(4.0), Value::scalar(1.0), Value::scalar(8.0), Value::scalar(16.0));
    for (keel::usize i = 0; i < 4u; ++i) EXPECT_DOUBLE_EQ(fskRx.data<keel::f64>()[i], symVals[i]);

    const keel::f64 bitsVals[] = {1.0, 0.0, 1.0, 1.0};
    const Value bits = makeRow(bitsVals, 4u);
    auto [mskSig, txPh] = comm::mskmod<2>(bits, Value::scalar(4.0));
    auto [mskBits, rxPh] = comm::mskdemod<2>(mskSig, Value::scalar(4.0));
    EXPECT_DOUBLE_EQ(txPh.toScalar(), rxPh.toScalar());
    for (keel::usize i = 0; i < 4u; ++i) EXPECT_DOUBLE_EQ(mskBits.data<keel::f64>()[i], bitsVals[i]);
}

TEST(CommCppApiTest, ChannelAndRngContext)
{
    numkit::sys::RngContext rngA;
    rngA.seed(42u);
    numkit::sys::RngContext rngB;
    rngB.seed(42u);

    const keel::f64 xVals[] = {1.0, -1.0, 1.0, -1.0};
    const Value x = makeRow(xVals, 4u);
    const Value yA = comm::awgn(x, Value::scalar(12.0), Value::scalar(0.0), Value(), Value(), &rngA);
    const Value yB = comm::awgn(x, Value::scalar(12.0), Value::scalar(0.0), Value(), Value(), &rngB);
    ASSERT_EQ(yA.numel(), 4u);
    for (keel::usize i = 0; i < 4u; ++i) EXPECT_DOUBLE_EQ(yA.data<keel::f64>()[i], yB.data<keel::f64>()[i]);

    const Value r = comm::randerr(Value::scalar(4.0), Value::scalar(6.0), Value::scalar(2.0), Value::scalar(7.0));
    EXPECT_EQ(r.dims().rows(), 4u);
    EXPECT_EQ(r.dims().cols(), 6u);

    const Value qv = comm::qfunc(Value::scalar(0.0));
    EXPECT_NEAR(qv.toScalar(), 0.5, 1e-12);
    const Value qi = comm::qfuncinv(qv);
    EXPECT_NEAR(qi.toScalar(), 0.0, 1e-12);

    auto [ber, ci] = comm::berconfint<2>(Value::scalar(5.0), Value::scalar(100.0));
    EXPECT_NEAR(ber.toScalar(), 0.05, 1e-12);
    EXPECT_LT(ci.data<keel::f64>()[0], 0.05);
    EXPECT_GT(ci.data<keel::f64>()[1], 0.05);
}

TEST(CommCppApiTest, CodingAndSourceCoding)
{
    const keel::f64 msgVals[] = {1.0, 0.0, 1.0, 1.0};
    const Value msg = makeRow(msgVals, 4u);
    auto [code, added] = comm::encode<2>(msg, Value::scalar(7.0), Value::scalar(4.0));
    EXPECT_DOUBLE_EQ(added.toScalar(), 0.0);
    auto [decMsg, errCnt] = comm::decode<2>(code, Value::scalar(7.0), Value::scalar(4.0));
    EXPECT_DOUBLE_EQ(errCnt.toScalar(), 0.0);
    for (keel::usize i = 0; i < 4u; ++i) EXPECT_DOUBLE_EQ(decMsg.data<keel::f64>()[i], msgVals[i]);

    const keel::f64 gVals[] = {6.0, 7.0};
    const Value trellis = comm::poly2trellis(Value::scalar(3.0), makeRow(gVals, 2u));
    EXPECT_TRUE(comm::istrellis(trellis).toBool());
    const Value cConv = comm::convenc(msg, trellis);
    const Value cDec = comm::vitdec(cConv, trellis, Value::scalar(12.0),
                                    Value::fromString("trunc"), Value::fromString("hard"));
    for (keel::usize i = 0; i < 4u; ++i) EXPECT_DOUBLE_EQ(cDec.data<keel::f64>()[i], msgVals[i]);

    const keel::f64 partVals[] = {0.0};
    const keel::f64 cbVals[] = {-1.0, 1.0};
    const keel::f64 sigVals[] = {-0.5, 0.5, -0.2, 0.9};
    auto [idx, quantv, dist] = comm::quantiz<3>(makeRow(sigVals, 4u), makeRow(partVals, 1u), makeRow(cbVals, 2u));
    EXPECT_DOUBLE_EQ(idx.data<keel::f64>()[0], 0.0);
    EXPECT_DOUBLE_EQ(idx.data<keel::f64>()[1], 1.0);
    EXPECT_DOUBLE_EQ(quantv.data<keel::f64>()[2], -1.0);
    EXPECT_GT(dist.toScalar(), 0.0);
}

TEST(CommCppApiTest, SystemObjectConstructors)
{
    const Value bc = comm::barkerCode();
    EXPECT_EQ(numkit::objects::classNameRef(bc), "comm.BarkerCode");
    const Value awgnObj = comm::awgnChannel();
    EXPECT_EQ(numkit::objects::classNameRef(awgnObj), "comm.AWGNChannel");
    const Value syncObj = comm::symbolSynchronizer();
    EXPECT_EQ(numkit::objects::classNameRef(syncObj), "comm.SymbolSynchronizer");
}

} // namespace
