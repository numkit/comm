// Channel models (awgn, wgn, bsc, fading), RF impairments, and plots.

#include "comm_internal.hpp"
#include <numkit/comm.hpp>

namespace numkit::comm {

Value awgn(const Value &x, const Value &snr, const Value &sigPower, const Value &powerType,
           const Value &stateVal, ops::RngContext *rng, keel::Allocator *mr)
{
    const keel::f64 snrDb = argcheck::expectedReal(snr, 2, "snr", "awgn");
    keel::f64 sigPowDb = 0.0;
    if (!sigPower.isEmpty()) {
        sigPowDb = detail::isText(sigPower)
            ? -1e10
            : argcheck::expectedReal(sigPower, 3, "sigpower", "awgn");
    }
    if (detail::isText(powerType) && !stateVal.isEmpty())
        throw Error("awgn: powertype must be the last input argument",
                    0, 0, "awgn", "", "numkit:awgn:powerTypeMustBeLast");

    const bool isComplex = (x.type() == ValueType::COMPLEX);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::f64 sigPow = 1.0;
    if (sigPowDb < -1e9) {
        sigPow = isComplex ? stem::comm::avg_power_complex(x.viewComplex(scratch))
                           : stem::comm::avg_power_real(x.viewDouble(scratch));
    } else {
        sigPow = keel::pow(10.0, sigPowDb / 10.0);
    }
    if (sigPow <= 0.0) sigPow = 1.0;

    const keel::f64 noisePow = sigPow / keel::pow(10.0, snrDb / 10.0);
    const keel::f64 sigma = keel::sqrt(isComplex ? (noisePow * 0.5) : noisePow);
    const keel::usize n = x.numel();
    Value out = isComplex
        ? (x.isScalar() ? Value::matrix(1, 1, ValueType::COMPLEX, mr) : ops::createLike(x, ValueType::COMPLEX, mr))
        : (x.isScalar() ? Value::matrix(1, 1, ValueType::DOUBLE, mr) : ops::createLike(x, ValueType::DOUBLE, mr));
    if (n == 0u) return out;

    auto &rngCtx = detail::resolveRng(rng);
    if (isComplex) {
        keel::MutArrayRef<keel::c64> od(out.complexDataMut(), n);
        rngCtx.fillComplexNormal(od, sigma);
        keel::vmath::add(x.viewComplex(scratch), keel::ArrayRef<keel::c64>(od.data(), n), od);
    } else {
        keel::MutArrayRef<keel::f64> od(out.doubleDataMut(), n);
        rngCtx.fillNormal(od, sigma);
        keel::vmath::add(x.viewDouble(scratch), keel::ArrayRef<keel::f64>(od.data(), n), od);
    }
    return out;
}

Value wgn(const Value &m, const Value &n, const Value &p, const Value &arg4,
          const Value &arg5, const Value &arg6, const Value &arg7,
          ops::RngContext *rng, keel::Allocator *mr)
{
    const keel::usize rows = keel::as<keel::usize>(keel::as<keel::i32>(m.toScalar()));
    const keel::usize cols = keel::as<keel::usize>(keel::as<keel::i32>(n.toScalar()));
    const keel::f64 pVal = p.toScalar();
    keel::String powType("dBW");
    bool complexOut = false;
    auto absorbFlag = [&](const Value &v) {
        if (!detail::isText(v)) return;
        const keel::String s = v.toString();
        if (s == "dBW" || s == "dBm" || s == "linear") powType = s.clone();
        else if (s == "complex") complexOut = true;
        else if (s == "real") complexOut = false;
    };
    absorbFlag(arg4);
    absorbFlag(arg5);
    absorbFlag(arg6);
    absorbFlag(arg7);

    keel::f64 powerLin = 0.0;
    if (powType == "linear") powerLin = pVal;
    else if (powType == "dBm") powerLin = keel::pow(10.0, (pVal - 30.0) / 10.0);
    else powerLin = keel::pow(10.0, pVal / 10.0);
    if (powerLin < 0.0) powerLin = 0.0;

    const keel::f64 sigma = keel::sqrt(complexOut ? (powerLin * 0.5) : powerLin);
    const keel::usize total = rows * cols;
    auto &rngCtx = detail::resolveRng(rng);
    if (complexOut) {
        Value out = Value::matrix(rows, cols, ValueType::COMPLEX, mr);
        if (total > 0u) rngCtx.fillComplexNormal({out.complexDataMut(), total}, sigma);
        return out;
    }
    Value out = Value::matrix(rows, cols, ValueType::DOUBLE, mr);
    if (total > 0u) rngCtx.fillNormal({out.doubleDataMut(), total}, sigma);
    return out;
}

Value bsc(const Value &data, const Value &p, const Value &, ops::RngContext *rng, keel::Allocator *mr)
{
    const keel::f64 pVal = p.toScalar();
    if (pVal < 0.0 || pVal > 1.0)
        throw Error("bsc: p must be in [0, 1]", 0, 0, "bsc", "", "numkit:bsc:badp");
    const keel::usize n = data.numel();
    Value out = data.isScalar() ? Value::matrix(1, 1, ValueType::DOUBLE, mr)
                                : ops::createLike(data, ValueType::DOUBLE, mr);
    if (n == 0u) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> uniforms(n, 0.0, scratch.allocator());
    detail::resolveRng(rng).fillUniform(uniforms.as_mut_ref());
    (void)stem::comm::apply_bsc(data.viewDouble(scratch), uniforms.as_ref(), pVal,
                                {out.doubleDataMut(), n});
    return out;
}

Value rayleighchan(const Value &x, ops::RngContext *rng, keel::Allocator *mr)
{
    const keel::usize n = x.numel();
    Value y = Value::matrix(x.dims().rows(), x.dims().cols(), ValueType::COMPLEX, mr);
    if (n == 0u) return y;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::MutArrayRef<keel::c64> yd(y.complexDataMut(), n);
    detail::resolveRng(rng).fillRayleighCN01(yd);
    keel::vmath::mul(keel::ArrayRef<keel::c64>(yd.data(), n), x.viewComplex(scratch), yd);
    return y;
}

Value ricianchan(const Value &x, const Value &k, ops::RngContext *rng, keel::Allocator *mr)
{
    const keel::f64 kVal = k.toScalar();
    if (kVal < 0.0)
        throw Error("ricianchan: K-factor must be >= 0", 0, 0, "ricianchan", "", "numkit:ricianchan:K");
    const keel::usize n = x.numel();
    Value y = Value::matrix(x.dims().rows(), x.dims().cols(), ValueType::COMPLEX, mr);
    if (n == 0u) return y;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::c64> cn01(n, keel::c64(0.0, 0.0), scratch.allocator());
    detail::resolveRng(rng).fillRayleighCN01(cn01.as_mut_ref());
    (void)stem::comm::apply_rician_fade(x.viewComplex(scratch), cn01.as_ref(), kVal,
                                        {y.complexDataMut(), n});
    return y;
}

Value iqimbal(const Value &x, const Value &ampImb, const Value &phImb, keel::Allocator *mr)
{
    if (!x.isNumeric())
        throw Error("iqimbal: input 1 (x) must be numeric.", 0, 0, "iqimbal", "", "numkit:iqimbal:invalidInput");
    const keel::f64 ampDb = argcheck::expectedReal(ampImb, 2, "ampImb", "iqimbal");
    const keel::f64 phDeg = !phImb.isEmpty() ? argcheck::expectedReal(phImb, 3, "phImb", "iqimbal") : 0.0;
    const keel::usize n = x.numel();
    Value y = Value::matrix(x.dims().rows(), x.dims().cols(), ValueType::COMPLEX, mr);
    if (n == 0u) return y;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    (void)stem::comm::iq_imbalance(x.viewComplex(scratch), ampDb, phDeg, {y.complexDataMut(), n});
    return y;
}

Value eyediagram(const Value &x, const Value &nVal, const Value &periodVal, const Value &offsetVal,
                 const Value &, const Value &, PluginContext *ctx, keel::Allocator *mr)
{
    if (!x.isNumeric() || x.isEmpty())
        throw Error("eyediagram: input 1 (x) must be a nonempty numeric array.",
                    0, 0, "eyediagram", "", "numkit:eyediagram:invalidInput");
    const keel::i32 nSigned = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(nVal, 2, "n", "eyediagram"), 2, "n", "eyediagram");
    const keel::usize n = keel::as<keel::usize>(nSigned);
    const keel::f64 period = periodVal.isScalar() ? periodVal.toScalar() : 1.0;
    const keel::usize offset = offsetVal.isScalar()
        ? keel::as<keel::usize>(keel::max(0, detail::roundI32(offsetVal.toScalar()))) : 0u;

    Value figOut[1];
    (void)detail::callPlotExt(ctx, "figure", {}, 1u, keel::MutArrayRef<Value>(figOut, 1u));

    const keel::usize total = x.numel();
    const keel::usize nTraces = (total > offset) ? ((total - offset) / n) : 0u;
    if (nTraces > 0u && ctx != nullptr) {
        Value tVec = Value::matrix(n, 1, ValueType::DOUBLE, mr);
        Value yMat = Value::matrix(n, nTraces, ValueType::DOUBLE, mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        (void)stem::comm::eyediagram_traces(
            x.viewComplex(scratch), n, period, offset,
            {tVec.doubleDataMut(), n},
            keel::MutMatRef<keel::f64>({yMat.doubleDataMut(), n * nTraces}, n, nTraces));
        Value dummy[1];
        Value plotArgs[2] = {tVec, yMat};
        Value titleArg[1] = {Value::fromString("Eye Diagram", mr)};
        Value xlArg[1] = {Value::fromString("Time", mr)};
        Value ylArg[1] = {Value::fromString("Amplitude", mr)};
        (void)detail::callPlotExt(ctx, "plot", {plotArgs, 2u}, 0u, {dummy, 1u});
        (void)detail::callPlotExt(ctx, "title", {titleArg, 1u}, 0u, {dummy, 1u});
        (void)detail::callPlotExt(ctx, "xlabel", {xlArg, 1u}, 0u, {dummy, 1u});
        (void)detail::callPlotExt(ctx, "ylabel", {ylArg, 1u}, 0u, {dummy, 1u});
    }
    return figOut[0];
}

Value scatterplot(const Value &x, const Value &nVal, const Value &offsetVal,
                  const Value &plotStrVal, const Value &hVal, PluginContext *ctx,
                  keel::Allocator *mr)
{
    if (!x.isNumeric())
        throw Error("scatterplot: input 1 (x) must be numeric.",
                    0, 0, "scatterplot", "", "numkit:scatterplot:invalidInput");
    const keel::usize n = nVal.isScalar()
        ? keel::as<keel::usize>(keel::max(1, detail::roundI32(nVal.toScalar()))) : 1u;
    const keel::usize offset = offsetVal.isScalar()
        ? keel::as<keel::usize>(keel::max(0, detail::roundI32(offsetVal.toScalar()))) : 0u;
    const keel::String plotStr = detail::isText(plotStrVal) ? plotStrVal.toString() : keel::String::from("b.");

    Value figOut[1];
    if (hVal.isObject()) {
        figOut[0] = hVal;
        Value fargs[1] = {hVal};
        Value dummy[1];
        (void)detail::callPlotExt(ctx, "figure", {fargs, 1u}, 0u, {dummy, 1u});
    } else {
        (void)detail::callPlotExt(ctx, "figure", {}, 1u, {figOut, 1u});
    }

    if (ctx != nullptr) {
        const keel::usize total = x.numel();
        const keel::usize count = (total > offset) ? ((total - offset + n - 1u) / n) : 0u;
        Value re = Value::matrix(count, 1, ValueType::DOUBLE, mr);
        Value im = Value::matrix(count, 1, ValueType::DOUBLE, mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        if (count > 0u) {
            (void)stem::comm::scatterplot_decimate(
                x.viewComplex(scratch), n, offset, {re.doubleDataMut(), count}, {im.doubleDataMut(), count});
        }
        Value dummy[1];
        Value plotArgs[3] = {re, im, Value::fromString(plotStr, mr)};
        Value titleArg[1] = {Value::fromString("Scatter plot", mr)};
        Value xlArg[1] = {Value::fromString("In-Phase", mr)};
        Value ylArg[1] = {Value::fromString("Quadrature", mr)};
        (void)detail::callPlotExt(ctx, "plot", {plotArgs, 3u}, 0u, {dummy, 1u});
        (void)detail::callPlotExt(ctx, "title", {titleArg, 1u}, 0u, {dummy, 1u});
        (void)detail::callPlotExt(ctx, "xlabel", {xlArg, 1u}, 0u, {dummy, 1u});
        (void)detail::callPlotExt(ctx, "ylabel", {ylArg, 1u}, 0u, {dummy, 1u});
    }
    return figOut[0];
}

} // namespace numkit::comm
