// Channel models (awgn, wgn, bsc, fading), RF impairments, and plots.

#include "comm_internal.hpp"
#include <numkit/comm.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::comm {

Value awgn(const Value &x, const Value &snr, const Value &sigPower, const Value &powerType,
           const Value &stateVal, sys::RngContext *rng, keel::Allocator *mr)
{
    if (!x.isNumeric())
        throw Error("awgn: input signal x must be numeric", 0, 0, "awgn", "", "numkit:awgn:x");
    const keel::f64 snrVal = argcheck::expectedReal(snr, 2, "snr", "awgn");
    bool isLinear = false;
    bool hasSeed = false;
    keel::u64 seedVal = 0ULL;
    auto parsePowTypeStr = [&](const Value &pv) {
        const keel::String low = detail::toLowerAscii(pv.toString());
        if (low == "db") isLinear = false;
        else if (low == "linear") isLinear = true;
        else throw Error("awgn: powertype must be 'dB' or 'linear'", 0, 0, "awgn", "", "numkit:awgn:badPowType");
    };
    if (powerType.isText()) {
        if (!stateVal.isEmpty())
            throw Error("awgn: powertype must be the last input argument",
                        0, 0, "awgn", "", "numkit:awgn:powerTypeMustBeLast");
        parsePowTypeStr(powerType);
    } else {
        if (!powerType.isEmpty()) {
            seedVal = keel::as<keel::u64>(detail::nonNegInt(powerType, 4, "state", "awgn"));
            hasSeed = true;
        }
        if (!stateVal.isEmpty()) {
            if (!stateVal.isText())
                throw Error("awgn: powertype must be 'dB' or 'linear'", 0, 0, "awgn", "", "numkit:awgn:badPowType");
            parsePowTypeStr(stateVal);
        }
    }
    if (isLinear && (!keel::is_finite(snrVal) || !(snrVal > 0.0)))
        throw Error("awgn: SNR must be positive in linear mode", 0, 0, "awgn", "", "numkit:awgn:negSnr");

    const bool isComplex = x.isComplex();
    const bool isSingle = detail::isSinglePrecision(x);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::f64 sigPowLin = 1.0;
    if (sigPower.isText()) {
        if (!sigPower.toString().equals_ignore_ascii_case("measured"))
            throw Error("awgn: sigpower string must be 'measured'", 0, 0, "awgn", "", "numkit:awgn:badSigPow");
        sigPowLin = isComplex ? stem::comm::avg_power_complex(coerce::viewComplex(x, scratch))
                              : stem::comm::avg_power_real(coerce::viewDouble(x, scratch));
    } else if (!sigPower.isEmpty()) {
        const keel::f64 sp = argcheck::expectedReal(sigPower, 3, "sigpower", "awgn");
        if (isLinear && (!keel::is_finite(sp) || sp < 0.0))
            throw Error("awgn: signal power must be non-negative in linear mode", 0, 0, "awgn", "", "numkit:awgn:negSigPow");
        sigPowLin = isLinear ? sp : stem::comm::db_to_linear_power(sp, false);
    }

    const keel::f64 snrLin = isLinear ? snrVal : stem::comm::db_to_linear_power(snrVal, false);
    const keel::f64 noisePow = (snrLin > 0.0) ? (sigPowLin / snrLin) : 0.0;
    const keel::f64 sigma = keel::sqrt(isComplex ? (noisePow * 0.5) : noisePow);
    const keel::usize n = x.numel();
    Value out = isComplex
        ? (x.isScalar() ? Value::matrix(1, 1, ValueType::COMPLEX, mr) : numkit::createLike(x, ValueType::COMPLEX, mr))
        : (x.isScalar() ? Value::matrix(1, 1, ValueType::DOUBLE, mr) : numkit::createLike(x, ValueType::DOUBLE, mr));
    if (n > 0u) {
        sys::RngContext localRng;
        if (hasSeed) localRng.seed(seedVal);
        auto &rngCtx = hasSeed ? localRng : detail::resolveRng(rng);
        if (isComplex) {
            keel::MutArrayRef<keel::c64> od(out.dataMut<keel::c64>(), n);
            rngCtx.fillComplexNormal(od, sigma);
            keel::vmath::add(coerce::viewComplex(x, scratch), keel::ArrayRef<keel::c64>(od.data(), n), od);
        } else {
            keel::MutArrayRef<keel::f64> od(out.dataMut<keel::f64>(), n);
            rngCtx.fillNormal(od, sigma);
            keel::vmath::add(coerce::viewDouble(x, scratch), keel::ArrayRef<keel::f64>(od.data(), n), od);
        }
    }
    if (!isSingle) return out;
    return detail::castOutputDataType(out, isComplex ? ValueType::COMPLEX_SINGLE : ValueType::SINGLE, mr);
}

Value wgn(const Value &m, const Value &n, const Value &p, const Value &arg4,
          const Value &arg5, const Value &arg6, const Value &arg7,
          sys::RngContext *rng, keel::Allocator *mr)
{
    const keel::usize rows = detail::nonNegInt(m, 1, "m", "wgn");
    const keel::usize cols = detail::nonNegInt(n, 2, "n", "wgn");
    const keel::f64 pVal = argcheck::expectedReal(p, 3, "p", "wgn");

    keel::String powType("dbw");
    bool complexOut = false;
    keel::f64 imp = 1.0;
    keel::u64 seedVal = 0ULL;
    bool hasSeed = false;
    keel::i32 numIdx = 0;
    auto absorbArg = [&](const Value &v, keel::i32 pos) {
        if (v.isEmpty()) return;
        if (v.isText()) {
            const keel::String s = detail::toLowerAscii(v.toString());
            if (s == "dbw" || s == "dbm" || s == "linear") powType = s.clone();
            else if (s == "complex") complexOut = true;
            else if (s == "real") complexOut = false;
            else throw Error(keel::format("wgn: unrecognized option '{}'", v.toString()),
                             0, 0, "wgn", "", "numkit:wgn:badFlag");
            return;
        }
        if (numIdx == 0) {
            imp = argcheck::expectedReal(v, pos, "imp", "wgn");
            ++numIdx;
        } else if (numIdx == 1) {
            seedVal = keel::as<keel::u64>(detail::nonNegInt(v, pos, "randstate", "wgn"));
            hasSeed = true;
            ++numIdx;
        } else {
            throw Error("wgn: too many numeric arguments", 0, 0, "wgn", "", "numkit:wgn:nargin");
        }
    };
    absorbArg(arg4, 4);
    absorbArg(arg5, 5);
    absorbArg(arg6, 6);
    absorbArg(arg7, 7);

    const auto sigRes = stem::comm::wgn_noise_sigma_ex(
        pVal, imp, powType == "dbm", powType == "linear", complexOut);
    if (!sigRes.is_ok())
        throw Error("wgn: invalid power or load impedance", 0, 0, "wgn", "", "numkit:wgn:invalidParam");
    const keel::f64 sigma = *sigRes;
    const keel::usize total = rows * cols;
    sys::RngContext localRng;
    if (hasSeed) localRng.seed(seedVal);
    auto &rngCtx = hasSeed ? localRng : detail::resolveRng(rng);
    if (complexOut) {
        Value out = Value::matrix(rows, cols, ValueType::COMPLEX, mr);
        if (total > 0u) rngCtx.fillComplexNormal({out.dataMut<keel::c64>(), total}, sigma);
        return out;
    }
    Value out = Value::matrix(rows, cols, ValueType::DOUBLE, mr);
    if (total > 0u) rngCtx.fillNormal({out.dataMut<keel::f64>(), total}, sigma);
    return out;
}

void bsc(const Value &data, const Value &p, const Value &state, sys::RngContext *rng,
         keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!data.isNumeric() && !data.isLogical())
        throw Error("bsc: data must be numeric or logical binary array", 0, 0, "bsc", "", "numkit:bsc:data");
    if (data.isComplex())
        throw Error("bsc: data must be real", 0, 0, "bsc", "", "numkit:bsc:data");
    const keel::f64 pVal = argcheck::expectedReal(p, 2, "p", "bsc");
    if (!keel::is_finite(pVal) || pVal < 0.0 || pVal > 1.0)
        throw Error("bsc: p must be in [0, 1]", 0, 0, "bsc", "", "numkit:bsc:badp");

    bool hasSeed = false;
    keel::u32 seedVal = 0u;
    if (!state.isEmpty()) {
        seedVal = keel::as<keel::u32>(detail::nonNegInt(state, 3, "state", "bsc"));
        hasSeed = true;
    }

    const ValueType outTy = data.isLogical() ? ValueType::LOGICAL : ValueType::DOUBLE;
    const keel::usize n = data.numel();
    if (n == 0u) {
        if (!outs.empty()) outs[0] = Value::like(data, outTy, mr);
        if (outs.size() >= 2u) outs[1] = Value::like(data, ValueType::DOUBLE, mr);
        return;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> uniforms(n, 0.0, scratch.allocator());
    if (hasSeed) sys::RngContext::fillRes53Seeded(seedVal, uniforms.as_mut_ref());
    else detail::resolveRng(rng).fillUniform(uniforms.as_mut_ref());

    keel::Array<keel::f64> outData(n, 0.0, scratch.allocator());
    keel::Array<keel::f64> outErr(outs.size() >= 2u ? n : 0u, 0.0, scratch.allocator());
    detail::throwIfErr(
        stem::comm::apply_bsc_ex(coerce::viewDouble(data, scratch), uniforms.as_ref(), pVal,
                                 outData.as_mut_ref(), outErr.as_mut_ref()),
        "bsc", "numkit:bsc:nonBinary", "bsc: data elements must be 0 or 1");
    if (!outs.empty()) outs[0] = fromBuffer(data.dims(), outData.as_ref(), outTy, mr);
    if (outs.size() >= 2u) outs[1] = fromBuffer(data.dims(), outErr.as_ref(), ValueType::DOUBLE, mr);
}

Value rayleighchan(const Value &x, sys::RngContext *rng, keel::Allocator *mr)
{
    const keel::usize n = x.numel();
    Value y = Value::matrix(x.dims().rows(), x.dims().cols(), ValueType::COMPLEX, mr);
    if (n == 0u) return y;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::MutArrayRef<keel::c64> yd(y.dataMut<keel::c64>(), n);
    detail::resolveRng(rng).fillRayleighCN01(yd);
    keel::vmath::mul(keel::ArrayRef<keel::c64>(yd.data(), n), coerce::viewComplex(x, scratch), yd);
    return y;
}

Value ricianchan(const Value &x, const Value &k, sys::RngContext *rng, keel::Allocator *mr)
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
    keel::discard(stem::comm::apply_rician_fade(coerce::viewComplex(x, scratch), cn01.as_ref(), kVal,
                                        {y.dataMut<keel::c64>(), n}));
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
    keel::discard(stem::comm::iq_imbalance(coerce::viewComplex(x, scratch), ampDb, phDeg, {y.dataMut<keel::c64>(), n}));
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
    keel::discard(detail::callPlotExt(ctx, "figure", {}, 1u, keel::MutArrayRef<Value>(figOut, 1u)));

    const keel::usize total = x.numel();
    const keel::usize nTraces = (total > offset) ? ((total - offset) / n) : 0u;
    if (nTraces > 0u && ctx != nullptr) {
        Value tVec = Value::matrix(n, 1, ValueType::DOUBLE, mr);
        Value yMat = Value::matrix(n, nTraces, ValueType::DOUBLE, mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::discard(stem::comm::eyediagram_traces(
            coerce::viewComplex(x, scratch), n, period, offset,
            {tVec.dataMut<keel::f64>(), n},
            keel::MutMatRef<keel::f64>({yMat.dataMut<keel::f64>(), n * nTraces}, n, nTraces)));
        Value dummy[1];
        Value plotArgs[2] = {tVec, yMat};
        Value titleArg[1] = {Value::fromString("Eye Diagram", mr)};
        Value xlArg[1] = {Value::fromString("Time", mr)};
        Value ylArg[1] = {Value::fromString("Amplitude", mr)};
        keel::discard(detail::callPlotExt(ctx, "plot", {plotArgs, 2u}, 0u, {dummy, 1u}));
        keel::discard(detail::callPlotExt(ctx, "title", {titleArg, 1u}, 0u, {dummy, 1u}));
        keel::discard(detail::callPlotExt(ctx, "xlabel", {xlArg, 1u}, 0u, {dummy, 1u}));
        keel::discard(detail::callPlotExt(ctx, "ylabel", {ylArg, 1u}, 0u, {dummy, 1u}));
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
    const keel::String plotStr = plotStrVal.isText() ? plotStrVal.toString() : keel::String::from("b.");

    Value figOut[1];
    if (hVal.isObject()) {
        figOut[0] = hVal;
        Value fargs[1] = {hVal};
        Value dummy[1];
        keel::discard(detail::callPlotExt(ctx, "figure", {fargs, 1u}, 0u, {dummy, 1u}));
    } else {
        keel::discard(detail::callPlotExt(ctx, "figure", {}, 1u, {figOut, 1u}));
    }

    if (ctx != nullptr) {
        const keel::usize total = x.numel();
        const keel::usize count = (total > offset) ? ((total - offset + n - 1u) / n) : 0u;
        Value re = Value::matrix(count, 1, ValueType::DOUBLE, mr);
        Value im = Value::matrix(count, 1, ValueType::DOUBLE, mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        if (count > 0u) {
            keel::discard(stem::comm::scatterplot_decimate(
                coerce::viewComplex(x, scratch), n, offset, {re.dataMut<keel::f64>(), count}, {im.dataMut<keel::f64>(), count}));
        }
        Value dummy[1];
        Value plotArgs[3] = {re, im, Value::fromString(plotStr, mr)};
        Value titleArg[1] = {Value::fromString("Scatter plot", mr)};
        Value xlArg[1] = {Value::fromString("In-Phase", mr)};
        Value ylArg[1] = {Value::fromString("Quadrature", mr)};
        keel::discard(detail::callPlotExt(ctx, "plot", {plotArgs, 3u}, 0u, {dummy, 1u}));
        keel::discard(detail::callPlotExt(ctx, "title", {titleArg, 1u}, 0u, {dummy, 1u}));
        keel::discard(detail::callPlotExt(ctx, "xlabel", {xlArg, 1u}, 0u, {dummy, 1u}));
        keel::discard(detail::callPlotExt(ctx, "ylabel", {ylArg, 1u}, 0u, {dummy, 1u}));
    }
    return figOut[0];
}

} // namespace numkit::comm
