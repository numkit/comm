// Analytical performance & SNR conversion metrics (qfunc, qfuncinv, marcumq, berawgn, noisebw, berconfint, convertSNR).

#include "comm_internal.hpp"
#include <numkit/comm.hpp>
#include <numkit/value/tensor_dispatch.hpp>
#include <stem/specfun.h>

namespace numkit::comm {

namespace {

bool isSnrModeName(keel::StringRef m) noexcept
{
    return m == "ebno" || m == "esno" || m == "snr";
}

stem::comm::SnrMode toSnrMode(keel::StringRef m) noexcept
{
    if (m == "ebno") return stem::comm::SnrMode::EbNo;
    if (m == "esno") return stem::comm::SnrMode::EsNo;
    return stem::comm::SnrMode::Snr;
}

} // namespace

Value qfunc(const Value &x, keel::Allocator *mr)
{
    const keel::usize n = x.numel();
    if (n == 0u) return Value::like(x, ValueType::DOUBLE, mr);
    if (x.isScalar()) return Value::scalar(stem::comm::qfunc(x.toScalar()), mr);
    Value out = Value::like(x, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    (void)stem::comm::qfunc_array(x.viewDouble(scratch), {out.doubleDataMut(), n});
    return out;
}

Value qfuncinv(const Value &y, keel::Allocator *mr)
{
    return unaryDouble(y, [](keel::f64 v) {
        if (!(v > 0.0 && v < 1.0)) return keel::Limits<keel::f64>::quiet_nan();
        return keel::sqrt(2.0) * stem::specfun::erfcinv(2.0 * v);
    }, mr);
}

Value marcumq(const Value &a, const Value &b, const Value &m, keel::Allocator *mr)
{
    const keel::i32 mVal = !m.isEmpty() ? keel::max(1, keel::as<keel::i32>(m.toScalar())) : 1;
    return elementwiseDouble(a, b, [mVal](keel::f64 av, keel::f64 bv) {
        return stem::specfun::marcumq(av, bv, mVal);
    }, mr);
}

Value berawgn(const Value &ebNo, const Value &modType, const Value &m, keel::ArrayRef<Value>,
              keel::Allocator *mr)
{
    const keel::String modStr = modType.isText() ? modType.toString() : keel::String();
    const keel::i32 mVal = keel::as<keel::i32>(m.toScalar());
    stem::comm::AwgnMod awgnMod = stem::comm::AwgnMod::Psk;
    bool valid = true;
    if (modStr == "psk") awgnMod = stem::comm::AwgnMod::Psk;
    else if (modStr == "qam") awgnMod = stem::comm::AwgnMod::Qam;
    else if (modStr == "pam") awgnMod = stem::comm::AwgnMod::Pam;
    else if (modStr == "fsk") awgnMod = stem::comm::AwgnMod::Fsk;
    else if (modStr == "dpsk") awgnMod = stem::comm::AwgnMod::Dpsk;
    else valid = false;

    const keel::usize n = ebNo.numel();
    Value out = Value::like(ebNo, ValueType::DOUBLE, mr);
    if (n == 0u) return out;
    if (!valid) {
        keel::fill_n(out.doubleDataMut(), n, keel::Limits<keel::f64>::quiet_nan());
        return out;
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    (void)stem::comm::ber_awgn_array(ebNo.viewDouble(scratch), awgnMod, mVal, {out.doubleDataMut(), n});
    return out;
}

Value noisebw(const Value &num, const Value &den, const Value &nSamp, const Value &fs,
              keel::Allocator *mr)
{
    const keel::i32 nVal = keel::as<keel::i32>(nSamp.toScalar());
    const keel::f64 fsVal = fs.toScalar();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto r = stem::comm::noise_bw(num.viewDouble(scratch), den.viewDouble(scratch), nVal, fsVal);
    return Value::scalar(r.is_ok() ? *r : keel::Limits<keel::f64>::quiet_nan(), mr);
}

void berconfint(const Value &numErrs, const Value &numBits, const Value &level,
                keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::f64 k = numErrs.toScalar();
    const keel::f64 n = numBits.toScalar();
    const keel::f64 lvl = !level.isEmpty() ? level.toScalar() : 0.95;
    if (!(n > 0.0))
        throw Error("berconfint: numBits must be positive", 0, 0, "berconfint", "", "numkit:berconfint:nbits");
    if (k < 0.0 || k > n)
        throw Error("berconfint: numErrs must satisfy 0 <= numErrs <= numBits", 0, 0, "berconfint", "", "numkit:berconfint:nerrs");
    if (!(lvl > 0.0 && lvl < 1.0))
        throw Error("berconfint: level must lie in (0, 1)", 0, 0, "berconfint", "", "numkit:berconfint:level");

    const keel::f64 ber = k / n;
    const keel::f64 alpha = 1.0 - lvl;
    const keel::f64 lo = (k == 0.0) ? 0.0 : stem::specfun::betaincinv(alpha * 0.5, k, n - k + 1.0);
    const keel::f64 hi = (k == n) ? 1.0 : stem::specfun::betaincinv(1.0 - alpha * 0.5, k + 1.0, n - k);

    if (!outs.empty()) outs[0] = Value::scalar(ber, mr);
    if (outs.size() >= 2u) {
        Value ci = Value::matrix(1, 2, ValueType::DOUBLE, mr);
        ci.doubleDataMut()[0] = lo;
        ci.doubleDataMut()[1] = hi;
        outs[1] = keel::move(ci);
    }
}

Value convertSNR(const Value &snrIn, const Value &inMode, keel::ArrayRef<Value> opts,
                 keel::Allocator *mr)
{
    if (!inMode.isText())
        throw Error("convertSNR: input 2 (inputmode) must be a string ('ebno', 'esno', or 'snr')",
                    0, 0, "convertSNR", "", "numkit:convertSNR:badInputMode");
    const keel::String rawIn = inMode.toString();
    const keel::String inLow = detail::toLowerAscii(rawIn);
    if (!isSnrModeName(inLow))
        throw Error(keel::format("convertSNR: input 2 (inputmode) must be 'ebno', 'esno', or 'snr' (got '{}')", rawIn),
                    0, 0, "convertSNR", "", "numkit:convertSNR:badInputMode");

    keel::String outLow("snr");
    keel::ArrayRef<Value> nvSlice = opts;
    keel::usize nvStartPos = 2u;
    if (!opts.empty() && opts[0].isText()) {
        const keel::String rawCand = opts[0].toString();
        const keel::String cand = detail::toLowerAscii(rawCand);
        if (isSnrModeName(cand)) {
            outLow = cand.clone();
            nvSlice = opts.slice(1u);
            nvStartPos = 3u;
        } else if (opts.size() == 1u) {
            throw Error(keel::format("convertSNR: input 3 (outputmode) must be 'ebno', 'esno', or 'snr' (got '{}')", rawCand),
                        0, 0, "convertSNR", "", "numkit:convertSNR:badOutputMode");
        }
    }

    if ((nvSlice.size() % 2u) != 0u)
        throw Error("convertSNR: Name-Value arguments must occur in pairs",
                    0, 0, "convertSNR", "", "numkit:convertSNR:unpairedNameValue");

    keel::i32 k = 1;
    if (!nvSlice.empty()) {
        argcheck::ArgParser parser(nvSlice, "convertSNR", nvStartPos + 1u);
        parser.forEachRawNvPair([&](keel::StringRef rawKey, const Value &val, keel::usize, keel::usize valPos) {
            const keel::String key = detail::toLowerAscii(rawKey);
            if (key == "bitspersymbol") {
                k = argcheck::expectedPositiveInteger(
                    argcheck::expectedReal(val, keel::as<keel::i32>(valPos), "BitsPerSymbol", "convertSNR"),
                    keel::as<keel::i32>(valPos), "BitsPerSymbol", "convertSNR");
            } else if (key == "codingrate" || key == "samplespersymbol" ||
                       key == "bandwidth" || key == "symbolrate") {
                (void)argcheck::expectedReal(val, keel::as<keel::i32>(valPos), rawKey, "convertSNR");
            } else {
                throw Error(keel::format("convertSNR: unknown parameter '{}'", rawKey),
                            0, 0, "convertSNR", "", "numkit:convertSNR:badParamName");
            }
        }, "numkit:convertSNR:badParamName");
    }

    if (inLow == outLow) return snrIn;
    const keel::usize n = snrIn.numel();
    Value out = Value::like(snrIn, ValueType::DOUBLE, mr);
    if (n == 0u) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    (void)stem::comm::convert_snr_array(snrIn.viewDouble(scratch), toSnrMode(inLow), toSnrMode(outLow),
                                        k, {out.doubleDataMut(), n});
    return out;
}

} // namespace numkit::comm
