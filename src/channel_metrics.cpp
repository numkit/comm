// Analytical performance & SNR conversion metrics (qfunc, qfuncinv, marcumq, berawgn, noisebw, berconfint, convertSNR).

#include "comm_internal.hpp"
#include <numkit/comm.hpp>
#include <numkit/value/tensor_dispatch.hpp>
#include <numkit/value/coercions.hpp>
#include <stem/specfun.h>

namespace numkit::comm {

namespace {

bool isSnrModeName(keel::StringRef m) noexcept
{
    return m == "ebno" || m == "esno" || m == "snr" || m == "snrsc";
}

stem::comm::SnrModeEx toSnrMode(keel::StringRef m) noexcept
{
    if (m == "ebno") return stem::comm::SnrModeEx::EbNo;
    if (m == "esno") return stem::comm::SnrModeEx::EsNo;
    if (m == "snrsc") return stem::comm::SnrModeEx::SnrSc;
    return stem::comm::SnrModeEx::Snr;
}

bool parseBoolFlag(const Value &v, keel::StringRef posFlag, keel::StringRef negFlag,
                   keel::StringRef fn, keel::StringRef msg)
{
    if (!v.isText()) throw Error(msg, 0, 0, fn, "", keel::format("numkit:{}:flag", fn));
    const keel::String low = detail::toLowerAscii(v.toString());
    if (low == posFlag) return true;
    if (low == negFlag) return false;
    throw Error(msg, 0, 0, fn, "", keel::format("numkit:{}:flag", fn));
}

} // namespace

Value qfunc(const Value &x, keel::Allocator *mr)
{
    if (!x.isNumeric() || x.isComplex())
        throw Error("qfunc: input must be a real numeric array", 0, 0, "qfunc", "", "numkit:qfunc:real");
    const ValueType outTy = detail::isSinglePrecision(x) ? ValueType::SINGLE : ValueType::DOUBLE;
    const keel::usize n = x.numel();
    if (n == 0u) return Value::like(x, outTy, mr);
    Value out = Value::like(x, ValueType::DOUBLE, mr);
    if (x.isScalar()) {
        out.dataMut<keel::f64>()[0] = stem::comm::qfunc(x.toScalar());
    } else {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::discard(stem::comm::qfunc_array(coerce::viewDouble(x, scratch), {out.dataMut<keel::f64>(), n}));
    }
    return (outTy == ValueType::SINGLE) ? detail::castOutputDataType(out, ValueType::SINGLE, mr) : out;
}

Value qfuncinv(const Value &y, keel::Allocator *mr)
{
    if (!y.isNumeric() || y.isComplex())
        throw Error("qfuncinv: input must be a real numeric array", 0, 0, "qfuncinv", "", "numkit:qfuncinv:real");
    Value out = unaryDouble(y, [](keel::f64 v) {
        if (v == 0.0) return keel::Limits<keel::f64>::infinity();
        if (v == 1.0) return -keel::Limits<keel::f64>::infinity();
        if (!(v > 0.0 && v < 1.0)) return keel::Limits<keel::f64>::quiet_nan();
        return keel::sqrt(2.0) * stem::specfun::erfcinv(2.0 * v);
    }, mr);
    return detail::isSinglePrecision(y) ? detail::castOutputDataType(out, ValueType::SINGLE, mr) : out;
}

Value marcumq(const Value &a, const Value &b, const Value &m, keel::Allocator *mr)
{
    if (!a.isNumeric() || a.isComplex() || !b.isNumeric() || b.isComplex())
        throw Error("marcumq: a and b must be real numeric arrays", 0, 0, "marcumq", "", "numkit:marcumq:real");
    const keel::i32 mVal = !m.isEmpty()
        ? argcheck::expectedPositiveInteger(argcheck::expectedReal(m, 3, "m", "marcumq"), 3, "m", "marcumq")
        : 1;
    return elementwiseDouble(a, b, [mVal](keel::f64 av, keel::f64 bv) {
        if (!keel::is_nan(av) && av < 0.0)
            throw Error("marcumq: a must be non-negative", 0, 0, "marcumq", "", "numkit:marcumq:negA");
        if (!keel::is_nan(bv) && bv < 0.0)
            throw Error("marcumq: b must be non-negative", 0, 0, "marcumq", "", "numkit:marcumq:negB");
        return stem::specfun::marcumq(av, bv, mVal);
    }, mr);
}

void berawgn(const Value &ebNo, const Value &modType, const Value &m, keel::ArrayRef<Value> opts,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!ebNo.isNumeric() || ebNo.isComplex())
        throw Error("berawgn: EbNo must be a real numeric array", 0, 0, "berawgn", "", "numkit:berawgn:ebno");
    if (!modType.isText())
        throw Error("berawgn: modtype must be a modulation type string", 0, 0, "berawgn", "", "numkit:berawgn:modtype");

    const keel::String modStr = detail::toLowerAscii(modType.toString());
    stem::comm::AwgnModEx modEx = stem::comm::AwgnModEx::Psk;
    keel::i32 mVal = 0;
    bool diffOrNoncoh = false;
    keel::f64 modIndex = 0.5;
    keel::i32 kMin = 1;

    auto requirePow2M = [&](keel::i32 minM) -> keel::i32 {
        if (m.isEmpty() || !m.isNumeric())
            throw Error("berawgn: modulation order M must be a power of 2", 0, 0, "berawgn", "", "numkit:berawgn:M");
        const keel::i32 mv = argcheck::expectedPositiveInteger(
            argcheck::expectedReal(m, 3, "M", "berawgn"), 3, "M", "berawgn");
        if (mv < minM || !keel::is_power_of_two(keel::as<keel::u64>(mv)))
            throw Error("berawgn: modulation order M must be a power of 2", 0, 0, "berawgn", "", "numkit:berawgn:M");
        return mv;
    };

    if (modStr == "psk") {
        modEx = stem::comm::AwgnModEx::Psk;
        mVal = requirePow2M(2);
        if (opts.size() != 1u)
            throw Error("berawgn: PSK requires data encoding ('diff' or 'nondiff')",
                        0, 0, "berawgn", "", "numkit:berawgn:pskOpt");
        diffOrNoncoh = parseBoolFlag(opts[0], "diff", "nondiff", "berawgn",
                                     "berawgn: PSK data encoding must be 'diff' or 'nondiff'");
    } else if (modStr == "oqpsk") {
        modEx = stem::comm::AwgnModEx::Oqpsk;
        mVal = 4;
        if (!opts.empty())
            throw Error("berawgn: too many arguments for OQPSK", 0, 0, "berawgn", "", "numkit:berawgn:nargin");
        if (!m.isEmpty())
            diffOrNoncoh = parseBoolFlag(m, "diff", "nondiff", "berawgn",
                                         "berawgn: OQPSK data encoding must be 'diff' or 'nondiff'");
    } else if (modStr == "msk") {
        modEx = stem::comm::AwgnModEx::Msk;
        mVal = 2;
        if (!opts.empty())
            throw Error("berawgn: too many arguments for MSK", 0, 0, "berawgn", "", "numkit:berawgn:nargin");
        if (!m.isEmpty())
            diffOrNoncoh = parseBoolFlag(m, "off", "on", "berawgn",
                                         "berawgn: MSK precoding must be 'on' or 'off'");
    } else if (modStr == "qam") {
        modEx = stem::comm::AwgnModEx::Qam;
        mVal = requirePow2M(4);
        if (!opts.empty())
            throw Error("berawgn: unexpected trailing arguments for QAM", 0, 0, "berawgn", "", "numkit:berawgn:nargin");
    } else if (modStr == "pam") {
        modEx = stem::comm::AwgnModEx::Pam;
        mVal = requirePow2M(2);
        if (!opts.empty())
            throw Error("berawgn: unexpected trailing arguments for PAM", 0, 0, "berawgn", "", "numkit:berawgn:nargin");
    } else if (modStr == "dpsk") {
        modEx = stem::comm::AwgnModEx::Dpsk;
        mVal = requirePow2M(2);
        if (!opts.empty())
            throw Error("berawgn: unexpected trailing arguments for DPSK", 0, 0, "berawgn", "", "numkit:berawgn:nargin");
    } else if (modStr == "fsk") {
        modEx = stem::comm::AwgnModEx::Fsk;
        mVal = requirePow2M(2);
        if (opts.size() != 1u)
            throw Error("berawgn: FSK requires coherence flag ('coherent' or 'noncoherent')",
                        0, 0, "berawgn", "", "numkit:berawgn:fskOpt");
        diffOrNoncoh = parseBoolFlag(opts[0], "noncoherent", "coherent", "berawgn",
                                     "berawgn: FSK coherence must be 'coherent' or 'noncoherent'");
    } else if (modStr == "cpfsk") {
        modEx = stem::comm::AwgnModEx::Cpfsk;
        mVal = requirePow2M(2);
        if (opts.empty() || opts.size() > 2u)
            throw Error("berawgn: CPFSK requires modindex [and Kmin]", 0, 0, "berawgn", "", "numkit:berawgn:cpfskOpt");
        modIndex = argcheck::expectedReal(opts[0], 4, "modindex", "berawgn");
        if (opts.size() >= 2u && !opts[1].isEmpty())
            kMin = argcheck::expectedPositiveInteger(argcheck::expectedReal(opts[1], 5, "Kmin", "berawgn"), 5, "Kmin", "berawgn");
    } else {
        throw Error(keel::format("berawgn: unknown modulation type '{}'", modType.toString()),
                    0, 0, "berawgn", "", "numkit:berawgn:modtype");
    }

    const ValueType outTy = detail::isSinglePrecision(ebNo) ? ValueType::SINGLE : ValueType::DOUBLE;
    const keel::usize n = ebNo.numel();
    Value outBer = Value::like(ebNo, ValueType::DOUBLE, mr);
    Value outSer = (outs.size() >= 2u) ? Value::like(ebNo, ValueType::DOUBLE, mr) : Value();
    if (n > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        detail::throwIfErr(
            stem::comm::ber_awgn_ex_array(
                coerce::viewDouble(ebNo, scratch), modEx, mVal, diffOrNoncoh, modIndex, kMin,
                {outBer.dataMut<keel::f64>(), n},
                outs.size() >= 2u ? keel::MutArrayRef<keel::f64>(outSer.dataMut<keel::f64>(), n)
                                  : keel::MutArrayRef<keel::f64>()),
            "berawgn", "numkit:berawgn:invalid", "berawgn: invalid inputs");
    }
    if (!outs.empty()) outs[0] = (outTy == ValueType::SINGLE) ? detail::castOutputDataType(outBer, ValueType::SINGLE, mr) : keel::move(outBer);
    if (outs.size() >= 2u) outs[1] = (outTy == ValueType::SINGLE) ? detail::castOutputDataType(outSer, ValueType::SINGLE, mr) : keel::move(outSer);
}

Value noisebw(const Value &num, const Value &den, const Value &nSamp, const Value &fs,
              keel::Allocator *mr)
{
    const keel::i32 nVal = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(nSamp, 3, "Nsamp", "noisebw"), 3, "Nsamp", "noisebw");
    const keel::f64 fsVal = argcheck::expectedReal(fs, 4, "Fs", "noisebw");
    if (!keel::is_finite(fsVal) || !(fsVal > 0.0))
        throw Error("noisebw: Fs must be positive and finite", 0, 0, "noisebw", "", "numkit:noisebw:fs");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto r = stem::comm::noise_bw(coerce::viewDouble(num, scratch), coerce::viewDouble(den, scratch), nVal, fsVal);
    if (!r.is_ok()) throw Error("noisebw: invalid filter coefficients", 0, 0, "noisebw", "", "numkit:noisebw:filter");
    return Value::scalar(*r, mr);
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
        ci.dataMut<keel::f64>()[0] = lo;
        ci.dataMut<keel::f64>()[1] = hi;
        outs[1] = keel::move(ci);
    }
}

Value convertSNR(const Value &snrIn, const Value &inMode, keel::ArrayRef<Value> opts,
                 keel::Allocator *mr)
{
    if (!snrIn.isNumeric() || snrIn.isComplex())
        throw Error("convertSNR: input 1 (snr_in) must be real numeric", 0, 0, "convertSNR", "", "numkit:convertSNR:real");
    if (!inMode.isText())
        throw Error("convertSNR: input 2 (inputmode) must be 'ebno', 'esno', 'snr', or 'snrsc'",
                    0, 0, "convertSNR", "", "numkit:convertSNR:badInputMode");
    const keel::String rawIn = inMode.toString();
    const keel::String inLow = detail::toLowerAscii(rawIn);
    if (!isSnrModeName(inLow))
        throw Error(keel::format("convertSNR: input 2 (inputmode) must be 'ebno', 'esno', 'snr', or 'snrsc' (got '{}')", rawIn),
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
            throw Error(keel::format("convertSNR: input 3 (outputmode) must be 'ebno', 'esno', 'snr', or 'snrsc' (got '{}')", rawCand),
                        0, 0, "convertSNR", "", "numkit:convertSNR:badOutputMode");
        }
    }

    if ((nvSlice.size() % 2u) != 0u)
        throw Error("convertSNR: Name-Value arguments must occur in pairs",
                    0, 0, "convertSNR", "", "numkit:convertSNR:unpairedNameValue");

    keel::f64 bps = 1.0;
    keel::f64 codingRate = 1.0;
    keel::f64 sps = 1.0;
    keel::f64 nFft = 1.0;
    keel::f64 nAct = 1.0;
    bool isRealSig = false;
    if (!nvSlice.empty()) {
        argcheck::ArgParser parser(nvSlice, "convertSNR", nvStartPos + 1u);
        parser.forEachRawNvPair([&](keel::StringRef rawKey, const Value &val, keel::usize, keel::usize valPos) {
            const keel::String key = detail::toLowerAscii(rawKey);
            const keel::i32 p = keel::as<keel::i32>(valPos);
            if (key == "bitspersymbol") {
                bps = argcheck::expectedReal(val, p, "BitsPerSymbol", "convertSNR");
            } else if (key == "codingrate") {
                codingRate = argcheck::expectedReal(val, p, "CodingRate", "convertSNR");
            } else if (key == "samplespersymbol") {
                sps = argcheck::expectedReal(val, p, "SamplesPerSymbol", "convertSNR");
            } else if (key == "fftlength") {
                nFft = argcheck::expectedReal(val, p, "FFTLength", "convertSNR");
            } else if (key == "numactivesubcarriers") {
                nAct = argcheck::expectedReal(val, p, "NumActiveSubcarriers", "convertSNR");
            } else if (key == "signaltype") {
                isRealSig = parseBoolFlag(val, "real", "complex", "convertSNR",
                                          "convertSNR: SignalType must be 'real' or 'complex'");
            } else if (key == "bandwidth" || key == "symbolrate") {
                keel::discard(argcheck::expectedReal(val, p, rawKey, "convertSNR"));
            } else {
                throw Error(keel::format("convertSNR: unknown parameter '{}'", rawKey),
                            0, 0, "convertSNR", "", "numkit:convertSNR:badParamName");
            }
        }, "numkit:convertSNR:badParamName");
    }

    if (inLow == outLow) return snrIn;
    const ValueType outTy = detail::isSinglePrecision(snrIn) ? ValueType::SINGLE : ValueType::DOUBLE;
    const keel::usize n = snrIn.numel();
    Value out = Value::like(snrIn, ValueType::DOUBLE, mr);
    if (n > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        detail::throwIfErr(
            stem::comm::convert_snr_ex_array(
                coerce::viewDouble(snrIn, scratch), toSnrMode(inLow), toSnrMode(outLow),
                bps, codingRate, sps, nFft, nAct, isRealSig, {out.dataMut<keel::f64>(), n}),
            "convertSNR", "numkit:convertSNR:invalidParam", "convertSNR: invalid SNR conversion parameter");
    }
    return (outTy == ValueType::SINGLE) ? detail::castOutputDataType(out, ValueType::SINGLE, mr) : out;
}

} // namespace numkit::comm
