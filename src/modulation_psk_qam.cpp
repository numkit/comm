// PSK, DPSK, PAM, QAM, modnorm, and MIL-STD-188 QAM builtins.

#include "comm_internal.hpp"
#include <keel/bits.h>
#include <numkit/comm.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::comm {

namespace {

bool isModDemodNvKey(keel::StringRef s) noexcept
{
    return s.equals_ignore_ascii_case("InputType") ||
           s.equals_ignore_ascii_case("OutputType") ||
           s.equals_ignore_ascii_case("OutputDataType") ||
           s.equals_ignore_ascii_case("NoiseVariance") ||
           s.equals_ignore_ascii_case("UnitAveragePower") ||
           s.equals_ignore_ascii_case("PlotConstellation");
}

void parseNvWithLeadPair(const Value &leadKey, const Value &leadVal, keel::ArrayRef<Value> rest,
                         keel::StringRef fn, bool allowUap, bool allowOutDt,
                         detail::ModNvOpts *modOpts, detail::DemodNvOpts *demodOpts)
{
    const Value pair[2] = {leadKey, leadVal};
    if (modOpts) {
        detail::parseModNv(keel::ArrayRef<Value>(pair, 2u), fn, allowUap, allowOutDt, *modOpts);
        detail::parseModNv(rest, fn, allowUap, allowOutDt, *modOpts);
    } else if (demodOpts) {
        detail::parseDemodNv(keel::ArrayRef<Value>(pair, 2u), fn, allowUap, *demodOpts);
        detail::parseDemodNv(rest, fn, allowUap, *demodOpts);
    }
}

void parseOrderAndNv(const Value &orderArg, keel::ArrayRef<Value> opts,
                     stem::comm::SymbolOrder defaultOrd, keel::StringRef fn,
                     bool allowUap, bool allowOutDt,
                     stem::comm::SymbolOrder &ordOut,
                     detail::ModNvOpts *modOpts, detail::DemodNvOpts *demodOpts)
{
    ordOut = defaultOrd;
    if (orderArg.isUnset() || orderArg.isEmpty()) {
        if (modOpts) detail::parseModNv(opts, fn, allowUap, allowOutDt, *modOpts);
        else if (demodOpts) detail::parseDemodNv(opts, fn, allowUap, *demodOpts);
        return;
    }
    if (!orderArg.isText())
        throw Error(keel::format("{}: symbol order must be 'bin' or 'gray'", fn),
                    0, 0, fn, "", keel::format("numkit:{}:BadSymbolOrder", fn));
    const keel::String s = orderArg.toString();
    if (isModDemodNvKey(s)) {
        if (opts.empty())
            throw Error(keel::format("{}: missing value for parameter '{}'", fn, s),
                        0, 0, fn, "", keel::format("numkit:{}:BadNV", fn));
        parseNvWithLeadPair(orderArg, opts[0], opts.slice(1u), fn, allowUap, allowOutDt, modOpts, demodOpts);
        return;
    }
    ordOut = detail::parseSymbolOrderStrict(s, fn);
    if (modOpts) detail::parseModNv(opts, fn, allowUap, allowOutDt, *modOpts);
    else if (demodOpts) detail::parseDemodNv(opts, fn, allowUap, *demodOpts);
}

void parsePskOrDpskTail(const Value &phaseArg, const Value &orderArg, keel::ArrayRef<Value> opts,
                        stem::comm::SymbolOrder defaultOrd, keel::StringRef fn,
                        bool allowOutDt, keel::f64 &phaseOut, stem::comm::SymbolOrder &ordOut,
                        detail::ModNvOpts *modOpts, detail::DemodNvOpts *demodOpts)
{
    phaseOut = 0.0;
    ordOut = defaultOrd;
    if (phaseArg.isText()) {
        const keel::String s = phaseArg.toString();
        if (isModDemodNvKey(s)) {
            if (orderArg.isUnset())
                throw Error(keel::format("{}: missing value for parameter '{}'", fn, s),
                            0, 0, fn, "", keel::format("numkit:{}:BadNV", fn));
            parseNvWithLeadPair(phaseArg, orderArg, opts, fn, false, allowOutDt, modOpts, demodOpts);
            return;
        }
        ordOut = detail::parseSymbolOrderStrict(s, fn);
        if (!orderArg.isUnset() && !orderArg.isEmpty()) {
            if (!orderArg.isText() || !isModDemodNvKey(orderArg.toString()) || opts.empty())
                throw Error(keel::format("{}: unexpected arguments after symbol order", fn),
                            0, 0, fn, "", keel::format("numkit:{}:BadNV", fn));
            parseNvWithLeadPair(orderArg, opts[0], opts.slice(1u), fn, false, allowOutDt, modOpts, demodOpts);
        }
        return;
    }
    if (!phaseArg.isUnset() && !phaseArg.isEmpty()) {
        phaseOut = argcheck::expectedReal(phaseArg, 3, "ini_phase", fn);
        if (!keel::is_finite(phaseOut))
            throw Error(keel::format("{}: ini_phase must be finite", fn),
                        0, 0, fn, "", keel::format("numkit:{}:BadPhase", fn));
    }
    parseOrderAndNv(orderArg, opts, defaultOrd, fn, false, allowOutDt, ordOut, modOpts, demodOpts);
}

keel::i32 parseOrderPow2(const Value &m, keel::i32 minM, bool requirePow2, keel::StringRef fn)
{
    const keel::i32 mVal = argcheck::expectedInteger(
        argcheck::expectedReal(m, 2, "M", fn), 2, "M", fn);
    if (mVal < minM || (requirePow2 && !keel::is_power_of_two(keel::as<keel::u32>(mVal))))
        throw Error(keel::format("{}: M must be {} {}", fn, requirePow2 ? "a power of 2 >=" : ">=", minM),
                    0, 0, fn, "", keel::format("numkit:{}:badM", fn));
    return mVal;
}

keel::Array<keel::i32> checkSymbolsOrThrow(const Value &x, keel::i32 mVal, keel::StringRef fn,
                                           keel::ArenaTemp &scratch)
{
    if ((!x.isNumeric() && !x.isLogical()) || x.isComplex())
        throw Error(keel::format("{}: input symbols must be real numeric", fn),
                    0, 0, fn, "", keel::format("numkit:{}:InputType", fn));
    const keel::usize n = x.numel();
    keel::Array<keel::i32> syms(n, 0, scratch.allocator());
    detail::throwIfErr(
        stem::comm::check_and_convert_symbols(coerce::viewDouble(x, scratch), mVal, syms.as_mut_ref()),
        fn, keel::format("numkit:{}:OutOfRange", fn).as_ref(),
        keel::format("{}: input symbols must be integers in [0, M-1]", fn).as_ref());
    return syms;
}

void parseQamArgs(const Value &symbolOrder, keel::ArrayRef<Value> opts, keel::i32 mVal,
                  keel::StringRef fn, stem::comm::SymbolOrder &ordOut,
                  keel::Array<keel::i32> &customMapOut, detail::ModNvOpts *modOpts,
                  detail::DemodNvOpts *demodOpts, keel::ArenaTemp &scratch)
{
    ordOut = stem::comm::SymbolOrder::Gray;
    if (symbolOrder.isUnset() || symbolOrder.isEmpty()) {
        if (modOpts) detail::parseModNv(opts, fn, true, true, *modOpts);
        else if (demodOpts) detail::parseDemodNv(opts, fn, true, *demodOpts);
        return;
    }
    if (symbolOrder.isText()) {
        parseOrderAndNv(symbolOrder, opts, stem::comm::SymbolOrder::Gray, fn, true, true,
                        ordOut, modOpts, demodOpts);
        return;
    }
    if (!symbolOrder.isNumeric() || symbolOrder.isComplex())
        throw Error(keel::format("{}: symbolOrder must be 'gray', 'bin', or permutation vector", fn),
                    0, 0, fn, "", keel::format("numkit:{}:BadSymbolOrder", fn));
    customMapOut.resize(keel::as<keel::usize>(mVal), 0);
    if (!stem::comm::validate_permutation_0_to_m(
            coerce::viewDouble(symbolOrder, scratch), keel::as<keel::usize>(mVal),
            customMapOut.as_mut_ref(), scratch.allocator()))
        throw Error(keel::format("{}: custom symbol mapping must be a permutation of 0..M-1", fn),
                    0, 0, fn, "", keel::format("numkit:{}:BadSymbolOrder", fn));
    if (modOpts) detail::parseModNv(opts, fn, true, true, *modOpts);
    else if (demodOpts) detail::parseDemodNv(opts, fn, true, *demodOpts);
}

} // namespace

Value pskmod(const Value &x, const Value &m, const Value &iniPhase, const Value &symbolOrder,
             keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (!opts.empty()) argcheck::checkNargin(4u + opts.size(), 2u, 10u, "pskmod");
    const keel::i32 mVal = parseOrderPow2(m, 2, false, "pskmod");
    keel::f64 ini = 0.0;
    stem::comm::SymbolOrder ord = stem::comm::SymbolOrder::Gray;
    detail::ModNvOpts nvOpts;
    parsePskOrDpskTail(iniPhase, symbolOrder, opts, stem::comm::SymbolOrder::Gray, "pskmod", true,
                       ini, ord, &nvOpts, nullptr);

    Value xEff = nvOpts.bitInput
        ? detail::packBits2D(x, detail::bitsPerSymbolPow2(keel::as<keel::usize>(mVal), "pskmod"), "pskmod", mr)
        : x;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto syms = checkSymbolsOrThrow(xEff, mVal, "pskmod", scratch);
    const keel::usize n = xEff.numel();
    keel::Array<keel::c64> cbuf(n, keel::c64(0.0, 0.0), scratch.allocator());
    if (n > 0u) keel::discard(stem::comm::psk_mod(syms.as_ref(), mVal, ini, ord, cbuf.as_mut_ref()));
    const ValueType outTy = nvOpts.hasOutType ? nvOpts.outType : ValueType::COMPLEX;
    return fromBuffer(xEff.dims(), cbuf.as_ref(), outTy, mr);
}

Value pskdemod(const Value &y, const Value &m, const Value &iniPhase, const Value &symbolOrder,
               keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const keel::i32 mVal = parseOrderPow2(m, 2, false, "pskdemod");
    keel::f64 ini = 0.0;
    stem::comm::SymbolOrder ord = stem::comm::SymbolOrder::Gray;
    detail::DemodNvOpts nvOpts;
    parsePskOrDpskTail(iniPhase, symbolOrder, opts, stem::comm::SymbolOrder::Gray, "pskdemod", true,
                       ini, ord, nullptr, &nvOpts);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::c64> cset(keel::as<keel::usize>(mVal), keel::c64(0.0, 0.0), scratch.allocator());
    keel::discard(stem::comm::psk_constellation(mVal, ini, ord, cset.as_mut_ref()));
    if (nvOpts.outKind == detail::DemodOutKind::Llr || nvOpts.outKind == detail::DemodOutKind::ApproxLlr)
        return detail::demodConstellation(y, cset.as_ref(), nvOpts, "pskdemod", mr);

    if (nvOpts.outKind == detail::DemodOutKind::Integer) {
        const keel::usize n = y.numel();
        keel::Array<keel::i32> syms(n, 0, scratch.allocator());
        if (n > 0u) keel::discard(stem::comm::psk_demod(coerce::viewComplex(y, scratch), mVal, ini, ord, syms.as_mut_ref()));
        ValueType ty = detail::isSinglePrecision(y) ? ValueType::SINGLE : ValueType::DOUBLE;
        if (nvOpts.hasOutType && !nvOpts.outTypeFullPrec) ty = nvOpts.outType;
        return fromBuffer(y.dims(), syms.as_ref(), ty, mr);
    }
    return detail::demodConstellation(y, cset.as_ref(), nvOpts, "pskdemod", mr);
}

Value dpskmod(const Value &x, const Value &m, const Value &phaseRotation, const Value &symbolOrder,
              keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const keel::i32 mVal = parseOrderPow2(m, 2, false, "dpskmod");
    keel::f64 rot = 0.0;
    stem::comm::SymbolOrder ord = stem::comm::SymbolOrder::Binary;
    detail::ModNvOpts nvOpts;
    parsePskOrDpskTail(phaseRotation, symbolOrder, opts, stem::comm::SymbolOrder::Binary, "dpskmod", false,
                       rot, ord, &nvOpts, nullptr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto syms = checkSymbolsOrThrow(x, mVal, "dpskmod", scratch);
    const auto &d = x.dims();
    const bool rowVec = (d.rows() == 1u && d.cols() > 1u);
    const keel::usize h = rowVec ? d.cols() : d.rows();
    const keel::usize w = rowVec ? 1u : d.cols();
    const keel::usize n = x.numel();
    keel::Array<keel::c64> cbuf(n, keel::c64(0.0, 0.0), scratch.allocator());
    if (n > 0u) {
        detail::throwIfErr(
            stem::comm::dpsk_mod_2d(keel::MatRef<keel::i32>(syms.as_ref(), h, w), mVal, rot, ord,
                                    keel::MutMatRef<keel::c64>(cbuf.as_mut_ref(), h, w)),
            "dpskmod", "numkit:dpskmod:Error", "dpskmod: modulation failed");
    }
    const ValueType outTy = detail::isSinglePrecision(x) ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX;
    return fromBuffer(d, cbuf.as_ref(), outTy, mr);
}

Value dpskdemod(const Value &y, const Value &m, const Value &phaseRotation, const Value &symbolOrder,
                keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const keel::i32 mVal = parseOrderPow2(m, 2, false, "dpskdemod");
    keel::f64 rot = 0.0;
    stem::comm::SymbolOrder ord = stem::comm::SymbolOrder::Binary;
    detail::DemodNvOpts nvOpts;
    parsePskOrDpskTail(phaseRotation, symbolOrder, opts, stem::comm::SymbolOrder::Binary, "dpskdemod", false,
                       rot, ord, nullptr, &nvOpts);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto &d = y.dims();
    const bool rowVec = (d.rows() == 1u && d.cols() > 1u);
    const keel::usize h = rowVec ? d.cols() : d.rows();
    const keel::usize w = rowVec ? 1u : d.cols();
    const keel::usize n = y.numel();
    keel::Array<keel::i32> syms(n, 0, scratch.allocator());
    if (n > 0u) {
        keel::discard(stem::comm::dpsk_demod_2d(
            keel::MatRef<keel::c64>(coerce::viewComplex(y, scratch), h, w), mVal, rot, ord,
            keel::MutMatRef<keel::i32>(syms.as_mut_ref(), h, w)));
    }
    const ValueType outTy = detail::isSinglePrecision(y) ? ValueType::SINGLE : ValueType::DOUBLE;
    return fromBuffer(d, syms.as_ref(), outTy, mr);
}

Value pammod(const Value &x, const Value &m, const Value &iniPhase, const Value &symbolOrder,
             keel::Allocator *mr)
{
    const keel::i32 mVal = parseOrderPow2(m, 2, false, "pammod");
    keel::f64 ini = 0.0;
    stem::comm::SymbolOrder ord = stem::comm::SymbolOrder::Binary;
    parsePskOrDpskTail(iniPhase, symbolOrder, {}, stem::comm::SymbolOrder::Binary, "pammod", false,
                       ini, ord, nullptr, nullptr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto syms = checkSymbolsOrThrow(x, mVal, "pammod", scratch);
    Value out = Value::like(x, ValueType::COMPLEX, mr);
    if (x.numel() > 0u) {
        keel::discard(stem::comm::pam_mod(syms.as_ref(), mVal, ini, ord, {out.dataMut<keel::c64>(), x.numel()}));
    }
    return out;
}

Value pamdemod(const Value &y, const Value &m, const Value &iniPhase, const Value &symbolOrder,
               keel::Allocator *mr)
{
    const keel::i32 mVal = parseOrderPow2(m, 2, false, "pamdemod");
    keel::f64 ini = 0.0;
    stem::comm::SymbolOrder ord = stem::comm::SymbolOrder::Binary;
    parsePskOrDpskTail(iniPhase, symbolOrder, {}, stem::comm::SymbolOrder::Binary, "pamdemod", false,
                       ini, ord, nullptr, nullptr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::usize n = y.numel();
    keel::Array<keel::i32> syms(n, 0, scratch.allocator());
    if (n > 0u) {
        keel::discard(stem::comm::pam_demod(coerce::viewComplex(y, scratch), mVal, ini, ord, syms.as_mut_ref()));
    }
    const ValueType outTy = detail::isSinglePrecision(y) ? ValueType::SINGLE : ValueType::DOUBLE;
    return fromBuffer(y.dims(), syms.as_ref(), outTy, mr);
}

Value qammod(const Value &x, const Value &m, const Value &symbolOrder,
             keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (!opts.empty()) argcheck::checkNargin(3u + opts.size(), 2u, 11u, "qammod");
    const keel::i32 mVal = parseOrderPow2(m, 4, true, "qammod");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    stem::comm::SymbolOrder ord = stem::comm::SymbolOrder::Gray;
    keel::Array<keel::i32> customMap(scratch.allocator());
    detail::ModNvOpts nvOpts;
    parseQamArgs(symbolOrder, opts, mVal, "qammod", ord, customMap, &nvOpts, nullptr, scratch);

    Value xEff = nvOpts.bitInput
        ? detail::packBits2D(x, detail::bitsPerSymbolPow2(keel::as<keel::usize>(mVal), "qammod"), "qammod", mr)
        : x;
    const auto syms = checkSymbolsOrThrow(xEff, mVal, "qammod", scratch);
    keel::Array<keel::c64> cset(keel::as<keel::usize>(mVal), keel::c64(0.0, 0.0), scratch.allocator());
    keel::discard(stem::comm::qam_constellation(
        mVal, ord, customMap.as_ref(), nvOpts.unitAvgPower, cset.as_mut_ref()));

    const keel::usize n = xEff.numel();
    keel::Array<keel::c64> cbuf(n, keel::c64(0.0, 0.0), scratch.allocator());
    if (n > 0u) keel::discard(stem::comm::genqam_mod(syms.as_ref(), cset.as_ref(), cbuf.as_mut_ref()));
    const ValueType outTy = nvOpts.hasOutType ? nvOpts.outType : ValueType::COMPLEX;
    return fromBuffer(xEff.dims(), cbuf.as_ref(), outTy, mr);
}

Value qamdemod(const Value &y, const Value &m, const Value &symbolOrder,
               keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const keel::i32 mVal = parseOrderPow2(m, 4, true, "qamdemod");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    stem::comm::SymbolOrder ord = stem::comm::SymbolOrder::Gray;
    keel::Array<keel::i32> customMap(scratch.allocator());
    detail::DemodNvOpts nvOpts;
    parseQamArgs(symbolOrder, opts, mVal, "qamdemod", ord, customMap, nullptr, &nvOpts, scratch);

    keel::Array<keel::c64> cset(keel::as<keel::usize>(mVal), keel::c64(0.0, 0.0), scratch.allocator());
    keel::discard(stem::comm::qam_constellation(
        mVal, ord, customMap.as_ref(), nvOpts.unitAvgPower, cset.as_mut_ref()));
    return detail::demodConstellation(y, cset.as_ref(), nvOpts, "qamdemod", mr);
}

Value modnorm(const Value &constellation, const Value &normType, const Value &targetPower,
              keel::Allocator *mr)
{
    if (!constellation.isNumeric())
        throw Error("modnorm: constellation must be numeric", 0, 0, "modnorm", "", "numkit:modnorm:InputType");
    if (!constellation.dims().isVector())
        throw Error("modnorm: constellation must be a vector", 0, 0, "modnorm", "", "numkit:modnorm:NonVector");
    if (!normType.isText())
        throw Error("modnorm: normalization type must be 'avpow' or 'peakpow'",
                    0, 0, "modnorm", "", "numkit:modnorm:BadType");
    const keel::String tyStr = detail::toLowerAscii(normType.toString());
    stem::comm::NormMode mode = stem::comm::NormMode::AveragePower;
    if (tyStr == "avpow") mode = stem::comm::NormMode::AveragePower;
    else if (tyStr == "peakpow") mode = stem::comm::NormMode::PeakPower;
    else throw Error("modnorm: normalization type must be 'avpow' or 'peakpow'",
                     0, 0, "modnorm", "", "numkit:modnorm:BadType");

    const keel::f64 target = argcheck::expectedReal(targetPower, 3, "targetPower", "modnorm");
    if (!keel::is_finite(target) || !(target > 0.0))
        throw Error("modnorm: target power must be positive and finite",
                    0, 0, "modnorm", "", "numkit:modnorm:BadPower");

    keel::f64 val = 1.0;
    if (constellation.numel() > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto r = stem::comm::modnorm(coerce::viewComplex(constellation, scratch), mode, target);
        if (!r.is_ok())
            throw Error("modnorm: invalid constellation", 0, 0, "modnorm", "", "numkit:modnorm:Invalid");
        val = *r;
    }
    const ValueType outTy = detail::isSinglePrecision(constellation) ? ValueType::SINGLE : ValueType::DOUBLE;
    return fromBuffer(Dims(1u, 1u), keel::ArrayRef<keel::f64>(&val, 1u), outTy, mr);
}

Value mil188qammod(const Value &x, const Value &m, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (!opts.empty()) argcheck::checkNargin(2u + opts.size(), 2u, 10u, "mil188qammod");
    const keel::i32 mVal = parseOrderPow2(m, 16, true, "mil188qammod");
    keel::discard(argcheck::expectedOneOf(keel::as<keel::f64>(mVal), {16, 32, 64, 256}, 2, "M", "mil188qammod"));

    detail::ModNvOpts nvOpts;
    detail::parseModNv(opts, "mil188qammod", true, true, nvOpts);
    Value xEff = nvOpts.bitInput
        ? detail::packBits2D(x, detail::bitsPerSymbolPow2(keel::as<keel::usize>(mVal), "mil188qammod"), "mil188qammod", mr)
        : x;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto syms = checkSymbolsOrThrow(xEff, mVal, "mil188qammod", scratch);
    keel::Array<keel::c64> cset(keel::as<keel::usize>(mVal), keel::c64(0.0, 0.0), scratch.allocator());
    keel::discard(stem::comm::mil188_constellation_scaled(mVal, nvOpts.unitAvgPower, cset.as_mut_ref()));

    const keel::usize n = xEff.numel();
    keel::Array<keel::c64> cbuf(n, keel::c64(0.0, 0.0), scratch.allocator());
    if (n > 0u) keel::discard(stem::comm::genqam_mod(syms.as_ref(), cset.as_ref(), cbuf.as_mut_ref()));
    const ValueType outTy = nvOpts.hasOutType ? nvOpts.outType : ValueType::COMPLEX;
    return fromBuffer(xEff.dims(), cbuf.as_ref(), outTy, mr);
}

Value mil188qamdemod(const Value &y, const Value &m, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const keel::i32 mVal = parseOrderPow2(m, 16, true, "mil188qamdemod");
    keel::discard(argcheck::expectedOneOf(keel::as<keel::f64>(mVal), {16, 32, 64, 256}, 2, "M", "mil188qamdemod"));

    detail::DemodNvOpts nvOpts;
    detail::parseDemodNv(opts, "mil188qamdemod", true, nvOpts);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::c64> cset(keel::as<keel::usize>(mVal), keel::c64(0.0, 0.0), scratch.allocator());
    keel::discard(stem::comm::mil188_constellation_scaled(mVal, nvOpts.unitAvgPower, cset.as_mut_ref()));
    return detail::demodConstellation(y, cset.as_ref(), nvOpts, "mil188qamdemod", mr);
}

} // namespace numkit::comm
