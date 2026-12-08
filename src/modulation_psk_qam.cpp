// PSK, DPSK, PAM, QAM, modnorm, and MIL-STD-188 QAM builtins.

#include "comm_internal.hpp"
#include <numkit/comm.hpp>

namespace numkit::comm {

namespace {

void parsePskArgs(const Value &iniPhase, const Value &symbolOrder,
                  keel::f64 &phaseOut, stem::comm::SymbolOrder &orderOut)
{
    phaseOut = (!iniPhase.isEmpty() && !iniPhase.isText()) ? iniPhase.toScalar() : 0.0;
    keel::String ordStr("gray");
    if (symbolOrder.isText()) ordStr = symbolOrder.toString();
    else if (iniPhase.isText()) ordStr = iniPhase.toString();
    orderOut = detail::parseSymbolOrder(ordStr);
}

void parsePamArgs(const Value &iniPhase, const Value &symbolOrder,
                  keel::f64 &phaseOut, stem::comm::SymbolOrder &orderOut)
{
    phaseOut = (!iniPhase.isEmpty() && !iniPhase.isText()) ? iniPhase.toScalar() : 0.0;
    keel::String ordStr("bin");
    if (symbolOrder.isText()) ordStr = symbolOrder.toString();
    else if (iniPhase.isText()) ordStr = iniPhase.toString();
    orderOut = detail::parseSymbolOrder(ordStr);
}

void parseQamTail(const Value &symbolOrder, keel::ArrayRef<Value> opts,
                  stem::comm::SymbolOrder &orderOut, bool &unitPower)
{
    orderOut = stem::comm::SymbolOrder::Gray;
    unitPower = false;
    keel::ArrayRef<Value> nvSlice = opts;
    if (symbolOrder.isText()) {
        const keel::String s = symbolOrder.toString();
        if (s.equals_ignore_ascii_case("bin") || s.equals_ignore_ascii_case("gray")) {
            orderOut = detail::parseSymbolOrder(s);
        } else if (s.equals_ignore_ascii_case("UnitAveragePower") && !opts.empty()) {
            unitPower = opts[0].toScalar() != 0.0;
            nvSlice = opts.slice(1u);
        }
    }
    if (!nvSlice.empty() && (nvSlice.size() % 2u) == 0u) {
        argcheck::ArgParser p(nvSlice, "qam", 3u);
        p.forEachRawNvPair([&](keel::StringRef key, const Value &val) {
            if (key.equals_ignore_ascii_case("UnitAveragePower")) unitPower = val.toScalar() != 0.0;
        });
    }
}

void checkMinM(keel::i32 mVal, keel::i32 minM, const char *fn)
{
    if (mVal < minM)
        throw Error(keel::format("{}: M must be >= {}", fn, minM),
                    0, 0, fn, "", keel::format("numkit:{}:badM", fn));
}

} // namespace

Value pskmod(const Value &x, const Value &m, const Value &iniPhase, const Value &symbolOrder,
             keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (!opts.empty()) argcheck::checkNargin(4u + opts.size(), 2u, 10u, "pskmod");
    const keel::i32 mVal = keel::as<keel::i32>(m.toScalar());
    checkMinM(mVal, 2, "pskmod");
    keel::f64 ini = 0.0;
    stem::comm::SymbolOrder ord = stem::comm::SymbolOrder::Gray;
    parsePskArgs(iniPhase, symbolOrder, ini, ord);

    Value out = Value::like(x, ValueType::COMPLEX, mr);
    const keel::usize n = x.numel();
    if (n == 0u) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto syms = detail::toInt32Scratch(x, scratch);
    (void)stem::comm::psk_mod(syms.as_ref(), mVal, ini, ord, {out.complexDataMut(), n});
    return out;
}

Value pskdemod(const Value &y, const Value &m, const Value &iniPhase, const Value &symbolOrder,
               keel::ArrayRef<Value>, keel::Allocator *mr)
{
    const keel::i32 mVal = keel::as<keel::i32>(m.toScalar());
    checkMinM(mVal, 2, "pskdemod");
    keel::f64 ini = 0.0;
    stem::comm::SymbolOrder ord = stem::comm::SymbolOrder::Gray;
    parsePskArgs(iniPhase, symbolOrder, ini, ord);

    Value out = Value::like(y, ValueType::DOUBLE, mr);
    const keel::usize n = y.numel();
    if (n == 0u) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::i32> syms(n, 0, scratch.allocator());
    (void)stem::comm::psk_demod(y.viewComplex(scratch), mVal, ini, ord, syms.as_mut_ref());
    keel::vmath::convert(syms.as_ref(), keel::MutArrayRef<keel::f64>(out.doubleDataMut(), n));
    return out;
}

Value dpskmod(const Value &x, const Value &m, const Value &phaseRotation, const Value &symbolOrder,
              keel::ArrayRef<Value>, keel::Allocator *mr)
{
    const keel::i32 mVal = keel::as<keel::i32>(m.toScalar());
    checkMinM(mVal, 2, "dpskmod");
    keel::f64 rot = 0.0;
    stem::comm::SymbolOrder ord = stem::comm::SymbolOrder::Gray;
    parsePskArgs(phaseRotation, symbolOrder, rot, ord);

    Value out = Value::like(x, ValueType::COMPLEX, mr);
    const keel::usize n = x.numel();
    if (n == 0u) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto syms = detail::toInt32Scratch(x, scratch);
    (void)stem::comm::dpsk_mod(syms.as_ref(), mVal, rot, ord, {out.complexDataMut(), n});
    return out;
}

Value dpskdemod(const Value &y, const Value &m, const Value &phaseRotation, const Value &symbolOrder,
                keel::ArrayRef<Value>, keel::Allocator *mr)
{
    const keel::i32 mVal = keel::as<keel::i32>(m.toScalar());
    checkMinM(mVal, 2, "dpskdemod");
    keel::f64 rot = 0.0;
    stem::comm::SymbolOrder ord = stem::comm::SymbolOrder::Gray;
    parsePskArgs(phaseRotation, symbolOrder, rot, ord);

    Value out = Value::like(y, ValueType::DOUBLE, mr);
    const keel::usize n = y.numel();
    if (n == 0u) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::i32> syms(n, 0, scratch.allocator());
    (void)stem::comm::dpsk_demod(y.viewComplex(scratch), mVal, rot, ord, syms.as_mut_ref());
    keel::vmath::convert(syms.as_ref(), keel::MutArrayRef<keel::f64>(out.doubleDataMut(), n));
    return out;
}

Value pammod(const Value &x, const Value &m, const Value &iniPhase, const Value &symbolOrder,
             keel::Allocator *mr)
{
    const keel::i32 mVal = keel::as<keel::i32>(m.toScalar());
    checkMinM(mVal, 2, "pammod");
    keel::f64 ini = 0.0;
    stem::comm::SymbolOrder ord = stem::comm::SymbolOrder::Binary;
    parsePamArgs(iniPhase, symbolOrder, ini, ord);

    Value out = Value::like(x, ValueType::COMPLEX, mr);
    const keel::usize n = x.numel();
    if (n == 0u) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto syms = detail::toInt32Scratch(x, scratch);
    (void)stem::comm::pam_mod(syms.as_ref(), mVal, ini, ord, {out.complexDataMut(), n});
    return out;
}

Value pamdemod(const Value &y, const Value &m, const Value &iniPhase, const Value &symbolOrder,
               keel::Allocator *mr)
{
    const keel::i32 mVal = keel::as<keel::i32>(m.toScalar());
    checkMinM(mVal, 2, "pamdemod");
    keel::f64 ini = 0.0;
    stem::comm::SymbolOrder ord = stem::comm::SymbolOrder::Binary;
    parsePamArgs(iniPhase, symbolOrder, ini, ord);

    Value out = Value::like(y, ValueType::DOUBLE, mr);
    const keel::usize n = y.numel();
    if (n == 0u) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::i32> syms(n, 0, scratch.allocator());
    (void)stem::comm::pam_demod(y.viewComplex(scratch), mVal, ini, ord, syms.as_mut_ref());
    keel::vmath::convert(syms.as_ref(), keel::MutArrayRef<keel::f64>(out.doubleDataMut(), n));
    return out;
}

Value qammod(const Value &x, const Value &m, const Value &symbolOrder,
             keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (!opts.empty()) argcheck::checkNargin(3u + opts.size(), 2u, 11u, "qammod");
    const keel::i32 mVal = keel::as<keel::i32>(m.toScalar());
    checkMinM(mVal, 4, "qammod");
    stem::comm::SymbolOrder ord = stem::comm::SymbolOrder::Gray;
    bool unitPower = false;
    parseQamTail(symbolOrder, opts, ord, unitPower);

    Value out = Value::like(x, ValueType::COMPLEX, mr);
    const keel::usize n = x.numel();
    if (n == 0u) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto syms = detail::toInt32Scratch(x, scratch);
    (void)stem::comm::qam_mod(syms.as_ref(), mVal, ord, unitPower, {out.complexDataMut(), n});
    return out;
}

Value qamdemod(const Value &y, const Value &m, const Value &symbolOrder,
               keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const keel::i32 mVal = keel::as<keel::i32>(m.toScalar());
    checkMinM(mVal, 4, "qamdemod");
    stem::comm::SymbolOrder ord = stem::comm::SymbolOrder::Gray;
    bool unitPower = false;
    parseQamTail(symbolOrder, opts, ord, unitPower);

    Value out = Value::like(y, ValueType::DOUBLE, mr);
    const keel::usize n = y.numel();
    if (n == 0u) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::i32> syms(n, 0, scratch.allocator());
    (void)stem::comm::qam_demod(y.viewComplex(scratch), mVal, ord, unitPower, syms.as_mut_ref());
    keel::vmath::convert(syms.as_ref(), keel::MutArrayRef<keel::f64>(out.doubleDataMut(), n));
    return out;
}

Value modnorm(const Value &constellation, const Value &normType, const Value &targetPower,
              keel::Allocator *mr)
{
    keel::String tyStr("avpow");
    if (normType.isText()) tyStr = normType.toString();
    const keel::f64 target = targetPower.toScalar();
    if (constellation.numel() == 0u) return Value::scalar(1.0, mr);
    const auto mode = (tyStr == "avpow") ? stem::comm::NormMode::AveragePower
                                         : stem::comm::NormMode::PeakPower;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto r = stem::comm::modnorm(constellation.viewComplex(scratch), mode, target);
    return Value::scalar(r.is_ok() ? *r : keel::Limits<keel::f64>::quiet_nan(), mr);
}

Value mil188qammod(const Value &x, const Value &m, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (!opts.empty()) argcheck::checkNargin(2u + opts.size(), 2u, 10u, "mil188qammod");
    const keel::i32 mVal = argcheck::expectedInteger(
        argcheck::expectedReal(m, 2, "M", "mil188qammod"), 2, "M", "mil188qammod");
    argcheck::expectedOneOf(keel::as<keel::f64>(mVal), {16, 32, 64, 256}, 2, "M", "mil188qammod");

    const keel::usize n = x.numel();
    Value out = Value::matrix(x.dims().rows(), x.dims().cols(), ValueType::COMPLEX, mr);
    if (n == 0u) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::i32> syms(n, 0, scratch.allocator());
    detail::throwIfErr(
        stem::comm::check_and_convert_symbols(x.viewDouble(scratch), mVal, syms.as_mut_ref()),
        "mil188qammod", "numkit:mil188qammod:OutOfRange",
        "mil188qammod: input out of range [0, M-1]");
    (void)stem::comm::mil188_qam_mod(syms.as_ref(), mVal, {out.complexDataMut(), n});
    return out;
}

Value mil188qamdemod(const Value &y, const Value &m, keel::ArrayRef<Value>, keel::Allocator *mr)
{
    const keel::i32 mVal = argcheck::expectedInteger(
        argcheck::expectedReal(m, 2, "M", "mil188qamdemod"), 2, "M", "mil188qamdemod");
    argcheck::expectedOneOf(keel::as<keel::f64>(mVal), {16, 32, 64, 256}, 2, "M", "mil188qamdemod");

    const keel::usize n = y.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::i32> syms(n, 0, scratch.allocator());
    if (n > 0u) {
        (void)stem::comm::mil188_qam_demod(y.viewComplex(scratch), mVal, syms.as_mut_ref());
    }
    return Value::fromBuffer(Dims{y.dims().rows(), y.dims().cols()},
                             syms.as_ref(), ValueType::DOUBLE, mr);
}

} // namespace numkit::comm
