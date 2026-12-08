// Generic QAM, APSK, FSK, and OFDM modulation/demodulation builtins.

#include "comm_internal.hpp"
#include <keel/bits.h>
#include <numkit/comm.hpp>

namespace numkit::comm {

namespace {

keel::usize bitsPerSymbolPow2(keel::usize mTotal, const char *fn)
{
    if (mTotal < 2u || (mTotal & (mTotal - 1u)) != 0u)
        throw Error(keel::format("{}: constellation size must be a power of 2 (>= 2) in bit mode", fn),
                    0, 0, fn, "", keel::format("numkit:{}:NotPow2", fn));
    return keel::as<keel::usize>(keel::countr_zero(mTotal));
}

Value scaleConstellationUnitPower(const Value &c, const char *fn, keel::Allocator *mr)
{
    if (!c.isNumeric())
        throw Error(keel::format("{}: constellation must be numeric", fn),
                    0, 0, fn, "", keel::format("numkit:{}:BadConstellation", fn));
    const keel::usize m = c.numel();
    if (m == 0u) return c;
    if (c.dims().rows() * c.dims().cols() != m)
        throw Error(keel::format("{}: constellation must be a 1-D or 2-D numeric array", fn),
                    0, 0, fn, "", keel::format("numkit:{}:BadConstellation", fn));
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (c.isComplex()) {
        Value out = Value::matrix(c.dims().rows(), c.dims().cols(), ValueType::COMPLEX, mr);
        (void)stem::comm::scale_unit_power_complex(c.viewComplex(scratch), {out.complexDataMut(), m});
        return out;
    }
    Value out = Value::matrix(c.dims().rows(), c.dims().cols(), ValueType::DOUBLE, mr);
    (void)stem::comm::scale_unit_power_real(c.viewDouble(scratch), {out.doubleDataMut(), m});
    return out;
}

Value packBits2D(const Value &x, keel::usize bps, const char *fn, keel::Allocator *mr)
{
    if ((!x.isNumeric() && !x.isLogical()) || x.isComplex())
        throw Error(keel::format("{}: bit input must be real numeric or logical", fn),
                    0, 0, fn, "", keel::format("numkit:{}:InvalidBit", fn));
    const keel::usize h = x.dims().rows();
    const keel::usize w = x.dims().cols();
    if (x.numel() != h * w)
        throw Error(keel::format("{}: bit input must be a 2-D matrix or vector", fn),
                    0, 0, fn, "", keel::format("numkit:{}:BitLength", fn));
    const bool rowVec = (h == 1u && w >= bps && (h % bps != 0u));
    const keel::usize bitLen = rowVec ? w : h;
    if (bitLen == 0u || (bitLen % bps) != 0u)
        throw Error(keel::format("{}: bit input length must be a positive multiple of log2(M)", fn),
                    0, 0, fn, "", keel::format("numkit:{}:BitLength", fn));
    const keel::usize nSyms = bitLen / bps;
    const keel::usize nCols = rowVec ? 1u : w;
    Value syms = rowVec ? Value::matrix(1, nSyms, ValueType::DOUBLE, mr)
                        : Value::matrix(nSyms, nCols, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    const keel::MatRef<keel::f64> inMat = rowVec ? keel::MatRef<keel::f64>(xv, w, 1u)
                                                 : keel::MatRef<keel::f64>(xv, h, w);
    const keel::MutMatRef<keel::f64> outMat(
        keel::MutArrayRef<keel::f64>(syms.doubleDataMut(), nSyms * nCols), nSyms, nCols);
    if (!stem::comm::pack_bits_to_symbols_2d(inMat, bps, outMat).is_ok())
        throw Error(keel::format("{}: bit input must contain only 0 and 1", fn),
                    0, 0, fn, "", keel::format("numkit:{}:InvalidBit", fn));
    return syms;
}

Value unpackBits2D(const Value &syms, keel::usize bps, const char *fn, keel::Allocator *mr)
{
    if ((!syms.isNumeric() && !syms.isLogical()) || syms.isComplex())
        throw Error(keel::format("{}: demodulated symbols must be real numeric", fn),
                    0, 0, fn, "", keel::format("numkit:{}:InvalidSymbol", fn));
    const keel::usize h = syms.dims().rows();
    const keel::usize w = syms.dims().cols();
    if (syms.numel() != h * w)
        throw Error(keel::format("{}: symbol array must be 2-D", fn),
                    0, 0, fn, "", keel::format("numkit:{}:InvalidSymbol", fn));
    const bool rowVec = (h == 1u && w > 1u);
    const keel::usize nSyms = rowVec ? w : h;
    const keel::usize nCols = rowVec ? 1u : w;
    Value bits = rowVec ? Value::matrix(1, nSyms * bps, ValueType::DOUBLE, mr)
                        : Value::matrix(nSyms * bps, nCols, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto sv = syms.viewDouble(scratch);
    const keel::MatRef<keel::f64> inMat = rowVec ? keel::MatRef<keel::f64>(sv, w, 1u)
                                                 : keel::MatRef<keel::f64>(sv, h, w);
    const keel::MutMatRef<keel::f64> outMat(
        keel::MutArrayRef<keel::f64>(bits.doubleDataMut(), nSyms * bps * nCols), nSyms * bps, nCols);
    (void)stem::comm::unpack_symbols_to_bits_2d(inMat, bps, outMat);
    return bits;
}

void parseApskTail(keel::ArrayRef<Value> opts, keel::ArrayRef<keel::usize> rings, keel::usize nTot,
                   const char *fn, bool isMod, Value &po, Value &mp, bool &bitMode,
                   keel::Allocator *mr)
{
    po = Value::Empty;
    mp = Value::Empty;
    bitMode = false;
    if (!opts.empty() && !detail::isText(opts[0])) {
        po = opts[0];
        opts = opts.slice(1u);
    }
    if (!opts.empty() && !detail::isText(opts[0])) {
        mp = opts[0];
        opts = opts.slice(1u);
    }
    bool useGray = false;
    if (!opts.empty()) {
        argcheck::ArgParser parser(opts, fn, 3u);
        parser.forEachRawNvPair([&](keel::StringRef rawKey, const Value &val) {
            const keel::String key = detail::toLowerAscii(rawKey);
            if (key == "symbolmapping") {
                if (detail::isText(val)) {
                    const keel::String vs = detail::toLowerAscii(val.toString());
                    if (vs == "gray") useGray = true;
                    else if (vs == "custom" || vs == "bin" || vs == "binary") useGray = false;
                    else throw Error(keel::format("{}: SymbolMapping must be 'gray', 'custom', or numeric", fn),
                                     0, 0, fn, "", keel::format("numkit:{}:BadMapping", fn));
                } else {
                    mp = val;
                    useGray = false;
                }
            } else if (key == "customsymbolmapping") {
                mp = val;
                useGray = false;
            } else if (isMod && key == "inputtype") {
                const keel::String vs = detail::toLowerAscii(val.toString());
                if (vs == "bit") bitMode = true;
                else if (vs == "integer") bitMode = false;
                else throw Error("apskmod: InputType must be 'integer' or 'bit'",
                                 0, 0, "apskmod", "", "numkit:apskmod:BadInputType");
            } else if (!isMod && key == "outputtype") {
                const keel::String vs = detail::toLowerAscii(val.toString());
                if (vs == "bit") bitMode = true;
                else if (vs == "integer") bitMode = false;
                else throw Error("apskdemod: OutputType must be 'integer' or 'bit'",
                                 0, 0, "apskdemod", "", "numkit:apskdemod:BadOutputType");
            } else if (key != "plotconstellation" && key != "noisevariance") {
                throw Error(keel::format("{}: unknown option '{}'", fn, rawKey),
                            0, 0, fn, "", keel::format("numkit:{}:BadOption", fn));
            }
        }, keel::format("numkit:{}:BadNV", fn));
    }
    if (useGray && mp.isEmpty()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        mp = Value::matrix(1, nTot, ValueType::DOUBLE, mr);
        keel::Array<keel::i32> grayMap(nTot, 0, scratch.allocator());
        (void)stem::comm::apsk_gray_mapping(rings, grayMap.as_mut_ref());
        keel::vmath::convert(grayMap.as_ref(), keel::MutArrayRef<keel::f64>(mp.doubleDataMut(), nTot));
    }
}

void prepareApskParams(const Value &mVal, const Value &radiiVal, const Value &po, const Value &mp,
                       const char *fn, keel::ArenaTemp &scratch,
                       keel::Array<keel::usize> &ringsOut, keel::Array<keel::f64> &radiiOut,
                       keel::Array<keel::f64> &phasesOut, keel::Array<keel::i32> &mapOut,
                       keel::usize &nTotOut)
{
    const auto mD = mVal.viewDouble(scratch);
    ringsOut.resize(mD.size(), 0u);
    const auto totRes = stem::comm::apsk_validate_ring_sizes(mD, ringsOut.as_mut_ref());
    if (!totRes.is_ok())
        throw Error(keel::format("{}: M must contain positive integers >= 1", fn),
                    0, 0, fn, "", keel::format("numkit:{}:BadM", fn));
    nTotOut = *totRes;

    const auto rD = radiiVal.viewDouble(scratch);
    radiiOut.resize(rD.size(), 0.0);
    if (!rD.empty()) keel::copy_n(rD.data(), rD.size(), radiiOut.data());
    if (ringsOut.empty() || ringsOut.size() != radiiOut.size())
        throw Error(keel::format("{}: M and radii must be vectors of same length", fn),
                    0, 0, fn, "", keel::format("numkit:{}:DimMismatch", fn));
    if (!po.isEmpty() && po.numel() != 1u && po.numel() != ringsOut.size())
        throw Error(keel::format("{}: phaseoffset length must match M", fn),
                    0, 0, fn, "", keel::format("numkit:{}:PhaseLen", fn));
    if (!mp.isEmpty() && mp.numel() != nTotOut)
        throw Error(keel::format("{}: SymbolMapping length must equal sum(M)", fn),
                    0, 0, fn, "", keel::format("numkit:{}:MappingLen", fn));

    if (po.numel() == 1u && ringsOut.size() > 1u) {
        phasesOut.resize(ringsOut.size(), po.viewDouble(scratch)[0]);
    } else if (po.numel() > 0u) {
        const auto pv = po.viewDouble(scratch);
        phasesOut.resize(pv.size(), 0.0);
        keel::copy_n(pv.data(), pv.size(), phasesOut.data());
    }
    if (!mp.isEmpty()) {
        mapOut.resize(nTotOut, 0);
        detail::throwIfErr(
            stem::comm::check_and_convert_symbols(mp.viewDouble(scratch),
                                                  keel::as<keel::i32>(nTotOut), mapOut.as_mut_ref()),
            fn, keel::format("numkit:{}:Mapping", fn).c_str(), "apsk: SymbolMapping out of range");
    }
}

} // namespace

Value genqammod(const Value &x, const Value &constellation, keel::ArrayRef<Value> opts,
                keel::Allocator *mr)
{
    bool bitInput = false;
    bool unitPower = false;
    if (!opts.empty()) {
        argcheck::ArgParser parser(opts, "genqammod", 3u);
        parser.forEachRawNvPair([&](keel::StringRef rawKey, const Value &val) {
            const keel::String key = detail::toLowerAscii(rawKey);
            if (key == "inputtype") {
                const keel::String v = detail::toLowerAscii(val.toString());
                if (v == "bit") bitInput = true;
                else if (v == "integer") bitInput = false;
                else throw Error("genqammod: InputType must be 'integer' or 'bit'",
                                 0, 0, "genqammod", "", "numkit:genqammod:BadInputType");
            } else if (key == "unitaveragepower") {
                unitPower = val.toScalar() != 0.0;
            } else if (key != "plotconstellation") {
                throw Error(keel::format("genqammod: unknown option '{}'", rawKey),
                            0, 0, "genqammod", "", "numkit:genqammod:BadOption");
            }
        }, "numkit:genqammod:BadNV");
    }

    Value c = unitPower ? scaleConstellationUnitPower(constellation, "genqammod", mr) : constellation;
    const keel::usize mTotal = c.numel();
    if (mTotal == 0u)
        throw Error("genqammod: constellation must be non-empty", 0, 0, "genqammod", "", "numkit:genqammod:EmptyConst");

    Value xEff = bitInput ? packBits2D(x, bitsPerSymbolPow2(mTotal, "genqammod"), "genqammod", mr) : x;
    const keel::usize n = xEff.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::i32> syms(n, 0, scratch.allocator());
    detail::throwIfErr(
        stem::comm::check_and_convert_symbols(xEff.viewDouble(scratch), keel::as<keel::i32>(mTotal), syms.as_mut_ref()),
        "genqammod", "numkit:genqammod:OutOfRange", "genqammod: index out of range [0, M-1]");

    if (c.isComplex()) {
        Value out = Value::matrix(xEff.dims().rows(), xEff.dims().cols(), ValueType::COMPLEX, mr);
        if (n > 0u) (void)stem::comm::genqam_mod(syms.as_ref(), c.viewComplex(scratch), {out.complexDataMut(), n});
        return out;
    }
    Value out = Value::matrix(xEff.dims().rows(), xEff.dims().cols(), ValueType::DOUBLE, mr);
    if (n > 0u) (void)stem::comm::genqam_mod_real(syms.as_ref(), c.viewDouble(scratch), {out.doubleDataMut(), n});
    return out;
}

Value genqamdemod(const Value &y, const Value &constellation, keel::ArrayRef<Value> opts,
                  keel::Allocator *mr)
{
    bool bitOutput = false;
    bool unitPower = false;
    if (!opts.empty()) {
        argcheck::ArgParser parser(opts, "genqamdemod", 3u);
        parser.forEachRawNvPair([&](keel::StringRef rawKey, const Value &val) {
            const keel::String key = detail::toLowerAscii(rawKey);
            if (key == "outputtype") {
                const keel::String v = detail::toLowerAscii(val.toString());
                if (v == "bit") bitOutput = true;
                else if (v == "integer") bitOutput = false;
                else throw Error("genqamdemod: OutputType must be 'integer' or 'bit'",
                                 0, 0, "genqamdemod", "", "numkit:genqamdemod:BadOutputType");
            } else if (key == "unitaveragepower") {
                unitPower = val.toScalar() != 0.0;
            } else if (key != "noisevariance" && key != "plotconstellation") {
                throw Error(keel::format("genqamdemod: unknown option '{}'", rawKey),
                            0, 0, "genqamdemod", "", "numkit:genqamdemod:BadOption");
            }
        }, "numkit:genqamdemod:BadNV");
    }

    Value c = unitPower ? scaleConstellationUnitPower(constellation, "genqamdemod", mr) : constellation;
    if (c.numel() == 0u)
        throw Error("genqamdemod: constellation must be non-empty", 0, 0, "genqamdemod", "", "numkit:genqamdemod:EmptyConst");

    const keel::usize n = y.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::i32> idx(n, 0, scratch.allocator());
    if (n > 0u) (void)stem::comm::genqam_demod(y.viewComplex(scratch), c.viewComplex(scratch), idx.as_mut_ref());

    Value syms = ops::fromBufferDouble(y.dims(), idx.as_ref(), mr);
    return bitOutput ? unpackBits2D(syms, bitsPerSymbolPow2(c.numel(), "genqamdemod"), "genqamdemod", mr) : syms;
}

Value apskmod(const Value &x, const Value &m, const Value &radii, keel::ArrayRef<Value> opts,
              keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto mD = m.viewDouble(scratch);
    keel::Array<keel::usize> rings(mD.size(), 0u, scratch.allocator());
    const auto totRes = stem::comm::apsk_validate_ring_sizes(mD, rings.as_mut_ref());
    if (!totRes.is_ok())
        throw Error("apskmod: M must contain positive integers >= 1", 0, 0, "apskmod", "", "numkit:apskmod:BadM");

    Value po, mp;
    bool bitMode = false;
    parseApskTail(opts, rings.as_ref(), *totRes, "apskmod", true, po, mp, bitMode, mr);

    keel::Array<keel::usize> mVec(scratch.allocator());
    keel::Array<keel::f64> rVec(scratch.allocator()), pVec(scratch.allocator());
    keel::Array<keel::i32> mapVec(scratch.allocator());
    keel::usize nTot = 0u;
    prepareApskParams(m, radii, po, mp, "apskmod", scratch, mVec, rVec, pVec, mapVec, nTot);

    Value xEff = bitMode ? packBits2D(x, bitsPerSymbolPow2(nTot, "apskmod"), "apskmod", mr) : x;
    const keel::usize nx = xEff.numel();
    keel::Array<keel::i32> syms(nx, 0, scratch.allocator());
    detail::throwIfErr(
        stem::comm::check_and_convert_symbols(xEff.viewDouble(scratch), keel::as<keel::i32>(nTot), syms.as_mut_ref()),
        "apskmod", "numkit:apskmod:OutOfRange", "apskmod: input index out of range [0, sum(M)-1]");

    Value out = Value::matrix(xEff.dims().rows(), xEff.dims().cols(), ValueType::COMPLEX, mr);
    detail::throwIfErr(
        stem::comm::apsk_mod(syms.as_ref(), mVec.as_ref(), rVec.as_ref(), pVec.as_ref(), mapVec.as_ref(),
                             {out.complexDataMut(), nx}, scratch.allocator()),
        "apskmod", "numkit:apskmod:InvalidConstellation", "apskmod: invalid APSK constellation parameters");
    return out;
}

Value apskdemod(const Value &y, const Value &m, const Value &radii, keel::ArrayRef<Value> opts,
                keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto mD = m.viewDouble(scratch);
    keel::Array<keel::usize> rings(mD.size(), 0u, scratch.allocator());
    const auto totRes = stem::comm::apsk_validate_ring_sizes(mD, rings.as_mut_ref());
    if (!totRes.is_ok())
        throw Error("apskdemod: M must contain positive integers >= 1", 0, 0, "apskdemod", "", "numkit:apskdemod:BadM");

    Value po, mp;
    bool bitMode = false;
    parseApskTail(opts, rings.as_ref(), *totRes, "apskdemod", false, po, mp, bitMode, mr);

    keel::Array<keel::usize> mVec(scratch.allocator());
    keel::Array<keel::f64> rVec(scratch.allocator()), pVec(scratch.allocator());
    keel::Array<keel::i32> mapVec(scratch.allocator());
    keel::usize nTot = 0u;
    prepareApskParams(m, radii, po, mp, "apskdemod", scratch, mVec, rVec, pVec, mapVec, nTot);

    const keel::usize ny = y.numel();
    keel::Array<keel::i32> syms(ny, 0, scratch.allocator());
    detail::throwIfErr(
        stem::comm::apsk_demod(y.viewComplex(scratch), mVec.as_ref(), rVec.as_ref(), pVec.as_ref(), mapVec.as_ref(),
                               syms.as_mut_ref(), scratch.allocator()),
        "apskdemod", "numkit:apskdemod:InvalidConstellation", "apskdemod: invalid APSK constellation parameters");

    Value symsVal = ops::fromBufferDouble(y.dims(), syms.as_ref(), mr);
    return bitMode ? unpackBits2D(symsVal, bitsPerSymbolPow2(nTot, "apskdemod"), "apskdemod", mr) : symsVal;
}

Value fskmod(const Value &x, const Value &m, const Value &freqSep, const Value &nsamp,
             const Value &fs, const Value &arg6, const Value &arg7, keel::Allocator *mr)
{
    const keel::i32 mVal = keel::as<keel::i32>(m.toScalar());
    const keel::f64 sepVal = freqSep.toScalar();
    const keel::i32 nVal = keel::as<keel::i32>(nsamp.toScalar());
    const keel::f64 fsVal = !fs.isEmpty() ? fs.toScalar() : 1.0;
    if (mVal < 2) throw Error("fskmod: M must be >= 2", 0, 0, "fskmod", "", "numkit:fskmod:badM");
    if (sepVal <= 0.0 || nVal <= 0 || fsVal <= 0.0)
        throw Error("fskmod: freq_sep / nsamp / fs must be positive", 0, 0, "fskmod", "", "numkit:fskmod:badparam");

    keel::String cont("cont");
    keel::String ord("gray");
    auto absorb = [&](const Value &v) {
        if (!detail::isText(v)) return;
        const keel::String s = v.toString();
        if (s == "gray" || s == "bin") ord = s.clone();
        else if (s == "cont" || s == "discont") cont = s.clone();
    };
    absorb(arg6);
    absorb(arg7);

    const keel::usize nSym = x.numel();
    const keel::usize nOut = nSym * keel::as<keel::usize>(nVal);
    Value out = Value::matrix(nOut, 1, ValueType::COMPLEX, mr);
    if (nOut == 0u) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto syms = detail::toInt32Scratch(x, scratch);
    (void)stem::comm::fsk_mod(syms.as_ref(), mVal, sepVal, nVal, fsVal, cont == "cont",
                              detail::parseSymbolOrder(ord), {out.complexDataMut(), nOut});
    return out;
}

Value fskdemod(const Value &y, const Value &m, const Value &freqSep, const Value &nsamp,
               const Value &fs, const Value &symbolOrder, keel::Allocator *mr)
{
    const keel::i32 mVal = keel::as<keel::i32>(m.toScalar());
    const keel::f64 sepVal = freqSep.toScalar();
    const keel::i32 nVal = keel::as<keel::i32>(nsamp.toScalar());
    const keel::f64 fsVal = !fs.isEmpty() ? fs.toScalar() : 1.0;
    if (mVal < 2) throw Error("fskdemod: M must be >= 2", 0, 0, "fskdemod", "", "numkit:fskdemod:badM");
    if (sepVal <= 0.0 || nVal <= 0 || fsVal <= 0.0)
        throw Error("fskdemod: freq_sep / nsamp / fs must be positive", 0, 0, "fskdemod", "", "numkit:fskdemod:badparam");

    const keel::String ord = detail::isText(symbolOrder) ? symbolOrder.toString() : keel::String("gray");
    const keel::usize nSym = y.numel() / keel::as<keel::usize>(nVal);
    Value out = Value::matrix(nSym, 1, ValueType::DOUBLE, mr);
    if (nSym == 0u) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::i32> syms(nSym, 0, scratch.allocator());
    (void)stem::comm::fsk_demod(y.viewComplex(scratch), mVal, sepVal, nVal, fsVal,
                                detail::parseSymbolOrder(ord), syms.as_mut_ref(), scratch.allocator());
    keel::vmath::convert(syms.as_ref(), keel::MutArrayRef<keel::f64>(out.doubleDataMut(), nSym));
    return out;
}

Value ofdmmod(const Value &x, const Value &nfft, const Value &cplen,
              const Value &, const Value &, const Value &, const Value &, const Value &,
              keel::Allocator *mr)
{
    const keel::i32 nfftVal = keel::as<keel::i32>(nfft.toScalar());
    const keel::i32 cpVal = keel::as<keel::i32>(cplen.toScalar());
    if (nfftVal <= 0 || cpVal < 0)
        throw Error("ofdmmod: bad nfft / cplen", 0, 0, "ofdmmod", "", "numkit:ofdmmod:badparam");
    if (keel::as<keel::i32>(x.dims().rows()) != nfftVal)
        throw Error("ofdmmod: in must have nfft rows", 0, 0, "ofdmmod", "", "numkit:ofdmmod:size");
    const keel::usize nfftU = keel::as<keel::usize>(nfftVal);
    const keel::usize cpU = keel::as<keel::usize>(cpVal);
    const keel::usize nSym = x.dims().cols();
    const keel::usize nOut = (nfftU + cpU) * nSym;
    Value out = Value::matrix(nOut, 1, ValueType::COMPLEX, mr);
    if (nSym == 0u) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    (void)stem::comm::ofdm_mod(x.viewMatComplex(scratch), cpU, {out.complexDataMut(), nOut}, scratch.allocator());
    return out;
}

Value ofdmdemod(const Value &y, const Value &nfft, const Value &cplen, const Value &symOffset,
                const Value &, const Value &, const Value &, const Value &,
                keel::Allocator *mr)
{
    const keel::i32 nfftVal = keel::as<keel::i32>(nfft.toScalar());
    const keel::i32 cpVal = keel::as<keel::i32>(cplen.toScalar());
    if (nfftVal <= 0 || cpVal < 0)
        throw Error("ofdmdemod: bad nfft / cplen", 0, 0, "ofdmdemod", "", "numkit:ofdmdemod:badparam");
    const keel::usize nfftU = keel::as<keel::usize>(nfftVal);
    const keel::usize cpU = keel::as<keel::usize>(cpVal);
    const keel::usize perSym = nfftU + cpU;
    if (y.numel() % perSym != 0u)
        throw Error("ofdmdemod: input length must be a multiple of (nfft + cplen)", 0, 0, "ofdmdemod", "", "numkit:ofdmdemod:size");
    keel::i32 symOffVal = !symOffset.isEmpty() ? keel::as<keel::i32>(symOffset.toScalar()) : cpVal;
    if (symOffVal < 0 || symOffVal > cpVal) symOffVal = cpVal;
    const keel::usize nSym = y.numel() / perSym;
    Value out = Value::matrix(nfftU, nSym, ValueType::COMPLEX, mr);
    if (nSym == 0u) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    (void)stem::comm::ofdm_demod(
        y.viewComplex(scratch), cpU, keel::as<keel::usize>(symOffVal),
        keel::MutMatRef<keel::c64>(keel::MutArrayRef<keel::c64>(out.complexDataMut(), nfftU * nSym), nfftU, nSym),
        scratch.allocator());
    return out;
}

} // namespace numkit::comm
