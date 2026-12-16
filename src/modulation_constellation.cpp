// Generic QAM, APSK, and FSK modulation/demodulation builtins.

#include "comm_internal.hpp"
#include <numkit/comm.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::comm {

namespace {

void parseApskTail(keel::ArrayRef<Value> opts, keel::ArrayRef<keel::usize> rings, keel::usize nTot,
                   keel::StringRef fn, bool isMod, Value &po, Value &mp,
                   detail::ModNvOpts *modOpts, detail::DemodNvOpts *demodOpts,
                   keel::Allocator *mr)
{
    po = Value::Empty;
    mp = Value::Empty;
    if (!opts.empty() && !opts[0].isText()) {
        po = opts[0];
        opts = opts.slice(1u);
    }
    if (!opts.empty() && !opts[0].isText()) {
        mp = opts[0];
        opts = opts.slice(1u);
    }
    enum class ApskMapKind : keel::u8 { ContourwiseGray = 0, EqualGray = 1, Sequential = 2, Custom = 3 };
    ApskMapKind mapKind = mp.isEmpty() ? ApskMapKind::ContourwiseGray : ApskMapKind::Custom;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<Value> remNv(scratch.allocator());
    // Forward SymbolMapping/CustomSymbolMapping and collect remaining standard NV options cleanly.
    // Split sequentially via ArgParser without duplicating parseModNv/parseDemodNv logic.
    if (!opts.empty()) {
        argcheck::ArgParser parser(opts, fn, 3u);
        keel::Array<Value> nvOnly(scratch.allocator());
        parser.forEachRawNvPair([&](keel::StringRef rawKey, const Value &val) {
            const keel::String key = detail::toLowerAscii(rawKey);
            if (key == "symbolmapping") {
                if (val.isText()) {
                    const keel::String vs = detail::toLowerAscii(val.toString());
                    if (vs == "contourwise-gray") {
                        mapKind = ApskMapKind::ContourwiseGray;
                    } else if (vs == "gray") {
                        mapKind = ApskMapKind::EqualGray;
                    } else if (vs == "custom" || vs == "bin" || vs == "binary") {
                        mapKind = ApskMapKind::Sequential;
                    } else {
                        throw Error(keel::format("{}: invalid SymbolMapping '{}'", fn, vs),
                                    0, 0, fn, "", keel::format("numkit:{}:BadMapping", fn));
                    }
                } else {
                    mp = val;
                    mapKind = ApskMapKind::Custom;
                }
            } else if (key == "customsymbolmapping") {
                mp = val;
                mapKind = ApskMapKind::Custom;
            } else {
                const Value pair[2] = {Value::fromString(rawKey, scratch.allocator()), val};
                if (isMod && modOpts) detail::parseModNv(keel::ArrayRef<Value>(pair, 2u), fn, false, true, *modOpts);
                else if (!isMod && demodOpts) detail::parseDemodNv(keel::ArrayRef<Value>(pair, 2u), fn, false, *demodOpts);
            }
        }, keel::format("numkit:{}:BadNV", fn));
    }
    if (mapKind == ApskMapKind::ContourwiseGray || mapKind == ApskMapKind::EqualGray) {
        mp = Value::matrix(1u, nTot, ValueType::DOUBLE, mr);
        keel::Array<keel::i32> grayMap(nTot, 0, scratch.allocator());
        const keel::Error err = (mapKind == ApskMapKind::ContourwiseGray)
            ? stem::comm::apsk_contourwise_gray_mapping(rings, grayMap.as_mut_ref())
            : stem::comm::apsk_gray_mapping_strict(rings, grayMap.as_mut_ref());
        detail::throwIfErr(
            err, fn, keel::format("numkit:{}:BadMapping", fn).as_ref(),
            mapKind == ApskMapKind::EqualGray
                ? "apsk: 'gray' SymbolMapping requires equal power-of-2 ring sizes"
                : "apsk: 'contourwise-gray' requires ring sizes divisible by 4 and power-of-2 total M");
        keel::vmath::convert(grayMap.as_ref(), keel::MutArrayRef<keel::f64>(mp.dataMut<keel::f64>(), nTot));
    }
}

keel::Array<keel::c64> buildApskConstellation(
    const Value &mVal, const Value &radiiVal, keel::ArrayRef<Value> opts,
    keel::StringRef fn, bool isMod, detail::ModNvOpts *modOpts, detail::DemodNvOpts *demodOpts,
    keel::ArenaTemp &scratch, keel::Allocator *mr)
{
    if (!mVal.isNumeric() || mVal.isComplex() || !radiiVal.isNumeric() || radiiVal.isComplex())
        throw Error(keel::format("{}: M and radii must be real numeric vectors", fn),
                    0, 0, fn, "", keel::format("numkit:{}:BadM", fn));
    const auto mD = coerce::viewDouble(mVal, scratch);
    if (mD.size() < 2u)
        throw Error(keel::format("{}: M must contain at least 2 rings", fn),
                    0, 0, fn, "", keel::format("numkit:{}:BadM", fn));
    keel::Array<keel::usize> rings(mD.size(), 0u, scratch.allocator());
    const auto totRes = stem::comm::apsk_validate_ring_sizes(mD, rings.as_mut_ref());
    if (!totRes.is_ok())
        throw Error(keel::format("{}: M must contain positive integers >= 1", fn),
                    0, 0, fn, "", keel::format("numkit:{}:BadM", fn));
    const keel::usize nTot = *totRes;
    const auto rD = coerce::viewDouble(radiiVal, scratch);
    if (rD.size() != rings.size())
        throw Error(keel::format("{}: M and radii must have equal length", fn),
                    0, 0, fn, "", keel::format("numkit:{}:DimMismatch", fn));

    Value po, mp;
    parseApskTail(opts, rings.as_ref(), nTot, fn, isMod, po, mp, modOpts, demodOpts, mr);
    if (!po.isEmpty() && po.numel() != 1u && po.numel() != rings.size())
        throw Error(keel::format("{}: phaseoffset length must match M", fn),
                    0, 0, fn, "", keel::format("numkit:{}:PhaseLen", fn));
    if (!mp.isEmpty() && mp.numel() != nTot)
        throw Error(keel::format("{}: SymbolMapping length must equal sum(M)", fn),
                    0, 0, fn, "", keel::format("numkit:{}:MappingLen", fn));

    keel::Array<keel::f64> pVec(scratch.allocator());
    if (po.numel() == 1u) {
        pVec.resize(rings.size(), coerce::viewDouble(po, scratch)[0]);
    } else if (po.numel() > 0u) {
        const auto pv = coerce::viewDouble(po, scratch);
        pVec.resize(pv.size(), 0.0);
        keel::copy_n(pv.data(), pv.size(), pVec.data());
    }
    keel::Array<keel::i32> mapVec(scratch.allocator());
    if (!mp.isEmpty()) {
        mapVec.resize(nTot, 0);
        if (!stem::comm::validate_permutation_0_to_m(
                coerce::viewDouble(mp, scratch), nTot, mapVec.as_mut_ref(), scratch.allocator()))
            throw Error(keel::format("{}: SymbolMapping must be a permutation of 0..sum(M)-1", fn),
                        0, 0, fn, "", keel::format("numkit:{}:Mapping", fn));
    }
    auto res = stem::comm::apsk_constellation_mapped(
        rings.as_ref(), rD, pVec.as_ref(), mapVec.as_ref(), scratch.allocator());
    if (!res.is_ok())
        throw Error(keel::format("{}: invalid APSK constellation parameters", fn),
                    0, 0, fn, "", keel::format("numkit:{}:InvalidConstellation", fn));
    return keel::move(*res);
}

Value scaleConstellationUnitPower(const Value &c, keel::StringRef fn, keel::Allocator *mr)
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
        keel::Array<keel::c64> out(m, keel::c64(0.0, 0.0), scratch.allocator());
        keel::discard(stem::comm::scale_unit_power_complex(coerce::viewComplex(c, scratch), out.as_mut_ref()));
        return fromBuffer(c.dims(), out.as_ref(), ValueType::COMPLEX, mr);
    }
    keel::Array<keel::f64> out(m, 0.0, scratch.allocator());
    keel::discard(stem::comm::scale_unit_power_real(coerce::viewDouble(c, scratch), out.as_mut_ref()));
    return fromBuffer(c.dims(), out.as_ref(), ValueType::DOUBLE, mr);
}

} // namespace

Value genqammod(const Value &x, const Value &constellation, keel::ArrayRef<Value> opts,
                keel::Allocator *mr)
{
    detail::ModNvOpts nvOpts;
    detail::parseModNv(opts, "genqammod", true, false, nvOpts);

    const bool cSng = detail::isSinglePrecision(constellation);
    Value c = nvOpts.unitAvgPower ? scaleConstellationUnitPower(constellation, "genqammod", mr) : constellation;
    const keel::usize mTotal = c.numel();
    if (mTotal == 0u)
        throw Error("genqammod: constellation must be non-empty", 0, 0, "genqammod", "", "numkit:genqammod:EmptyConst");

    Value xEff = nvOpts.bitInput
        ? detail::packBits2D(x, detail::bitsPerSymbolPow2(mTotal, "genqammod"), "genqammod", mr)
        : x;
    if ((!xEff.isNumeric() && !xEff.isLogical()) || xEff.isComplex())
        throw Error("genqammod: input must be real numeric", 0, 0, "genqammod", "", "numkit:genqammod:InputType");

    const keel::usize n = xEff.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::i32> syms(n, 0, scratch.allocator());
    detail::throwIfErr(
        stem::comm::check_and_convert_symbols(coerce::viewDouble(xEff, scratch), keel::as<keel::i32>(mTotal), syms.as_mut_ref()),
        "genqammod", "numkit:genqammod:OutOfRange", "genqammod: index out of range [0, M-1]");

    if (c.isComplex()) {
        keel::Array<keel::c64> cbuf(n, keel::c64(0.0, 0.0), scratch.allocator());
        if (n > 0u) keel::discard(stem::comm::genqam_mod(syms.as_ref(), coerce::viewComplex(c, scratch), cbuf.as_mut_ref()));
        return fromBuffer(xEff.dims(), cbuf.as_ref(),
                                 cSng ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX, mr);
    }
    keel::Array<keel::f64> rbuf(n, 0.0, scratch.allocator());
    if (n > 0u) keel::discard(stem::comm::genqam_mod_real(syms.as_ref(), coerce::viewDouble(c, scratch), rbuf.as_mut_ref()));
    return fromBuffer(xEff.dims(), rbuf.as_ref(),
                             cSng ? ValueType::SINGLE : ValueType::DOUBLE, mr);
}

Value genqamdemod(const Value &y, const Value &constellation, keel::ArrayRef<Value> opts,
                  keel::Allocator *mr)
{
    detail::DemodNvOpts nvOpts;
    detail::parseDemodNv(opts, "genqamdemod", true, nvOpts);

    Value c = nvOpts.unitAvgPower ? scaleConstellationUnitPower(constellation, "genqamdemod", mr) : constellation;
    if (c.numel() == 0u)
        throw Error("genqamdemod: constellation must be non-empty", 0, 0, "genqamdemod", "", "numkit:genqamdemod:EmptyConst");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    return detail::demodConstellation(y, coerce::viewComplex(c, scratch), nvOpts, "genqamdemod", mr);
}

Value apskmod(const Value &x, const Value &m, const Value &radii, keel::ArrayRef<Value> opts,
              keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    detail::ModNvOpts nvOpts;
    const auto cset = buildApskConstellation(m, radii, opts, "apskmod", true, &nvOpts, nullptr, scratch, mr);

    Value xEff = nvOpts.bitInput
        ? detail::packBits2D(x, detail::bitsPerSymbolPow2(cset.size(), "apskmod"), "apskmod", mr)
        : x;
    if ((!xEff.isNumeric() && !xEff.isLogical()) || xEff.isComplex())
        throw Error("apskmod: input must be real numeric", 0, 0, "apskmod", "", "numkit:apskmod:InputType");

    const keel::usize nx = xEff.numel();
    keel::Array<keel::i32> syms(nx, 0, scratch.allocator());
    detail::throwIfErr(
        stem::comm::check_and_convert_symbols(coerce::viewDouble(xEff, scratch), keel::as<keel::i32>(cset.size()), syms.as_mut_ref()),
        "apskmod", "numkit:apskmod:OutOfRange", "apskmod: input index out of range [0, sum(M)-1]");

    keel::Array<keel::c64> cbuf(nx, keel::c64(0.0, 0.0), scratch.allocator());
    if (nx > 0u) keel::discard(stem::comm::genqam_mod(syms.as_ref(), cset.as_ref(), cbuf.as_mut_ref()));
    const ValueType outTy = nvOpts.hasOutType ? nvOpts.outType : ValueType::COMPLEX;
    return fromBuffer(xEff.dims(), cbuf.as_ref(), outTy, mr);
}

Value apskdemod(const Value &y, const Value &m, const Value &radii, keel::ArrayRef<Value> opts,
                keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    detail::DemodNvOpts nvOpts;
    const auto cset = buildApskConstellation(m, radii, opts, "apskdemod", false, nullptr, &nvOpts, scratch, mr);
    return detail::demodConstellation(y, cset.as_ref(), nvOpts, "apskdemod", mr);
}

Value fskmod(const Value &x, const Value &m, const Value &freqSep, const Value &nsamp,
             const Value &fs, const Value &arg6, const Value &arg7, keel::Allocator *mr)
{
    const keel::i32 mVal = argcheck::expectedInteger(argcheck::expectedReal(m, 2, "M", "fskmod"), 2, "M", "fskmod");
    const keel::f64 sepVal = argcheck::expectedReal(freqSep, 3, "freq_sep", "fskmod");
    const keel::i32 nVal = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(nsamp, 4, "nSamp", "fskmod"), 4, "nSamp", "fskmod");
    const keel::f64 fsVal = !fs.isEmpty() ? argcheck::expectedReal(fs, 5, "Fs", "fskmod") : 1.0;
    if (mVal < 2 || !keel::is_finite(sepVal) || sepVal <= 0.0 || !keel::is_finite(fsVal) || fsVal <= 0.0)
        throw Error("fskmod: invalid M, freq_sep, or Fs", 0, 0, "fskmod", "", "numkit:fskmod:badparam");

    keel::String cont("cont");
    stem::comm::SymbolOrder ord = stem::comm::SymbolOrder::Binary;
    auto absorb = [&](const Value &v) {
        if (v.isUnset() || v.isEmpty()) return;
        if (!v.isText())
            throw Error("fskmod: invalid option argument", 0, 0, "fskmod", "", "numkit:fskmod:badopt");
        const keel::String s = v.toString();
        if (s.equals_ignore_ascii_case("cont") || s.equals_ignore_ascii_case("discont")) cont = s.clone();
        else ord = detail::parseSymbolOrderStrict(s, "fskmod");
    };
    absorb(arg6);
    absorb(arg7);

    if ((!x.isNumeric() && !x.isLogical()) || x.isComplex())
        throw Error("fskmod: input must be real numeric", 0, 0, "fskmod", "", "numkit:fskmod:InputType");
    const auto &d = x.dims();
    const bool rowVec = (d.rows() == 1u && d.cols() > 1u);
    const keel::usize h = rowVec ? d.cols() : d.rows();
    const keel::usize w = rowVec ? 1u : d.cols();
    const keel::usize ns = keel::as<keel::usize>(nVal);
    const keel::usize hOut = h * ns;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::i32> syms(x.numel(), 0, scratch.allocator());
    detail::throwIfErr(
        stem::comm::check_and_convert_symbols(coerce::viewDouble(x, scratch), mVal, syms.as_mut_ref()),
        "fskmod", "numkit:fskmod:OutOfRange", "fskmod: symbols must be integers in [0, M-1]");

    Value out = rowVec ? Value::matrix(1u, hOut, ValueType::COMPLEX, mr)
                       : Value::matrix(hOut, w, ValueType::COMPLEX, mr);
    detail::throwIfErr(
        stem::comm::fsk_mod_2d(
            keel::MatRef<keel::i32>(syms.as_ref(), h, w), mVal, sepVal, nVal, fsVal,
            cont.equals_ignore_ascii_case("cont"), ord,
            keel::MutMatRef<keel::c64>({out.dataMut<keel::c64>(), hOut * w}, hOut, w)),
        "fskmod", "numkit:fskmod:Nyquist", "fskmod: invalid frequency separation (exceeds Nyquist)");
    return out;
}

Value fskdemod(const Value &y, const Value &m, const Value &freqSep, const Value &nsamp,
               const Value &fs, const Value &symbolOrder, keel::Allocator *mr)
{
    const keel::i32 mVal = argcheck::expectedInteger(argcheck::expectedReal(m, 2, "M", "fskdemod"), 2, "M", "fskdemod");
    const keel::f64 sepVal = argcheck::expectedReal(freqSep, 3, "freq_sep", "fskdemod");
    const keel::i32 nVal = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(nsamp, 4, "nSamp", "fskdemod"), 4, "nSamp", "fskdemod");
    const keel::f64 fsVal = !fs.isEmpty() ? argcheck::expectedReal(fs, 5, "Fs", "fskdemod") : 1.0;
    if (mVal < 2 || !keel::is_finite(sepVal) || sepVal <= 0.0 || !keel::is_finite(fsVal) || fsVal <= 0.0)
        throw Error("fskdemod: invalid M, freq_sep, or Fs", 0, 0, "fskdemod", "", "numkit:fskdemod:badparam");

    const stem::comm::SymbolOrder ord = (!symbolOrder.isUnset() && !symbolOrder.isEmpty())
        ? detail::parseSymbolOrderStrict(symbolOrder.toString(), "fskdemod")
        : stem::comm::SymbolOrder::Binary;

    const auto &d = y.dims();
    const bool rowVec = (d.rows() == 1u && d.cols() > 1u);
    const keel::usize h = rowVec ? d.cols() : d.rows();
    const keel::usize w = rowVec ? 1u : d.cols();
    const keel::usize ns = keel::as<keel::usize>(nVal);
    if ((h % ns) != 0u)
        throw Error("fskdemod: signal length must be a multiple of nSamp",
                    0, 0, "fskdemod", "", "numkit:fskdemod:size");
    const keel::usize nSym = h / ns;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::i32> syms(nSym * w, 0, scratch.allocator());
    detail::throwIfErr(
        stem::comm::fsk_demod_2d(
            keel::MatRef<keel::c64>(coerce::viewComplex(y, scratch), h, w), mVal, sepVal, nVal, fsVal, ord,
            keel::MutMatRef<keel::i32>(syms.as_mut_ref(), nSym, w), scratch.allocator()),
        "fskdemod", "numkit:fskdemod:Nyquist", "fskdemod: invalid frequency separation (exceeds Nyquist)");
    return fromBuffer(rowVec ? Dims(1u, nSym) : Dims(nSym, w), syms.as_ref(), ValueType::DOUBLE, mr);
}

} // namespace numkit::comm
