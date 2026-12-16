// OFDM modulation & demodulation builtins (`ofdmmod`, `ofdmdemod`).

#include "comm_internal.hpp"
#include <numkit/comm.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::comm {

namespace {

void parseOversampPair(const Value &keyVal, const Value &numVal, const Value &trailing,
                       keel::StringRef fn, keel::f64 &osOut)
{
    if (!trailing.isUnset() && !trailing.isEmpty())
        throw Error(keel::format("{}: unexpected trailing arguments", fn),
                    0, 0, fn, "", keel::format("numkit:{}:BadNV", fn));
    if (!keyVal.isText() || !keyVal.toString().equals_ignore_ascii_case("OversamplingFactor") || numVal.isUnset())
        throw Error(keel::format("{}: expected 'OversamplingFactor', value", fn),
                    0, 0, fn, "", keel::format("numkit:{}:BadNV", fn));
    osOut = argcheck::expectedReal(numVal, 0, "OversamplingFactor", fn);
    if (!keel::is_finite(osOut) || osOut < 1.0)
        throw Error(keel::format("{}: OversamplingFactor must be >= 1", fn),
                    0, 0, fn, "", keel::format("numkit:{}:BadOversamp", fn));
}

void parseOfdmModOpts(const Value &a4, const Value &a5, const Value &a6, const Value &a7, const Value &a8,
                      Value &nullIdxOut, Value &pilotIdxOut, Value &pilotsOut, keel::f64 &osOut)
{
    nullIdxOut = Value::Empty;
    pilotIdxOut = Value::Empty;
    pilotsOut = Value::Empty;
    osOut = 1.0;
    if (a4.isUnset()) return;
    if (a4.isText()) { parseOversampPair(a4, a5, a6, "ofdmmod", osOut); return; }
    nullIdxOut = a4;
    if (a5.isUnset()) return;
    if (a5.isText()) { parseOversampPair(a5, a6, a7, "ofdmmod", osOut); return; }
    pilotIdxOut = a5;
    if (a6.isUnset())
        throw Error("ofdmmod: pilots must be specified when pilotidx is provided",
                    0, 0, "ofdmmod", "", "numkit:ofdmmod:MissingPilots");
    pilotsOut = a6;
    if (a7.isUnset()) return;
    parseOversampPair(a7, a8, Value(), "ofdmmod", osOut);
}

void parseOfdmDemodOpts(const Value &a4, const Value &a5, const Value &a6, const Value &a7, const Value &a8,
                        bool &hasSymOff, keel::usize &symOffOut, Value &nullIdxOut, Value &pilotIdxOut,
                        keel::f64 &osOut)
{
    hasSymOff = false;
    symOffOut = keel::Limits<keel::usize>::kMax;
    nullIdxOut = Value::Empty;
    pilotIdxOut = Value::Empty;
    osOut = 1.0;
    if (a4.isUnset()) return;
    if (a4.isText()) { parseOversampPair(a4, a5, a6, "ofdmdemod", osOut); return; }
    if (!a4.isEmpty()) {
        const keel::i32 s = argcheck::expectedInteger(
            argcheck::expectedReal(a4, 4, "symoffset", "ofdmdemod"), 4, "symoffset", "ofdmdemod");
        if (s < 0)
            throw Error("ofdmdemod: symoffset must be non-negative", 0, 0, "ofdmdemod", "", "numkit:ofdmdemod:badSymOff");
        hasSymOff = true;
        symOffOut = keel::as<keel::usize>(s);
    }
    if (a5.isUnset()) return;
    if (a5.isText()) { parseOversampPair(a5, a6, a7, "ofdmdemod", osOut); return; }
    nullIdxOut = a5;
    if (a6.isUnset()) return;
    if (a6.isText()) { parseOversampPair(a6, a7, a8, "ofdmdemod", osOut); return; }
    pilotIdxOut = a6;
    if (a7.isUnset()) return;
    parseOversampPair(a7, a8, Value(), "ofdmdemod", osOut);
}

keel::Array<keel::usize> convertIdx1To0(const Value &v, keel::usize nfft, keel::StringRef fn, keel::ArenaTemp &scratch)
{
    if (v.isEmpty()) return keel::Array<keel::usize>(scratch.allocator());
    const auto dv = coerce::viewDouble(v, scratch);
    keel::Array<keel::usize> out(dv.size(), 0u, scratch.allocator());
    detail::throwIfErr(
        stem::comm::convert_ofdm_indices_1to0(dv, nfft, out.as_mut_ref()),
        fn, keel::format("numkit:{}:BadSubcIdx", fn).as_ref(),
        keel::format("{}: subcarrier indices must be integers in [1, Nfft]", fn).as_ref());
    return out;
}

} // namespace

Value ofdmmod(const Value &x, const Value &nfft, const Value &cplen,
              const Value &arg4, const Value &arg5, const Value &arg6, const Value &arg7, const Value &arg8,
              keel::Allocator *mr)
{
    const keel::i32 nfftVal = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(nfft, 2, "nfft", "ofdmmod"), 2, "nfft", "ofdmmod");
    if (nfftVal < 2)
        throw Error("ofdmmod: nfft must be >= 2", 0, 0, "ofdmmod", "", "numkit:ofdmmod:badparam");
    const keel::usize nfftU = keel::as<keel::usize>(nfftVal);

    Value nullVal, pilotVal, pilotsData;
    keel::f64 os = 1.0;
    parseOfdmModOpts(arg4, arg5, arg6, arg7, arg8, nullVal, pilotVal, pilotsData, os);

    const auto &xd = x.dims();
    const keel::usize nData = xd.rows();
    const keel::usize nSym = xd.cols();
    const keel::usize nTx = (xd.ndim() > 2u) ? xd.pages() : 1u;
    if (x.numel() != nData * nSym * nTx || nData == 0u || nSym == 0u)
        throw Error("ofdmmod: input grid must be 2-D or 3-D numeric", 0, 0, "ofdmmod", "", "numkit:ofdmmod:size");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::usize> cpLens(nSym, 0u, scratch.allocator());
    detail::throwIfErr(
        stem::comm::parse_ofdm_cplens(coerce::viewDouble(cplen, scratch), nSym, nfftU, cpLens.as_mut_ref()),
        "ofdmmod", "numkit:ofdmmod:badparam", "ofdmmod: cplen must satisfy 0 <= cplen <= nfft");
    const auto null0 = convertIdx1To0(nullVal, nfftU, "ofdmmod", scratch);
    const auto pilot0 = convertIdx1To0(pilotVal, nfftU, "ofdmmod", scratch);
    if (nData + null0.size() + pilot0.size() != nfftU)
        throw Error("ofdmmod: data rows must equal nfft - numel(nullidx) - numel(pilotidx)",
                    0, 0, "ofdmmod", "", "numkit:ofdmmod:size");

    const keel::usize totalSamples = stem::comm::ofdm_total_samples(cpLens.as_ref(), nfftU, os);

    keel::Array<keel::c64> cbuf(totalSamples * nTx, keel::c64(0.0, 0.0), scratch.allocator());
    const keel::ArrayRef<keel::c64> pilRef = pilotsData.isEmpty()
        ? keel::ArrayRef<keel::c64>{} : coerce::viewComplex(pilotsData, scratch);
    detail::throwIfErr(
        stem::comm::ofdm_mod_ex(
            coerce::viewComplex(x, scratch), nData, nSym, nTx, nfftU, cpLens.as_ref(), null0.as_ref(), pilot0.as_ref(),
            pilRef, os, keel::MutMatRef<keel::c64>(cbuf.as_mut_ref(), totalSamples, nTx), scratch.allocator()),
        "ofdmmod", "numkit:ofdmmod:badConfig", "ofdmmod: invalid subcarrier/pilot configuration");

    const ValueType outTy = detail::isSinglePrecision(x) ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX;
    return fromBuffer(Dims(totalSamples, nTx), cbuf.as_ref(), outTy, mr);
}

void ofdmdemod(const Value &y, const Value &nfft, const Value &cplen, const Value &symOffset,
               const Value &arg5, const Value &arg6, const Value &arg7, const Value &arg8,
               keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i32 nfftVal = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(nfft, 2, "nfft", "ofdmdemod"), 2, "nfft", "ofdmdemod");
    if (nfftVal < 2)
        throw Error("ofdmdemod: nfft must be >= 2", 0, 0, "ofdmdemod", "", "numkit:ofdmdemod:badparam");
    const keel::usize nfftU = keel::as<keel::usize>(nfftVal);

    bool hasSymOff = false;
    keel::usize symOffVal = keel::Limits<keel::usize>::kMax;
    Value nullVal, pilotVal;
    keel::f64 os = 1.0;
    parseOfdmDemodOpts(symOffset, arg5, arg6, arg7, arg8, hasSymOff, symOffVal, nullVal, pilotVal, os);

    const auto &yd = y.dims();
    if (y.numel() != yd.rows() * yd.cols() || yd.rows() == 0u || yd.cols() == 0u)
        throw Error("ofdmdemod: input signal must be a non-empty 2-D matrix or column vector",
                    0, 0, "ofdmdemod", "", "numkit:ofdmdemod:size");
    const keel::usize nTime = yd.rows();
    const keel::usize nRx = yd.cols();

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto cpRaw = coerce::viewDouble(cplen, scratch);
    const keel::usize nfftOs = keel::as<keel::usize>(keel::round(keel::as<keel::f64>(nfftU) * os));
    keel::usize nSym = 0u;
    if (cpRaw.size() > 1u) {
        nSym = cpRaw.size();
    } else if (cpRaw.size() == 1u) {
        const keel::usize cpOs0 = keel::as<keel::usize>(keel::round(cpRaw[0] * os));
        const keel::usize perSym = nfftOs + cpOs0;
        if (perSym == 0u || (nTime % perSym) != 0u)
            throw Error("ofdmdemod: input length must be a multiple of (nfft + cplen)*os",
                        0, 0, "ofdmdemod", "", "numkit:ofdmdemod:size");
        nSym = nTime / perSym;
    } else {
        throw Error("ofdmdemod: cplen must be non-empty", 0, 0, "ofdmdemod", "", "numkit:ofdmdemod:badparam");
    }

    keel::Array<keel::usize> cpLens(nSym, 0u, scratch.allocator());
    detail::throwIfErr(
        stem::comm::parse_ofdm_cplens(cpRaw, nSym, nfftU, cpLens.as_mut_ref()),
        "ofdmdemod", "numkit:ofdmdemod:badparam", "ofdmdemod: invalid cplen");
    const auto null0 = convertIdx1To0(nullVal, nfftU, "ofdmdemod", scratch);
    const auto pilot0 = convertIdx1To0(pilotVal, nfftU, "ofdmdemod", scratch);
    const keel::usize nPilots = pilot0.size();
    if (null0.size() + nPilots >= nfftU)
        throw Error("ofdmdemod: too many null/pilot subcarriers", 0, 0, "ofdmdemod", "", "numkit:ofdmdemod:badSubcIdx");
    const keel::usize nData = nfftU - null0.size() - nPilots;

    keel::Array<keel::c64> dataBuf(nData * nSym * nRx, keel::c64(0.0, 0.0), scratch.allocator());
    keel::Array<keel::c64> pilotBuf((outs.size() >= 2u ? nPilots * nSym * nRx : 0u),
                                    keel::c64(0.0, 0.0), scratch.allocator());
    detail::throwIfErr(
        stem::comm::ofdm_demod_ex(
            keel::MatRef<keel::c64>(coerce::viewComplex(y, scratch), nTime, nRx), nfftU, cpLens.as_ref(),
            hasSymOff ? symOffVal : keel::Limits<keel::usize>::kMax, null0.as_ref(), pilot0.as_ref(), os,
            dataBuf.as_mut_ref(), pilotBuf.as_mut_ref(), scratch.allocator()),
        "ofdmdemod", "numkit:ofdmdemod:badSymOff", "ofdmdemod: invalid length or symoffset > cplen");

    const ValueType outTy = detail::isSinglePrecision(y) ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX;
    const Dims dataDims = (nRx > 1u) ? Dims(nData, nSym, nRx) : Dims(nData, nSym);
    if (!outs.empty()) outs[0] = fromBuffer(dataDims, dataBuf.as_ref(), outTy, mr);
    if (outs.size() >= 2u) {
        const Dims pilotDims = (nRx > 1u) ? Dims(nPilots, nSym, nRx) : Dims(nPilots, nSym);
        outs[1] = fromBuffer(pilotDims, pilotBuf.as_ref(), outTy, mr);
    }
}

} // namespace numkit::comm
