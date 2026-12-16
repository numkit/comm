// Analog modulation (PM, AM, FM, SSB) and MSK modulation/demodulation builtins.

#include "comm_internal.hpp"
#include <numkit/comm.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::comm {

namespace {

void checkRealModInput(const Value &x, keel::StringRef fn)
{
    if ((!x.isNumeric() && !x.isLogical()) || x.isComplex())
        throw Error(keel::format("{}: input signal must be real", fn),
                    0, 0, fn, "", keel::format("numkit:{}:RealInput", fn));
}

Value runRealColsPreserveSingle(const Value &x, keel::Allocator *mr,
                                  auto &&fn)
{
    Value out = detail::runRealCols(x, mr, fn);
    return detail::isSinglePrecision(x) ? detail::castOutputDataType(out, ValueType::SINGLE, mr) : out;
}

Value coherentDetect(const Value &y, keel::f64 fc, keel::f64 fs, keel::f64 iniPhase,
                     keel::f64 dcOffset, const Value &num, const Value &den,
                     keel::StringRef fn, keel::Allocator *mr)
{
    checkRealModInput(y, fn);
    const bool hasNum = !num.isUnset() && !num.isEmpty();
    const bool hasDen = !den.isUnset() && !den.isEmpty();
    if (hasNum != hasDen)
        throw Error(keel::format("{}: filter numerator and denominator must both be provided", fn),
                    0, 0, fn, "", keel::format("numkit:{}:UnpairedFilter", fn));

    const auto &d = y.dims();
    const bool wasRow = (d.rows() == 1u && d.cols() >= 1u);
    const keel::usize rows = wasRow ? d.cols() : d.rows();
    const keel::usize cols = wasRow ? 1u : d.cols();
    const ValueType outTy = detail::isSinglePrecision(y) ? ValueType::SINGLE : ValueType::DOUBLE;
    if (rows == 0u || cols == 0u) return Value::matrix(d.rows(), d.cols(), outTy, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto yv = coerce::viewDouble(y, scratch);
    const keel::MatRef<keel::f64> inMat(yv, rows, cols);
    keel::Array<keel::f64> outBuf(rows * cols, 0.0, scratch.allocator());
    const keel::MutMatRef<keel::f64> outMat(outBuf.as_mut_ref(), rows, cols);
    if (hasNum) {
        if (!num.isNumeric() || num.isComplex() || !den.isNumeric() || den.isComplex())
            throw Error(keel::format("{}: filter coefficients must be real numeric", fn),
                        0, 0, fn, "", keel::format("numkit:{}:BadFilter", fn));
        detail::throwIfErr(
            stem::comm::coherent_demod_2d_lpf(inMat, fc, fs, iniPhase, dcOffset,
                                              coerce::viewDouble(num, scratch), coerce::viewDouble(den, scratch),
                                              outMat, scratch.allocator()),
            fn, keel::format("numkit:{}:BadFilter", fn).as_ref(), "invalid LPF filter coefficients");
    } else {
        keel::discard(stem::comm::coherent_demod_2d(inMat, fc, fs, iniPhase, dcOffset, outMat, scratch.allocator()));
    }
    return fromBuffer(d, outBuf.as_ref(), outTy, mr);
}

keel::Array<keel::f64> parseMskInitPhases(const Value &phArg, keel::usize nCols, keel::StringRef fn,
                                          keel::ArenaTemp &scratch)
{
    if (phArg.isUnset() || phArg.isEmpty())
        return keel::Array<keel::f64>(nCols, 0.0, scratch.allocator());
    if (!phArg.isNumeric() || phArg.isComplex())
        throw Error(keel::format("{}: ini_phase must be real numeric", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badInitPhase", fn));
    keel::Array<keel::f64> phases(scratch.allocator());
    if (phArg.numel() == 1u) {
        phases.resize(nCols, phArg.toScalar());
    } else if (phArg.numel() == nCols) {
        const auto pv = coerce::viewDouble(phArg, scratch);
        phases.resize(nCols, 0.0);
        keel::copy_n(pv.data(), nCols, phases.data());
    } else {
        throw Error(keel::format("{}: ini_phase must be scalar or length matching channel count", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badInitPhase", fn));
    }
    if (!stem::comm::validate_msk_init_phases(phases.as_ref()))
        throw Error(keel::format("{}: ini_phase values must be multiples of pi/2", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badInitPhase", fn));
    return phases;
}

} // namespace

Value pmmod(const Value &x, const Value &fc, const Value &fs, const Value &phasedev,
            const Value &iniPhase, keel::Allocator *mr)
{
    checkRealModInput(x, "pmmod");
    const keel::f64 fcV = fc.toScalar();
    const keel::f64 fsV = fs.toScalar();
    const keel::f64 pdV = phasedev.toScalar();
    const keel::f64 iniV = !iniPhase.isEmpty() ? iniPhase.toScalar() : 0.0;
    detail::checkCarrierFreqs(fcV, fsV, "pmmod", "numkit:pmmod:Fs", "numkit:pmmod:Fc", "numkit:pmmod:FsLessThan2Fc");
    if (!(pdV > 0.0)) throw Error("pmmod: phasedev must be positive", 0, 0, "pmmod", "", "numkit:pmmod:InvalidPhaseDev");
    return runRealColsPreserveSingle(x, mr, [&](keel::ArrayRef<keel::f64> in, keel::MutArrayRef<keel::f64> out, keel::Allocator *) {
        keel::discard(stem::comm::pm_mod(in, fcV, fsV, pdV, iniV, out));
    });
}

Value ammod(const Value &x, const Value &fc, const Value &fs, const Value &iniPhase,
            const Value &carrAmp, keel::Allocator *mr)
{
    checkRealModInput(x, "ammod");
    const keel::f64 fcV = fc.toScalar();
    const keel::f64 fsV = fs.toScalar();
    const keel::f64 iniV = !iniPhase.isEmpty() ? iniPhase.toScalar() : 0.0;
    const keel::f64 caV = !carrAmp.isEmpty() ? carrAmp.toScalar() : 0.0;
    detail::checkCarrierFreqs(fcV, fsV, "ammod", "numkit:ammod:Fs", "numkit:ammod:Fc", "numkit:ammod:FsLessThan2Fc");
    return runRealColsPreserveSingle(x, mr, [&](keel::ArrayRef<keel::f64> in, keel::MutArrayRef<keel::f64> out, keel::Allocator *) {
        keel::discard(stem::comm::am_mod(in, fcV, fsV, iniV, caV, out));
    });
}

Value fmmod(const Value &x, const Value &fc, const Value &fs, const Value &freqdev,
            const Value &iniPhase, keel::Allocator *mr)
{
    checkRealModInput(x, "fmmod");
    const keel::f64 fcV = fc.toScalar();
    const keel::f64 fsV = fs.toScalar();
    const keel::f64 fdV = freqdev.toScalar();
    const keel::f64 iniV = !iniPhase.isEmpty() ? iniPhase.toScalar() : 0.0;
    if (!(fsV > 0.0)) throw Error("fmmod: Fs must be positive", 0, 0, "fmmod", "", "numkit:fmmod:Fs");
    if (fcV < 0.0) throw Error("fmmod: Fc must be non-negative", 0, 0, "fmmod", "", "numkit:fmmod:Fc");
    if (fsV < 2.0 * fcV) throw Error("fmmod: Fs must be >= 2*Fc", 0, 0, "fmmod", "", "numkit:fmmod:FsLessThan2Fc");
    if (!(fdV > 0.0)) throw Error("fmmod: freqdev must be positive", 0, 0, "fmmod", "", "numkit:fmmod:InvalidFreqdev");
    return runRealColsPreserveSingle(x, mr, [&](keel::ArrayRef<keel::f64> in, keel::MutArrayRef<keel::f64> out, keel::Allocator *) {
        keel::discard(stem::comm::fm_mod(in, fcV, fsV, fdV, iniV, out));
    });
}

Value pmdemod(const Value &y, const Value &fc, const Value &fs, const Value &phasedev,
              const Value &iniPhase, keel::Allocator *mr)
{
    const keel::f64 fcV = fc.toScalar();
    const keel::f64 fsV = fs.toScalar();
    const keel::f64 pdV = phasedev.toScalar();
    const keel::f64 iniV = !iniPhase.isEmpty() ? iniPhase.toScalar() : 0.0;
    detail::checkCarrierFreqs(fcV, fsV, "pmdemod", "numkit:pmdemod:Fs", "numkit:pmdemod:Fc", "numkit:pmdemod:FsLessThan2Fc");
    if (!(pdV > 0.0)) throw Error("pmdemod: phasedev must be positive", 0, 0, "pmdemod", "", "numkit:pmdemod:InvalidPhaseDev");
    return runRealColsPreserveSingle(y, mr, [&](keel::ArrayRef<keel::f64> in, keel::MutArrayRef<keel::f64> out, keel::Allocator *alloc) {
        keel::discard(stem::comm::pm_demod(in, fcV, fsV, pdV, iniV, out, alloc));
    });
}

Value fmdemod(const Value &y, const Value &fc, const Value &fs, const Value &freqdev,
              const Value &iniPhase, keel::Allocator *mr)
{
    const keel::f64 fcV = fc.toScalar();
    const keel::f64 fsV = fs.toScalar();
    const keel::f64 fdV = freqdev.toScalar();
    const keel::f64 iniV = !iniPhase.isEmpty() ? iniPhase.toScalar() : 0.0;
    detail::checkCarrierFreqs(fcV, fsV, "fmdemod", "numkit:fmdemod:Fs", "numkit:fmdemod:Fc", "numkit:fmdemod:FsLessThan2Fc");
    if (!(fdV > 0.0)) throw Error("fmdemod: freqdev must be positive", 0, 0, "fmdemod", "", "numkit:fmdemod:InvalidFreqDev");
    return runRealColsPreserveSingle(y, mr, [&](keel::ArrayRef<keel::f64> in, keel::MutArrayRef<keel::f64> out, keel::Allocator *alloc) {
        keel::discard(stem::comm::fm_demod(in, fcV, fsV, fdV, iniV, out, alloc));
    });
}

Value amdemod(const Value &y, const Value &fc, const Value &fs, const Value &iniPhase,
              const Value &carrAmp, const Value &num, const Value &den, keel::Allocator *mr)
{
    const keel::f64 fcV = fc.toScalar();
    const keel::f64 fsV = fs.toScalar();
    const keel::f64 iniV = !iniPhase.isEmpty() ? iniPhase.toScalar() : 0.0;
    const keel::f64 caV = !carrAmp.isEmpty() ? carrAmp.toScalar() : 0.0;
    detail::checkCarrierFreqs(fcV, fsV, "amdemod", "numkit:demod:Fs", "numkit:demod:Fc", "numkit:demod:FsLessThan2Fc");
    return coherentDetect(y, fcV, fsV, iniV, caV, num, den, "amdemod", mr);
}

Value ssbmod(const Value &x, const Value &fc, const Value &fs, const Value &iniPhase,
             const Value &sideband, keel::Allocator *mr)
{
    checkRealModInput(x, "ssbmod");
    const keel::f64 fcV = fc.toScalar();
    const keel::f64 fsV = fs.toScalar();
    const keel::f64 iniV = !iniPhase.isEmpty() ? iniPhase.toScalar() : 0.0;
    detail::checkCarrierFreqs(fcV, fsV, "ssbmod", "numkit:ssbmod:Fs", "numkit:ssbmod:Fc", "numkit:ssbmod:Fs2Fc", true);
    bool upper = false;
    if (!sideband.isEmpty()) {
        if (!sideband.isText())
            throw Error("ssbmod: method must be a string ('upper')", 0, 0, "ssbmod", "", "numkit:ssbmod:InvStr");
        const keel::String m = detail::toLowerAscii(sideband.toString());
        upper = m.contains("up");
        if (!upper && !m.empty())
            throw Error("ssbmod: method must be 'upper'", 0, 0, "ssbmod", "", "numkit:ssbmod:InvStr");
    }
    return runRealColsPreserveSingle(x, mr, [&](keel::ArrayRef<keel::f64> in, keel::MutArrayRef<keel::f64> out, keel::Allocator *alloc) {
        keel::discard(stem::comm::ssb_mod(in, fcV, fsV, iniV, upper, out, alloc));
    });
}

Value ssbdemod(const Value &y, const Value &fc, const Value &fs, const Value &iniPhase,
               const Value &num, const Value &den, keel::Allocator *mr)
{
    const keel::f64 fcV = fc.toScalar();
    const keel::f64 fsV = fs.toScalar();
    const keel::f64 iniV = !iniPhase.isEmpty() ? iniPhase.toScalar() : 0.0;
    detail::checkCarrierFreqs(fcV, fsV, "ssbdemod", "numkit:demod:Fs", "numkit:demod:Fc", "numkit:demod:FsLessThan2Fc");
    return coherentDetect(y, fcV, fsV, iniV, 0.0, num, den, "ssbdemod", mr);
}

void mskmod(const Value &x, const Value &nsamp, const Value &arg3, const Value &arg4,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i32 nSamp = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(nsamp, 2, "nSamp", "mskmod"), 2, "nSamp", "mskmod");
    bool nondiff = false;
    const Value *phVal = nullptr;
    if (arg3.isText()) {
        const keel::String enc = detail::toLowerAscii(arg3.toString());
        if (enc == "nondiff") nondiff = true;
        else if (enc != "diff")
            throw Error("mskmod: dataenc must be 'diff' or 'nondiff'", 0, 0, "mskmod", "", "numkit:mskmod:dataenc");
        if (!arg4.isUnset() && !arg4.isEmpty()) phVal = &arg4;
    } else if (!arg3.isUnset() && !arg3.isEmpty()) {
        phVal = &arg3;
    }

    checkRealModInput(x, "mskmod");
    const auto &d = x.dims();
    const bool wasRow = (d.rows() == 1u && d.cols() >= 1u);
    const keel::usize h = wasRow ? d.cols() : d.rows();
    const keel::usize w = wasRow ? 1u : d.cols();
    if (x.numel() != h * w)
        throw Error("mskmod: input must be a 2-D matrix or vector", 0, 0, "mskmod", "", "numkit:mskmod:inputShape");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::u8> bits(h * w, 0u, scratch.allocator());
    if (!coerce::tryCopyBits01(x, bits.as_mut_ref()))
        throw Error("mskmod: input must be binary (0 or 1)", 0, 0, "mskmod", "", "numkit:mskmod:NotBinary");
    const auto phases = parseMskInitPhases(phVal ? *phVal : Value(), w, "mskmod", scratch);

    const keel::usize nOut = h * keel::as<keel::usize>(nSamp);
    keel::Array<keel::c64> cbuf(nOut * w, keel::c64(0.0, 0.0), scratch.allocator());
    keel::Array<keel::f64> phOut(w, 0.0, scratch.allocator());
    if (nOut > 0u && w > 0u) {
        detail::throwIfErr(
            stem::comm::msk_mod_2d_channels(
                keel::MatRef<keel::u8>(bits.as_ref(), h, w), nSamp, nondiff, phases.as_ref(),
                keel::MutMatRef<keel::c64>(cbuf.as_mut_ref(), nOut, w), phOut.as_mut_ref(), scratch.allocator()),
            "mskmod", "numkit:mskmod:Error", "mskmod: modulation failed");
    }
    const ValueType outTy = detail::isSinglePrecision(x) ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX;
    if (!outs.empty()) {
        outs[0] = fromBuffer(wasRow ? Dims(1u, nOut) : Dims(nOut, w), cbuf.as_ref(), outTy, mr);
    }
    if (outs.size() >= 2u) {
        outs[1] = (w == 1u) ? Value::scalar(phOut[0], mr)
                            : fromBuffer(Dims(1u, w), phOut.as_ref(), ValueType::DOUBLE, mr);
    }
}

void mskdemod(const Value &y, const Value &nsamp, const Value &arg3, const Value &arg4,
              const Value &arg5, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!y.isComplex())
        throw Error("mskdemod: input signal must be complex", 0, 0, "mskdemod", "", "numkit:mskdemod:realInput");
    const keel::i32 nSamp = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(nsamp, 2, "nSamp", "mskdemod"), 2, "nSamp", "mskdemod");
    if (nSamp < 2)
        throw Error("mskdemod: nSamp must be >= 2", 0, 0, "mskdemod", "", "numkit:mskdemod:nSamp");
    bool nondiff = false;
    const Value *phVal = nullptr;
    if (arg3.isText()) {
        const keel::String enc = detail::toLowerAscii(arg3.toString());
        if (enc == "nondiff") nondiff = true;
        else if (enc != "diff")
            throw Error("mskdemod: dataenc must be 'diff' or 'nondiff'", 0, 0, "mskdemod", "", "numkit:mskdemod:dataenc");
        if (!arg4.isUnset() && !arg4.isEmpty()) phVal = &arg4;
    } else if (!arg3.isUnset() && !arg3.isEmpty()) {
        phVal = &arg3;
    }

    const auto &d = y.dims();
    const bool wasRow = (d.rows() == 1u && d.cols() >= 1u);
    const keel::usize h = wasRow ? d.cols() : d.rows();
    const keel::usize w = wasRow ? 1u : d.cols();
    const keel::usize nsU = keel::as<keel::usize>(nSamp);
    if (h == 0u || h % nsU != 0u)
        throw Error("mskdemod: signal length must be a positive multiple of nSamp", 0, 0, "mskdemod", "", "numkit:mskdemod:length");
    if (!arg5.isUnset() && !arg5.isEmpty() && (!arg5.isComplex() || arg5.numel() != nsU * w))
        throw Error("mskdemod: ini_state must be complex with size nSamp x numChannels", 0, 0, "mskdemod", "", "numkit:mskdemod:iniState");

    const keel::usize nSym = h / nsU;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto phases = parseMskInitPhases(phVal ? *phVal : Value(), w, "mskdemod", scratch);
    keel::Array<keel::u8> outBits(nSym * w, 0u, scratch.allocator());
    keel::Array<keel::f64> phOut(w, 0.0, scratch.allocator());
    keel::Array<keel::c64> stOut(outs.size() >= 3u ? nsU * w : 0u, keel::c64(0.0, 0.0), scratch.allocator());
    const keel::MutMatRef<keel::c64> stRef = outs.size() >= 3u
        ? keel::MutMatRef<keel::c64>(stOut.as_mut_ref(), nsU, w) : keel::MutMatRef<keel::c64>{};

    detail::throwIfErr(
        stem::comm::msk_demod_2d_channels(
            keel::MatRef<keel::c64>(coerce::viewComplex(y, scratch), h, w), nSamp, nondiff, phases.as_ref(),
            keel::MutMatRef<keel::u8>(outBits.as_mut_ref(), nSym, w), phOut.as_mut_ref(), stRef),
        "mskdemod", "numkit:mskdemod:Error", "mskdemod: demodulation failed");

    if (!outs.empty()) {
        outs[0] = fromBuffer(wasRow ? Dims(1u, nSym) : Dims(nSym, w), outBits.as_ref(), ValueType::DOUBLE, mr);
    }
    if (outs.size() >= 2u) {
        outs[1] = (w == 1u) ? Value::scalar(phOut[0], mr)
                            : fromBuffer(Dims(1u, w), phOut.as_ref(), ValueType::DOUBLE, mr);
    }
    if (outs.size() >= 3u) {
        outs[2] = fromBuffer(wasRow ? Dims(1u, nsU) : Dims(nsU, w), stOut.as_ref(), ValueType::COMPLEX, mr);
    }
}

} // namespace numkit::comm
