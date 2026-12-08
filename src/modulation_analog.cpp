// Analog modulation (PM, AM, FM, SSB) and MSK modulation/demodulation builtins.

#include "comm_internal.hpp"
#include <numkit/comm.hpp>

namespace numkit::comm {

namespace {

Value coherentDetect(const Value &y, keel::f64 fc, keel::f64 fs, keel::f64 iniPhase,
                     keel::f64 dcOffset, keel::Allocator *mr)
{
    const auto &d = y.dims();
    const bool wasRow = (d.rows() == 1u && d.cols() >= 1u);
    const keel::usize rows = wasRow ? d.cols() : d.rows();
    const keel::usize cols = wasRow ? 1u : d.cols();
    Value out = Value::matrix(d.rows(), d.cols(), ValueType::DOUBLE, mr);
    if (rows == 0u || cols == 0u) return out;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto yv = y.viewDouble(scratch);
    const keel::MatRef<keel::f64> inMat(yv, rows, cols);
    const keel::MutMatRef<keel::f64> outMat(
        keel::MutArrayRef<keel::f64>(out.doubleDataMut(), rows * cols), rows, cols);
    (void)stem::comm::coherent_demod_2d(inMat, fc, fs, iniPhase, dcOffset, outMat, scratch.allocator());
    return out;
}

} // namespace

Value pmmod(const Value &x, const Value &fc, const Value &fs, const Value &phasedev,
            const Value &iniPhase, keel::Allocator *mr)
{
    const keel::f64 fcV = fc.toScalar();
    const keel::f64 fsV = fs.toScalar();
    const keel::f64 pdV = phasedev.toScalar();
    const keel::f64 iniV = !iniPhase.isEmpty() ? iniPhase.toScalar() : 0.0;
    detail::checkCarrierFreqs(fcV, fsV, "pmmod", "numkit:pmmod:Fs", "numkit:pmmod:Fc", "numkit:pmmod:FsLessThan2Fc");
    if (!(pdV > 0.0)) throw Error("pmmod: phasedev must be positive", 0, 0, "pmmod", "", "numkit:pmmod:InvalidPhaseDev");
    return detail::runRealCols(x, mr, [&](keel::ArrayRef<keel::f64> in, keel::MutArrayRef<keel::f64> out, keel::Allocator *) {
        (void)stem::comm::pm_mod(in, fcV, fsV, pdV, iniV, out);
    });
}

Value ammod(const Value &x, const Value &fc, const Value &fs, const Value &iniPhase,
            const Value &carrAmp, keel::Allocator *mr)
{
    const keel::f64 fcV = fc.toScalar();
    const keel::f64 fsV = fs.toScalar();
    const keel::f64 iniV = !iniPhase.isEmpty() ? iniPhase.toScalar() : 0.0;
    const keel::f64 caV = !carrAmp.isEmpty() ? carrAmp.toScalar() : 0.0;
    detail::checkCarrierFreqs(fcV, fsV, "ammod", "numkit:ammod:Fs", "numkit:ammod:Fc", "numkit:ammod:FsLessThan2Fc");
    return detail::runRealCols(x, mr, [&](keel::ArrayRef<keel::f64> in, keel::MutArrayRef<keel::f64> out, keel::Allocator *) {
        (void)stem::comm::am_mod(in, fcV, fsV, iniV, caV, out);
    });
}

Value fmmod(const Value &x, const Value &fc, const Value &fs, const Value &freqdev,
            const Value &iniPhase, keel::Allocator *mr)
{
    const keel::f64 fcV = fc.toScalar();
    const keel::f64 fsV = fs.toScalar();
    const keel::f64 fdV = freqdev.toScalar();
    const keel::f64 iniV = !iniPhase.isEmpty() ? iniPhase.toScalar() : 0.0;
    if (!(fsV > 0.0)) throw Error("fmmod: Fs must be positive", 0, 0, "fmmod", "", "numkit:fmmod:Fs");
    if (fcV < 0.0) throw Error("fmmod: Fc must be non-negative", 0, 0, "fmmod", "", "numkit:fmmod:Fc");
    if (fsV < 2.0 * fcV) throw Error("fmmod: Fs must be >= 2*Fc", 0, 0, "fmmod", "", "numkit:fmmod:FsLessThan2Fc");
    if (!(fdV > 0.0)) throw Error("fmmod: freqdev must be positive", 0, 0, "fmmod", "", "numkit:fmmod:InvalidFreqdev");
    return detail::runRealCols(x, mr, [&](keel::ArrayRef<keel::f64> in, keel::MutArrayRef<keel::f64> out, keel::Allocator *) {
        (void)stem::comm::fm_mod(in, fcV, fsV, fdV, iniV, out);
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
    return detail::runRealCols(y, mr, [&](keel::ArrayRef<keel::f64> in, keel::MutArrayRef<keel::f64> out, keel::Allocator *alloc) {
        (void)stem::comm::pm_demod(in, fcV, fsV, pdV, iniV, out, alloc);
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
    return detail::runRealCols(y, mr, [&](keel::ArrayRef<keel::f64> in, keel::MutArrayRef<keel::f64> out, keel::Allocator *alloc) {
        (void)stem::comm::fm_demod(in, fcV, fsV, fdV, iniV, out, alloc);
    });
}

Value amdemod(const Value &y, const Value &fc, const Value &fs, const Value &iniPhase,
              const Value &carrAmp, const Value &, const Value &, keel::Allocator *mr)
{
    const keel::f64 fcV = fc.toScalar();
    const keel::f64 fsV = fs.toScalar();
    const keel::f64 iniV = !iniPhase.isEmpty() ? iniPhase.toScalar() : 0.0;
    const keel::f64 caV = !carrAmp.isEmpty() ? carrAmp.toScalar() : 0.0;
    detail::checkCarrierFreqs(fcV, fsV, "amdemod", "numkit:demod:Fs", "numkit:demod:Fc", "numkit:demod:FsLessThan2Fc");
    return coherentDetect(y, fcV, fsV, iniV, caV, mr);
}

Value ssbmod(const Value &x, const Value &fc, const Value &fs, const Value &iniPhase,
             const Value &sideband, keel::Allocator *mr)
{
    const keel::f64 fcV = fc.toScalar();
    const keel::f64 fsV = fs.toScalar();
    const keel::f64 iniV = !iniPhase.isEmpty() ? iniPhase.toScalar() : 0.0;
    detail::checkCarrierFreqs(fcV, fsV, "ssbmod", "numkit:ssbmod:Fs", "numkit:ssbmod:Fc", "numkit:ssbmod:Fs2Fc", true);
    bool upper = false;
    if (!sideband.isEmpty()) {
        if (!detail::isText(sideband))
            throw Error("ssbmod: method must be a string ('upper')", 0, 0, "ssbmod", "", "numkit:ssbmod:InvStr");
        const keel::String m = detail::toLowerAscii(sideband.toString());
        upper = m.contains("up");
        if (!upper && !m.empty())
            throw Error("ssbmod: method must be 'upper'", 0, 0, "ssbmod", "", "numkit:ssbmod:InvStr");
    }
    return detail::runRealCols(x, mr, [&](keel::ArrayRef<keel::f64> in, keel::MutArrayRef<keel::f64> out, keel::Allocator *alloc) {
        (void)stem::comm::ssb_mod(in, fcV, fsV, iniV, upper, out, alloc);
    });
}

Value ssbdemod(const Value &y, const Value &fc, const Value &fs, const Value &iniPhase,
               const Value &, const Value &, keel::Allocator *mr)
{
    const keel::f64 fcV = fc.toScalar();
    const keel::f64 fsV = fs.toScalar();
    const keel::f64 iniV = !iniPhase.isEmpty() ? iniPhase.toScalar() : 0.0;
    detail::checkCarrierFreqs(fcV, fsV, "ssbdemod", "numkit:demod:Fs", "numkit:demod:Fc", "numkit:demod:FsLessThan2Fc");
    return coherentDetect(y, fcV, fsV, iniV, 0.0, mr);
}

void mskmod(const Value &x, const Value &nsamp, const Value &arg3, const Value &arg4,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i32 nSamp = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(nsamp, 2, "nSamp", "mskmod"), 2, "nSamp", "mskmod");
    bool nondiff = false;
    keel::f64 iniPhase = 0.0;
    if (detail::isText(arg3)) {
        const keel::String enc = detail::toLowerAscii(arg3.toString());
        if (enc == "nondiff") nondiff = true;
        else if (enc != "diff")
            throw Error("mskmod: dataenc must be 'diff' or 'nondiff'", 0, 0, "mskmod", "", "numkit:mskmod:dataenc");
        if (!arg4.isEmpty()) iniPhase = arg4.toScalar();
    } else if (!arg3.isEmpty()) {
        iniPhase = arg3.toScalar();
    }

    if ((!x.isNumeric() && !x.isLogical()) || x.isComplex())
        throw Error("mskmod: input must be real numeric or logical", 0, 0, "mskmod", "", "numkit:mskmod:inputType");
    const auto &d = x.dims();
    keel::usize h = d.rows(), w = d.cols();
    const bool wasRow = (h == 1u && w >= 1u);
    if (wasRow) keel::swap(h, w);
    if (x.numel() != h * w)
        throw Error("mskmod: input must be a 2-D matrix or vector", 0, 0, "mskmod", "", "numkit:mskmod:inputShape");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::u8> bits(h * w, 0u, scratch.allocator());
    if (!x.tryCopyBits01(bits.as_mut_ref()))
        throw Error("mskmod: input must be binary (0 or 1)", 0, 0, "mskmod", "", "numkit:mskmod:NotBinary");
    keel::Array<keel::u8> effBits(h * w, 0u, scratch.allocator());
    if (nondiff) {
        (void)stem::comm::msk_nondiff_encode_2d(
            keel::MatRef<keel::u8>(bits.as_ref(), h, w),
            keel::MutMatRef<keel::u8>(effBits.as_mut_ref(), h, w));
    } else {
        keel::copy_n(bits.data(), h * w, effBits.data());
    }

    const keel::usize nOut = h * keel::as<keel::usize>(nSamp);
    Value y = wasRow ? Value::matrix(1, nOut, ValueType::COMPLEX, mr)
                     : Value::matrix(nOut, w, ValueType::COMPLEX, mr);
    if (nOut > 0u && w > 0u) {
        (void)stem::comm::msk_mod_2d(
            keel::MatRef<keel::u8>(effBits.as_ref(), h, w), nSamp, iniPhase,
            keel::MutMatRef<keel::c64>(keel::MutArrayRef<keel::c64>(y.complexDataMut(), nOut * w), nOut, w),
            scratch.allocator());
    }
    if (!outs.empty()) outs[0] = y;
    if (outs.size() >= 2u) {
        keel::Array<keel::u8> dummy(h * w, 0u, scratch.allocator());
        const auto ph = stem::comm::msk_demod_2d(
            keel::MatRef<keel::c64>(keel::ArrayRef<keel::c64>(y.complexData(), nOut * w), nOut, w),
            nSamp, iniPhase, keel::MutMatRef<keel::u8>(dummy.as_mut_ref(), h, w));
        outs[1] = Value::scalar(ph.is_ok() ? *ph : iniPhase, mr);
    }
}

void mskdemod(const Value &y, const Value &nsamp, const Value &arg3, const Value &arg4,
              const Value &, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i32 nSamp = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(nsamp, 2, "nSamp", "mskdemod"), 2, "nSamp", "mskdemod");
    bool nondiff = false;
    keel::f64 iniPhase = 0.0;
    if (detail::isText(arg3)) {
        const keel::String enc = detail::toLowerAscii(arg3.toString());
        if (enc == "nondiff") nondiff = true;
        else if (enc != "diff")
            throw Error("mskdemod: dataenc must be 'diff' or 'nondiff'", 0, 0, "mskdemod", "", "numkit:mskdemod:dataenc");
        if (!arg4.isEmpty()) iniPhase = arg4.toScalar();
    } else if (!arg3.isEmpty()) {
        iniPhase = arg3.toScalar();
    }

    const auto &d = y.dims();
    keel::usize h = d.rows(), w = d.cols();
    const bool wasRow = (h == 1u && w >= 1u);
    if (wasRow) keel::swap(h, w);
    if (h == 0u || h % keel::as<keel::usize>(nSamp) != 0u)
        throw Error("mskdemod: signal length must be a positive multiple of nSamp", 0, 0, "mskdemod", "", "numkit:mskdemod:length");

    const keel::usize nSym = h / keel::as<keel::usize>(nSamp);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto yv = y.viewComplex(scratch);
    keel::Array<keel::u8> diffBits(nSym * w, 0u, scratch.allocator());
    const auto ph = stem::comm::msk_demod_2d(
        keel::MatRef<keel::c64>(yv, h, w), nSamp, iniPhase,
        keel::MutMatRef<keel::u8>(diffBits.as_mut_ref(), nSym, w));

    keel::Array<keel::u8> outBits(nSym * w, 0u, scratch.allocator());
    if (nondiff) {
        (void)stem::comm::msk_nondiff_decode_2d(
            keel::MatRef<keel::u8>(diffBits.as_ref(), nSym, w),
            keel::MutMatRef<keel::u8>(outBits.as_mut_ref(), nSym, w));
    } else {
        keel::copy_n(diffBits.data(), nSym * w, outBits.data());
    }

    if (!outs.empty()) {
        outs[0] = Value::fromBuffer(wasRow ? Dims(1, nSym) : Dims(nSym, w),
                                    outBits.as_ref(), ValueType::DOUBLE, mr);
    }
    if (outs.size() >= 2u) {
        outs[1] = Value::scalar(ph.is_ok() ? *ph : iniPhase, mr);
    }
}

} // namespace numkit::comm
