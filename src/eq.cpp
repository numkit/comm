// Pulse shaping, companding, scrambling, and error-rate metrics.

#include "comm_internal.hpp"
#include <numkit/comm.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::comm {

namespace {

void scrambleImpl(const Value &x, const Value &poly, const Value &initState,
                  keel::StringRef fn, bool descrambleMode, Value &out, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto xBits = coerce::toLogicalArray(x, scratch.allocator());
    auto polyVec = coerce::toLogicalArray(poly, scratch.allocator());
    auto state = coerce::toLogicalArray(initState, scratch.allocator());
    if (polyVec.size() < 2u || polyVec[0] == 0u)
        throw Error(keel::format("{}: polynomial must have degree >= 1 and nonzero g_0", fn),
                    0, 0, fn, "", "numkit:scrambler:poly");
    if (state.size() != polyVec.size() - 1u)
        throw Error(keel::format("{}: initState length must equal polynomial order", fn),
                    0, 0, fn, "", keel::format("numkit:{}:state", fn));
    keel::Array<keel::u8> y(xBits.size(), 0u, scratch.allocator());
    if (descrambleMode) keel::discard(stem::comm::descramble(xBits.as_ref(), polyVec.as_ref(), state.as_mut_ref(), y.as_mut_ref()));
    else keel::discard(stem::comm::scramble(xBits.as_ref(), polyVec.as_ref(), state.as_mut_ref(), y.as_mut_ref()));
    out = numkit::fromVectorDouble(y.as_ref(), false, mr);
}

} // namespace

Value rcosdesign(const Value &beta, const Value &span, const Value &sps, const Value &shape,
                 keel::Allocator *mr)
{
    const keel::f64 bVal = beta.toScalar();
    const keel::i32 sp = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(span, 2, "span", "rcosdesign"), 2, "span", "rcosdesign");
    const keel::i32 os = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(sps, 3, "sps", "rcosdesign"), 3, "sps", "rcosdesign");
    const keel::String sh = shape.isText() ? shape.toString()
        : (!shape.isEmpty() ? throw Error("rcosdesign: shape must be a string", 0, 0, "rcosdesign", "", "numkit:rcosdesign:shape")
                            : keel::String("sqrt"));
    if (!(bVal >= 0.0 && bVal <= 1.0))
        throw Error("rcosdesign: beta must be in [0, 1]", 0, 0, "rcosdesign", "", "numkit:rcosdesign:beta");
    const bool rrc = sh.equals_ignore_ascii_case("sqrt");
    if (!rrc && !sh.equals_ignore_ascii_case("normal") && !sh.empty())
        throw Error("rcosdesign: shape must be 'normal' or 'sqrt'", 0, 0, "rcosdesign", "", "numkit:rcosdesign:shape");

    const keel::usize n = keel::as<keel::usize>(sp) * keel::as<keel::usize>(os) + 1u;
    Value out = Value::matrix(1, n, ValueType::DOUBLE, mr);
    keel::discard(stem::comm::rcos_design(bVal, keel::as<keel::usize>(sp), keel::as<keel::usize>(os),
                                  rrc ? stem::comm::RcosShape::Sqrt : stem::comm::RcosShape::Normal,
                                  {out.dataMut<keel::f64>(), n}));
    return out;
}

Value gaussdesign(const Value &bt, const Value &span, const Value &sps, keel::Allocator *mr)
{
    const keel::f64 btVal = bt.toScalar();
    const keel::i32 sp = !span.isEmpty()
        ? argcheck::expectedPositiveInteger(argcheck::expectedReal(span, 2, "span", "gaussdesign"), 2, "span", "gaussdesign")
        : 3;
    const keel::i32 os = !sps.isEmpty()
        ? argcheck::expectedPositiveInteger(argcheck::expectedReal(sps, 3, "sps", "gaussdesign"), 3, "sps", "gaussdesign")
        : 2;
    if (!(btVal > 0.0))
        throw Error("gaussdesign: BT must be positive", 0, 0, "gaussdesign", "", "numkit:gaussdesign:BT");
    const keel::usize n = keel::as<keel::usize>(sp) * keel::as<keel::usize>(os) + 1u;
    Value out = Value::matrix(1, n, ValueType::DOUBLE, mr);
    keel::discard(stem::comm::gauss_design(btVal, keel::as<keel::usize>(sp), keel::as<keel::usize>(os),
                                   {out.dataMut<keel::f64>(), n}));
    return out;
}

Value rectpulse(const Value &x, const Value &nsamp, keel::Allocator *mr)
{
    const keel::i32 n = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(nsamp, 2, "n", "rectpulse"), 2, "n", "rectpulse");
    const auto &d = x.dims();
    const keel::usize h = d.rows(), w = d.cols();
    const keel::usize un = keel::as<keel::usize>(n);
    const bool isRow = (h == 1u && w >= 1u);
    const keel::usize inRows = isRow ? w : h;
    const keel::usize inCols = isRow ? 1u : w;
    const keel::usize outRows = inRows * un;
    const Dims outDims = isRow ? Dims(1u, outRows) : Dims(outRows, inCols);
    const bool sng = detail::isSinglePrecision(x);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (x.isComplex()) {
        keel::Array<keel::c64> cbuf(outRows * inCols, keel::c64(0.0, 0.0), scratch.allocator());
        if (outRows > 0u && inCols > 0u) {
            keel::discard(stem::comm::rectpulse_2d_complex(
                keel::MatRef<keel::c64>(coerce::viewComplex(x, scratch), inRows, inCols), un,
                keel::MutMatRef<keel::c64>(cbuf.as_mut_ref(), outRows, inCols)));
        }
        return fromBuffer(outDims, cbuf.as_ref(),
                                 sng ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX, mr);
    }
    keel::Array<keel::f64> rbuf(outRows * inCols, 0.0, scratch.allocator());
    if (outRows > 0u && inCols > 0u) {
        keel::discard(stem::comm::rectpulse_2d(
            keel::MatRef<keel::f64>(coerce::viewDouble(x, scratch), inRows, inCols), un,
            keel::MutMatRef<keel::f64>(rbuf.as_mut_ref(), outRows, inCols)));
    }
    return fromBuffer(outDims, rbuf.as_ref(), sng ? ValueType::SINGLE : ValueType::DOUBLE, mr);
}

Value intdump(const Value &x, const Value &nsamp, keel::Allocator *mr)
{
    const keel::i32 n = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(nsamp, 2, "n", "intdump"), 2, "n", "intdump");
    const auto &d = x.dims();
    const keel::usize h = d.rows(), w = d.cols();
    const keel::usize un = keel::as<keel::usize>(n);
    const bool isRow = (h == 1u && w >= 1u);
    const keel::usize inRows = isRow ? w : h;
    const keel::usize inCols = isRow ? 1u : w;
    if (inRows % un != 0u)
        throw Error("intdump: signal length must be a multiple of n", 0, 0, "intdump", "", "numkit:intdump:size");

    const keel::usize outRows = inRows / un;
    const Dims outDims = isRow ? Dims(1u, outRows) : Dims(outRows, inCols);
    const bool sng = detail::isSinglePrecision(x);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (x.isComplex()) {
        keel::Array<keel::c64> cbuf(outRows * inCols, keel::c64(0.0, 0.0), scratch.allocator());
        if (outRows > 0u && inCols > 0u) {
            keel::discard(stem::comm::intdump_2d_complex(
                keel::MatRef<keel::c64>(coerce::viewComplex(x, scratch), inRows, inCols), un,
                keel::MutMatRef<keel::c64>(cbuf.as_mut_ref(), outRows, inCols)));
        }
        return fromBuffer(outDims, cbuf.as_ref(),
                                 sng ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX, mr);
    }
    keel::Array<keel::f64> rbuf(outRows * inCols, 0.0, scratch.allocator());
    if (outRows > 0u && inCols > 0u) {
        keel::discard(stem::comm::intdump_2d(
            keel::MatRef<keel::f64>(coerce::viewDouble(x, scratch), inRows, inCols), un,
            keel::MutMatRef<keel::f64>(rbuf.as_mut_ref(), outRows, inCols)));
    }
    return fromBuffer(outDims, rbuf.as_ref(), sng ? ValueType::SINGLE : ValueType::DOUBLE, mr);
}

Value scrambler(const Value &x, const Value &poly, const Value &init, keel::Allocator *mr)
{
    Value out;
    scrambleImpl(x, poly, init, "scrambler", false, out, mr);
    return out;
}

Value descrambler(const Value &x, const Value &poly, const Value &init, keel::Allocator *mr)
{
    Value out;
    scrambleImpl(x, poly, init, "descrambler", true, out, mr);
    return out;
}

namespace {

void prepareErrComparison(const Value &x, const Value &y, const Value &flg, keel::StringRef fn,
                          keel::usize &outR, keel::usize &outC, stem::comm::ErrCmpMode &mode)
{
    if ((!x.isNumeric() && !x.isLogical()) || (!y.isNumeric() && !y.isLogical()) ||
        x.isComplex() || y.isComplex())
        throw Error(keel::format("{}: inputs must be real numeric or logical arrays", fn),
                    0, 0, fn, "", keel::format("numkit:{}:type", fn));
    if (x.dims().ndim() > 2u || y.dims().ndim() > 2u)
        throw Error(keel::format("{}: inputs must be 2-D", fn),
                    0, 0, fn, "", keel::format("numkit:{}:size", fn));
    const keel::usize rx = x.dims().rows(), cx = x.dims().cols();
    const keel::usize ry = y.dims().rows(), cy = y.dims().cols();
    const bool same = (rx == ry && cx == cy);
    const bool rowBroad = (rx == 1u && cx == cy && ry > 1u) || (ry == 1u && cy == cx && rx > 1u);
    const bool colBroad = (cx == 1u && rx == ry && cy > 1u) || (cy == 1u && ry == rx && cx > 1u);
    if (!same && !rowBroad && !colBroad)
        throw Error(keel::format("{}: input dimensions do not match for comparison", fn),
                    0, 0, fn, "", keel::format("numkit:{}:size", fn));
    outR = keel::max(rx, ry);
    outC = keel::max(cx, cy);
    if (flg.isEmpty()) {
        mode = rowBroad ? stem::comm::ErrCmpMode::RowWise
                        : (colBroad ? stem::comm::ErrCmpMode::ColWise : stem::comm::ErrCmpMode::Overall);
        return;
    }
    if (!flg.isText())
        throw Error(keel::format("{}: flag must be 'overall', 'column-wise', or 'row-wise'", fn),
                    0, 0, fn, "", keel::format("numkit:{}:flg", fn));
    const keel::String low = detail::toLowerAscii(flg.toString());
    if (low == "overall") mode = stem::comm::ErrCmpMode::Overall;
    else if (low == "row-wise") mode = stem::comm::ErrCmpMode::RowWise;
    else if (low == "column-wise") mode = stem::comm::ErrCmpMode::ColWise;
    else throw Error(keel::format("{}: unknown flag '{}'", fn, flg.toString()),
                     0, 0, fn, "", keel::format("numkit:{}:flg", fn));
}

void allocateErrOutputs(stem::comm::ErrCmpMode mode, keel::usize outR, keel::usize outC,
                        keel::MutArrayRef<Value> outs, Value &cntOut, Value &ratOut,
                        Value &locOut, keel::Allocator *mr, keel::ArenaTemp &scratch,
                        keel::Array<keel::f64> &tmpRat, keel::MutArrayRef<keel::f64> &ratRef)
{
    const keel::usize cr = (mode == stem::comm::ErrCmpMode::RowWise) ? outR : 1u;
    const keel::usize cc = (mode == stem::comm::ErrCmpMode::ColWise) ? outC : 1u;
    cntOut = Value::matrix(cr, cc, ValueType::DOUBLE, mr);
    if (outs.size() >= 2u) {
        ratOut = Value::matrix(cr, cc, ValueType::DOUBLE, mr);
        ratRef = keel::MutArrayRef<keel::f64>(ratOut.dataMut<keel::f64>(), cr * cc);
    } else {
        tmpRat = keel::Array<keel::f64>(cr * cc, 0.0, scratch.allocator());
        ratRef = tmpRat.as_mut_ref();
    }
    if (outs.size() >= 3u) locOut = Value::matrix(outR, outC, ValueType::DOUBLE, mr);
}

} // namespace

void biterr(const Value &x, const Value &y, const Value &k, const Value &flg,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::i32 kVal = 0;
    const Value *flgPtr = &flg;
    if (k.isText() && flg.isEmpty()) {
        flgPtr = &k;
    } else if (!k.isEmpty()) {
        kVal = argcheck::expectedPositiveInteger(
            argcheck::expectedReal(k, 3, "k", "biterr"), 3, "k", "biterr");
    }
    keel::usize outR = 0u, outC = 0u;
    stem::comm::ErrCmpMode mode = stem::comm::ErrCmpMode::Overall;
    prepareErrComparison(x, y, *flgPtr, "biterr", outR, outC, mode);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    Value cntOut, ratOut, locOut;
    keel::Array<keel::f64> tmpRat(scratch.allocator());
    keel::MutArrayRef<keel::f64> ratRef;
    allocateErrOutputs(mode, outR, outC, outs, cntOut, ratOut, locOut, mr, scratch, tmpRat, ratRef);

    detail::throwIfErr(
        stem::comm::bit_error_rate_2d(
            keel::MatRef<keel::f64>(coerce::viewDouble(x, scratch), x.dims().rows(), x.dims().cols()),
            keel::MatRef<keel::f64>(coerce::viewDouble(y, scratch), y.dims().rows(), y.dims().cols()),
            kVal, mode,
            keel::MutArrayRef<keel::f64>(cntOut.dataMut<keel::f64>(), cntOut.numel()),
            ratRef,
            outs.size() >= 3u
                ? keel::MutMatRef<keel::f64>({locOut.dataMut<keel::f64>(), outR * outC}, outR, outC)
                : keel::MutMatRef<keel::f64>()),
        "biterr", "numkit:biterr:invalid",
        "biterr: inputs must be non-negative integers fitting within K bits");
    if (!outs.empty()) outs[0] = keel::move(cntOut);
    if (outs.size() >= 2u) outs[1] = keel::move(ratOut);
    if (outs.size() >= 3u) outs[2] = keel::move(locOut);
}

void symerr(const Value &x, const Value &y, const Value &flg, keel::MutArrayRef<Value> outs,
            keel::Allocator *mr)
{
    keel::usize outR = 0u, outC = 0u;
    stem::comm::ErrCmpMode mode = stem::comm::ErrCmpMode::Overall;
    prepareErrComparison(x, y, flg, "symerr", outR, outC, mode);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    Value cntOut, ratOut, locOut;
    keel::Array<keel::f64> tmpRat(scratch.allocator());
    keel::MutArrayRef<keel::f64> ratRef;
    allocateErrOutputs(mode, outR, outC, outs, cntOut, ratOut, locOut, mr, scratch, tmpRat, ratRef);

    detail::throwIfErr(
        stem::comm::sym_error_rate_2d(
            keel::MatRef<keel::f64>(coerce::viewDouble(x, scratch), x.dims().rows(), x.dims().cols()),
            keel::MatRef<keel::f64>(coerce::viewDouble(y, scratch), y.dims().rows(), y.dims().cols()),
            mode,
            keel::MutArrayRef<keel::f64>(cntOut.dataMut<keel::f64>(), cntOut.numel()),
            ratRef,
            outs.size() >= 3u
                ? keel::MutMatRef<keel::f64>({locOut.dataMut<keel::f64>(), outR * outC}, outR, outC)
                : keel::MutMatRef<keel::f64>()),
        "symerr", "numkit:symerr:invalid", "symerr: invalid input arrays");
    if (!outs.empty()) outs[0] = keel::move(cntOut);
    if (outs.size() >= 2u) outs[1] = keel::move(ratOut);
    if (outs.size() >= 3u)
        outs[2] = fromBuffer(Dims{outR, outC},
                                    keel::ArrayRef<keel::f64>(locOut.data<keel::f64>(), outR * outC),
                                    ValueType::LOGICAL, mr);
}

Value compand(const Value &in, const Value &param, const Value &v, const Value &method,
              keel::Allocator *mr)
{
    const keel::f64 paramVal = param.toScalar();
    const keel::f64 vVal = v.toScalar();
    const keel::String mStr = !method.isEmpty()
        ? (method.isText() ? method.toString()
           : throw Error("compand: method must be a string", 0, 0, "compand", "", "numkit:compand:method"))
        : keel::String("mu/compressor");
    if (paramVal <= 0.0) throw Error("compand: param (mu or A) must be positive", 0, 0, "compand", "", "numkit:compand:param");
    if (vVal <= 0.0) throw Error("compand: V (peak magnitude) must be positive", 0, 0, "compand", "", "numkit:compand:V");

    const keel::String low = detail::toLowerAscii(mStr);
    const bool isMu = low.starts_with("mu");
    const bool isA = !isMu && low.starts_with("a");
    if (!isMu && !isA)
        throw Error("compand: method must start with 'mu/' or 'A/'", 0, 0, "compand", "", "numkit:compand:method");
    const bool isComp = low.contains("compressor");
    const bool isExp = low.contains("expander");
    if (!isComp && !isExp)
        throw Error("compand: method must end with '/compressor' or '/expander'", 0, 0, "compand", "", "numkit:compand:method");

    const auto mode = isMu
        ? (isComp ? stem::comm::CompandMode::MuCompress : stem::comm::CompandMode::MuExpand)
        : (isComp ? stem::comm::CompandMode::ACompress : stem::comm::CompandMode::AExpand);

    Value out = Value::matrix(in.dims().rows(), in.dims().cols(), ValueType::DOUBLE, mr);
    const keel::usize n = in.numel();
    if (n > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::discard(stem::comm::compand(coerce::viewDouble(in, scratch), paramVal, vVal, mode, {out.dataMut<keel::f64>(), n}));
    }
    return detail::isSinglePrecision(in) ? detail::castOutputDataType(out, ValueType::SINGLE, mr) : out;
}

} // namespace numkit::comm
