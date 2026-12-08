// Pulse shaping, companding, scrambling, and error-rate metrics.

#include "comm_internal.hpp"
#include <numkit/comm.hpp>

namespace numkit::comm {

namespace {

void scrambleImpl(const Value &x, const Value &poly, const Value &initState,
                  const char *fn, bool descrambleMode, Value &out, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto xBits = x.toLogicalArray(scratch.allocator());
    auto polyVec = poly.toLogicalArray(scratch.allocator());
    auto state = initState.toLogicalArray(scratch.allocator());
    if (polyVec.size() < 2u || polyVec[0] == 0u)
        throw Error(keel::format("{}: polynomial must have degree >= 1 and nonzero g_0", fn),
                    0, 0, fn, "", "numkit:scrambler:poly");
    if (state.size() != polyVec.size() - 1u)
        throw Error(keel::format("{}: initState length must equal polynomial order", fn),
                    0, 0, fn, "", keel::format("numkit:{}:state", fn));
    keel::Array<keel::u8> y(xBits.size(), 0u, scratch.allocator());
    if (descrambleMode) (void)stem::comm::descramble(xBits.as_ref(), polyVec.as_ref(), state.as_mut_ref(), y.as_mut_ref());
    else (void)stem::comm::scramble(xBits.as_ref(), polyVec.as_ref(), state.as_mut_ref(), y.as_mut_ref());
    out = ops::fromVectorDouble(y.as_ref(), false, mr);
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
    const keel::String sh = detail::isText(shape) ? shape.toString()
        : (!shape.isEmpty() ? throw Error("rcosdesign: shape must be a string", 0, 0, "rcosdesign", "", "numkit:rcosdesign:shape")
                            : keel::String("normal"));
    if (!(bVal >= 0.0 && bVal <= 1.0))
        throw Error("rcosdesign: beta must be in [0, 1]", 0, 0, "rcosdesign", "", "numkit:rcosdesign:beta");
    const bool rrc = sh.equals_ignore_ascii_case("sqrt");
    if (!rrc && !sh.equals_ignore_ascii_case("normal") && !sh.empty())
        throw Error("rcosdesign: shape must be 'normal' or 'sqrt'", 0, 0, "rcosdesign", "", "numkit:rcosdesign:shape");

    const keel::usize n = keel::as<keel::usize>(sp) * keel::as<keel::usize>(os) + 1u;
    Value out = Value::matrix(1, n, ValueType::DOUBLE, mr);
    (void)stem::comm::rcos_design(bVal, keel::as<keel::usize>(sp), keel::as<keel::usize>(os),
                                  rrc ? stem::comm::RcosShape::Sqrt : stem::comm::RcosShape::Normal,
                                  {out.doubleDataMut(), n});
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
    (void)stem::comm::gauss_design(btVal, keel::as<keel::usize>(sp), keel::as<keel::usize>(os),
                                   {out.doubleDataMut(), n});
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
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    if (isRow) {
        const keel::usize no = w * un;
        Value out = Value::matrix(1, no, ValueType::DOUBLE, mr);
        (void)stem::comm::rectpulse_2d(keel::MatRef<keel::f64>(xv, w, 1u), un,
                                       keel::MutMatRef<keel::f64>({out.doubleDataMut(), no}, no, 1u));
        return out;
    }
    const keel::usize ho = h * un;
    Value out = Value::matrix(ho, w, ValueType::DOUBLE, mr);
    if (ho > 0u && w > 0u) {
        (void)stem::comm::rectpulse_2d(keel::MatRef<keel::f64>(xv, h, w), un,
                                       keel::MutMatRef<keel::f64>({out.doubleDataMut(), ho * w}, ho, w));
    }
    return out;
}

Value intdump(const Value &x, const Value &nsamp, keel::Allocator *mr)
{
    const keel::i32 n = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(nsamp, 2, "n", "intdump"), 2, "n", "intdump");
    const auto &d = x.dims();
    const keel::usize h = d.rows(), w = d.cols();
    const keel::usize un = keel::as<keel::usize>(n);
    const bool isRow = (h == 1u && w >= 1u);
    if (isRow ? (w % un != 0u) : (h % un != 0u))
        throw Error("intdump: signal length must be a multiple of n", 0, 0, "intdump", "", "numkit:intdump:size");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    if (isRow) {
        const keel::usize no = w / un;
        Value out = Value::matrix(1, no, ValueType::DOUBLE, mr);
        (void)stem::comm::intdump_2d(keel::MatRef<keel::f64>(xv, w, 1u), un,
                                     keel::MutMatRef<keel::f64>({out.doubleDataMut(), no}, no, 1u));
        return out;
    }
    const keel::usize ho = h / un;
    Value out = Value::matrix(ho, w, ValueType::DOUBLE, mr);
    if (ho > 0u && w > 0u) {
        (void)stem::comm::intdump_2d(keel::MatRef<keel::f64>(xv, h, w), un,
                                     keel::MutMatRef<keel::f64>({out.doubleDataMut(), ho * w}, ho, w));
    }
    return out;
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

void biterr(const Value &x, const Value &y, const Value &k, const Value &,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (y.numel() != x.numel())
        throw Error("biterr: x and y must have the same number of elements", 0, 0, "biterr", "", "numkit:biterr:size");
    keel::i32 kVal = 0;
    if (!k.isEmpty()) {
        kVal = argcheck::expectedPositiveInteger(
            argcheck::expectedReal(k, 3, "k", "biterr"), 3, "k", "biterr");
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto res = stem::comm::bit_error_rate_f64(x.viewDouble(scratch), y.viewDouble(scratch), kVal);
    if (!res.is_ok())
        throw Error("biterr: inputs must be non-negative integers", 0, 0, "biterr", "", "numkit:biterr:negative");
    if (!outs.empty()) outs[0] = Value::scalar(keel::as<keel::f64>(res->count), mr);
    if (outs.size() >= 2u) outs[1] = Value::scalar(res->ratio, mr);
}

void symerr(const Value &x, const Value &y, const Value &flg, keel::MutArrayRef<Value> outs,
            keel::Allocator *mr)
{
    keel::String mode("overall");
    if (!flg.isEmpty()) {
        if (!detail::isText(flg))
            throw Error("symerr: flg must be 'overall', 'column-wise', or 'row-wise'",
                        0, 0, "symerr", "", "numkit:symerr:flg");
        mode = detail::toLowerAscii(flg.toString());
    }
    if (mode.empty() || mode == "overall") {
        if (y.numel() != x.numel())
            throw Error("symerr: x and y must have the same number of elements", 0, 0, "symerr", "", "numkit:symerr:size");
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto res = stem::comm::sym_error_rate(x.viewDouble(scratch), y.viewDouble(scratch));
        const auto stats = res.is_ok() ? *res : stem::comm::ErrorStats{};
        if (!outs.empty()) outs[0] = Value::scalar(keel::as<keel::f64>(stats.count), mr);
        if (outs.size() >= 2u) outs[1] = Value::scalar(stats.ratio, mr);
        return;
    }

    const keel::usize rows = x.dims().rows(), cols = x.dims().cols();
    if (y.dims().rows() != rows || y.dims().cols() != cols)
        throw Error("symerr: x and y must have the same dimensions", 0, 0, "symerr", "", "numkit:symerr:size");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::MatRef<keel::f64> xm(x.viewDouble(scratch), rows, cols);
    const keel::MatRef<keel::f64> ym(y.viewDouble(scratch), rows, cols);

    if (mode == "column-wise") {
        Value cV = Value::matrix(1, cols, ValueType::DOUBLE, mr);
        Value rV = Value::matrix(1, cols, ValueType::DOUBLE, mr);
        (void)stem::comm::sym_error_rate_cols(xm, ym, {cV.doubleDataMut(), cols}, {rV.doubleDataMut(), cols});
        if (!outs.empty()) outs[0] = keel::move(cV);
        if (outs.size() >= 2u) outs[1] = keel::move(rV);
        return;
    }
    if (mode == "row-wise") {
        Value cV = Value::matrix(rows, 1, ValueType::DOUBLE, mr);
        Value rV = Value::matrix(rows, 1, ValueType::DOUBLE, mr);
        (void)stem::comm::sym_error_rate_rows(xm, ym, {cV.doubleDataMut(), rows}, {rV.doubleDataMut(), rows});
        if (!outs.empty()) outs[0] = keel::move(cV);
        if (outs.size() >= 2u) outs[1] = keel::move(rV);
        return;
    }
    throw Error("symerr: flg must be 'overall', 'column-wise', or 'row-wise'", 0, 0, "symerr", "", "numkit:symerr:flg");
}

Value compand(const Value &in, const Value &param, const Value &v, const Value &method,
              keel::Allocator *mr)
{
    const keel::f64 paramVal = param.toScalar();
    const keel::f64 vVal = v.toScalar();
    const keel::String mStr = !method.isEmpty()
        ? (detail::isText(method) ? method.toString()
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
    if (n == 0u) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    (void)stem::comm::compand(in.viewDouble(scratch), paramVal, vVal, mode, {out.doubleDataMut(), n});
    return out;
}

} // namespace numkit::comm
