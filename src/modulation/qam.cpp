// toolboxes/comm/src/modulation/qam.cpp
//
// M-PAM, rectangular M-QAM, and modnorm, delegated to stem::comm.

#include <keel/arena.h>
#include <keel/array.h>
#include <stem/comm.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <numkit/comm/modulation/qam.hpp>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>

namespace numkit::comm {

namespace {

stem::comm::SymbolOrder parseOrder(keel::StringRef order) {
    return (order == "bin") ? stem::comm::SymbolOrder::Binary
                            : stem::comm::SymbolOrder::Gray;
}

Value alloc_double_like(keel::Allocator *mr, const Value &x) {
    const auto &d = x.dims();
    if (x.isScalar()) return Value::scalar(0.0, mr);
    if (d.is3D())
        return Value::matrix3d(d.rows(), d.cols(), d.pages(), ValueType::DOUBLE, mr);
    return Value::matrix(d.rows(), d.cols(), ValueType::DOUBLE, mr);
}

Value alloc_complex_like(keel::Allocator *mr, const Value &x) {
    const auto &d = x.dims();
    if (x.isScalar()) return Value::matrix(1, 1, ValueType::COMPLEX, mr);
    if (d.is3D())
        return Value::matrix3d(d.rows(), d.cols(), d.pages(), ValueType::COMPLEX, mr);
    return Value::matrix(d.rows(), d.cols(), ValueType::COMPLEX, mr);
}

void pammod_argcheck(keel::i32 M) {
    if (M < 2)
        throw Error("pammod: M must be ≥ 2", 0, 0, "pammod", "", "numkit:pammod:badM");
}

void pamdemod_argcheck(keel::i32 M) {
    if (M < 2)
        throw Error("pamdemod: M must be ≥ 2", 0, 0, "pamdemod", "", "numkit:pamdemod:badM");
}

void qammod_argcheck(keel::i32 M) {
    if (M < 4)
        throw Error("qammod: M must be ≥ 4", 0, 0, "qammod", "", "numkit:qammod:badM");
}

void qamdemod_argcheck(keel::i32 M) {
    if (M < 4)
        throw Error("qamdemod: M must be ≥ 4", 0, 0, "qamdemod", "", "numkit:qamdemod:badM");
}

void modnorm_argcheck(const Value &ref, keel::StringRef type, keel::f64 target) {
    (void)ref;
    (void)type;
    (void)target;
}

} // anonymous

Value pammod(const Value &x, keel::i32 M, keel::f64 ini_phase,
             keel::StringRef symbol_order, keel::Allocator *mr)
{
    pammod_argcheck(M);
    Value out = alloc_complex_like(mr, x);
    const keel::usize N = x.numel();
    if (N == 0) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::i32> syms(N, scratch.allocator());
    for (keel::usize i = 0; i < N; ++i) syms[i] = keel::as<keel::i32>(x.elemAsDouble(i));
    (void)stem::comm::pam_mod(syms, keel::as<keel::i32>(M), ini_phase,
                              parseOrder(symbol_order), {out.complexDataMut(), N});
    return out;
}

Value pamdemod(const Value &y, keel::i32 M, keel::f64 ini_phase,
               keel::StringRef symbol_order, keel::Allocator *mr)
{
    pamdemod_argcheck(M);
    Value out = alloc_double_like(mr, y);
    const keel::usize N = y.numel();
    if (N == 0) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::i32> syms(N, scratch.allocator());
    if (y.type() == ValueType::COMPLEX) {
        (void)stem::comm::pam_demod({y.complexData(), N}, keel::as<keel::i32>(M), ini_phase,
                                    parseOrder(symbol_order), syms);
    } else {
        keel::Array<keel::c64> samples(N, scratch.allocator());
        for (keel::usize i = 0; i < N; ++i) samples[i] = keel::c64(y.elemAsDouble(i), 0.0);
        (void)stem::comm::pam_demod(samples, keel::as<keel::i32>(M), ini_phase,
                                    parseOrder(symbol_order), syms);
    }
    keel::f64 *od = out.doubleDataMut();
    for (keel::usize i = 0; i < N; ++i) od[i] = keel::as<keel::f64>(syms[i]);
    return out;
}

Value qammod(const Value &x, keel::i32 M, keel::StringRef symbol_order,
             bool unit_power, keel::Allocator *mr)
{
    qammod_argcheck(M);
    Value out = alloc_complex_like(mr, x);
    const keel::usize N = x.numel();
    if (N == 0) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::i32> syms(N, scratch.allocator());
    for (keel::usize i = 0; i < N; ++i) syms[i] = keel::as<keel::i32>(x.elemAsDouble(i));
    (void)stem::comm::qam_mod(syms, keel::as<keel::i32>(M), parseOrder(symbol_order),
                              unit_power, {out.complexDataMut(), N});
    return out;
}

Value qamdemod(const Value &y, keel::i32 M, keel::StringRef symbol_order,
               bool unit_power, keel::Allocator *mr)
{
    qamdemod_argcheck(M);
    Value out = alloc_double_like(mr, y);
    const keel::usize N = y.numel();
    if (N == 0) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::i32> syms(N, scratch.allocator());
    if (y.type() == ValueType::COMPLEX) {
        (void)stem::comm::qam_demod({y.complexData(), N}, keel::as<keel::i32>(M),
                                    parseOrder(symbol_order), unit_power, syms);
    } else {
        keel::Array<keel::c64> samples(N, scratch.allocator());
        for (keel::usize i = 0; i < N; ++i) samples[i] = keel::c64(y.elemAsDouble(i), 0.0);
        (void)stem::comm::qam_demod(samples, keel::as<keel::i32>(M),
                                    parseOrder(symbol_order), unit_power, syms);
    }
    keel::f64 *od = out.doubleDataMut();
    for (keel::usize i = 0; i < N; ++i) od[i] = keel::as<keel::f64>(syms[i]);
    return out;
}

Value modnorm(const Value &ref, keel::StringRef type, keel::f64 target, keel::Allocator *mr)
{
    modnorm_argcheck(ref, type, target);
    const keel::usize N = ref.numel();
    if (N == 0) return Value::scalar(1.0, mr);
    const auto mode = (type == "avpow") ? stem::comm::NormMode::AveragePower
                                        : stem::comm::NormMode::PeakPower;
    if (ref.type() == ValueType::COMPLEX) {
        const auto r = stem::comm::modnorm({ref.complexData(), N}, mode, target);
        return Value::scalar(r.is_ok() ? *r : keel::Limits<keel::f64>::quiet_nan(), mr);
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::c64> c(N, scratch.allocator());
    for (keel::usize i = 0; i < N; ++i) c[i] = keel::c64(ref.elemAsDouble(i), 0.0);
    const auto r = stem::comm::modnorm(c, mode, target);
    return Value::scalar(r.is_ok() ? *r : keel::Limits<keel::f64>::quiet_nan(), mr);
}

} // namespace numkit::comm
