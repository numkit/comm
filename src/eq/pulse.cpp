// toolboxes/comm/src/eq/pulse.cpp
//
// rcosdesign — raised-cosine and root-raised-cosine FIR design.
// Closed-form coefficients:
//   RC:   p(t) = sinc(t/T) · cos(πβt/T) / (1 − (2βt/T)²)
//   RRC:  h(t) = (4β / π√T) · [cos((1+β)πt/T)
//                  + sin((1−β)πt/T) / (4βt/T)]
//                / (1 − (4βt/T)²)
// with the standard l'Hôpital limits at t = 0 and t = ±T/(4β).
// Output normalised to unit energy, matching MATLAB R2025b.

#include <keel/arena.h>
#include <keel/array.h>
#include <stem/comm.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/math.h>
#include <keel/ref.h>
#include <numkit/comm/eq/pulse.hpp>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>



namespace numkit::comm {

namespace {

void rcosdesign_argcheck(keel::f64 beta, keel::i32 span, keel::i32 sps, keel::StringRef shape)
{
    if (!(beta >= 0.0 && beta <= 1.0))
        throw Error("rcosdesign: beta must be in [0, 1]",
                    0, 0, "rcosdesign", "", "numkit:rcosdesign:beta");
    if (span <= 0)
        throw Error("rcosdesign: span must be a positive integer",
                    0, 0, "rcosdesign", "", "numkit:rcosdesign:span");
    if (sps <= 0)
        throw Error("rcosdesign: sps must be a positive integer",
                    0, 0, "rcosdesign", "", "numkit:rcosdesign:sps");

    const bool rrc = (shape.equals_ignore_ascii_case("sqrt") || shape == "SQRT");
    if (!rrc && shape != "normal" && shape != "Normal" &&
        shape != "NORMAL" && !shape.empty())
        throw Error("rcosdesign: shape must be 'normal' or 'sqrt'",
                    0, 0, "rcosdesign", "", "numkit:rcosdesign:shape");
}

void gaussdesign_argcheck(keel::f64 BT, keel::i32 span, keel::i32 sps)
{
    if (!(BT > 0.0))
        throw Error("gaussdesign: BT must be positive",
                    0, 0, "gaussdesign", "", "numkit:gaussdesign:BT");
    if (span <= 0)
        throw Error("gaussdesign: span must be a positive integer",
                    0, 0, "gaussdesign", "", "numkit:gaussdesign:span");
    if (sps <= 0)
        throw Error("gaussdesign: sps must be a positive integer",
                    0, 0, "gaussdesign", "", "numkit:gaussdesign:sps");
}

void rectpulse_argcheck(keel::i32 n)
{
    if (n <= 0)
        throw Error("rectpulse: n must be a positive integer",
                    0, 0, "rectpulse", "", "numkit:rectpulse:n");
}

void intdump_argcheck(const Value &x, keel::i32 n)
{
    if (n <= 0)
        throw Error("intdump: n must be a positive integer",
                    0, 0, "intdump", "", "numkit:intdump:n");
    const auto &d = x.dims();
    const keel::usize H = d.rows();
    const keel::usize W = d.cols();
    const bool is_row = (H == 1 && W >= 1);
    const keel::usize un = keel::as<keel::usize>(n);
    if (is_row) {
        if (W % un != 0)
            throw Error("intdump: row length must be a multiple of n",
                        0, 0, "intdump", "", "numkit:intdump:size");
    } else {
        if (H % un != 0)
            throw Error("intdump: column/row count must be a multiple of n",
                        0, 0, "intdump", "", "numkit:intdump:size");
    }
}

} // anonymous

Value rcosdesign(keel::f64 beta, keel::i32 span, keel::i32 sps,
                 keel::StringRef shape,
                 keel::Allocator *mr)
{
    rcosdesign_argcheck(beta, span, sps, shape);
    const bool rrc = (shape.equals_ignore_ascii_case("sqrt") || shape == "SQRT");
    const keel::usize N = keel::as<keel::usize>(span) * keel::as<keel::usize>(sps) + 1;
    Value r = Value::matrix(1, N, ValueType::DOUBLE, mr);
    (void)stem::comm::rcos_design(beta, keel::as<keel::usize>(span),
                                  keel::as<keel::usize>(sps),
                                  rrc ? stem::comm::RcosShape::Sqrt : stem::comm::RcosShape::Normal,
                                  {r.doubleDataMut(), N});
    return r;
}

Value gaussdesign(keel::f64 BT, keel::i32 span, keel::i32 sps,
                  keel::Allocator *mr)
{
    gaussdesign_argcheck(BT, span, sps);
    const keel::usize N = keel::as<keel::usize>(span) * keel::as<keel::usize>(sps) + 1;
    Value r = Value::matrix(1, N, ValueType::DOUBLE, mr);
    (void)stem::comm::gauss_design(BT, keel::as<keel::usize>(span),
                                   keel::as<keel::usize>(sps),
                                   {r.doubleDataMut(), N});
    return r;
}

Value rectpulse(const Value &x, keel::i32 n, keel::Allocator *mr)
{
    rectpulse_argcheck(n);

    const auto &d = x.dims();
    const keel::usize H = d.rows();
    const keel::usize W = d.cols();
    const keel::usize un = keel::as<keel::usize>(n);
    const bool is_row = (H == 1 && W >= 1);

    auto scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    if (is_row) {
        const keel::usize No = W * un;
        Value out = Value::matrix(1, No, ValueType::DOUBLE, mr);
        (void)stem::comm::rectpulse_2d(
            keel::MatRef<keel::f64>(xv, W, 1), un,
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), No), No, 1));
        return out;
    }
    const keel::usize Ho = H * un;
    Value out = Value::matrix(Ho, W, ValueType::DOUBLE, mr);
    if (Ho == 0 || W == 0) return out;
    (void)stem::comm::rectpulse_2d(
        keel::MatRef<keel::f64>(xv, H, W), un,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), Ho * W), Ho, W));
    return out;
}

Value intdump(const Value &x, keel::i32 n, keel::Allocator *mr)
{
    intdump_argcheck(x, n);

    const auto &d = x.dims();
    const keel::usize H = d.rows();
    const keel::usize W = d.cols();
    const keel::usize un = keel::as<keel::usize>(n);
    const bool is_row = (H == 1 && W >= 1);

    auto scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    if (is_row) {
        const keel::usize Wo = W / un;
        Value out = Value::matrix(1, Wo, ValueType::DOUBLE, mr);
        (void)stem::comm::intdump_2d(
            keel::MatRef<keel::f64>(xv, W, 1), un,
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), Wo), Wo, 1));
        return out;
    }
    const keel::usize Ho = H / un;
    Value out = Value::matrix(Ho, W, ValueType::DOUBLE, mr);
    if (Ho == 0 || W == 0) return out;
    (void)stem::comm::intdump_2d(
        keel::MatRef<keel::f64>(xv, H, W), un,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), Ho * W), Ho, W));
    return out;
}

} // namespace numkit::comm
