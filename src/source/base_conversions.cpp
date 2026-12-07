// toolboxes/comm/src/source/base_conversions.cpp
//
// Communications Toolbox base-conversion utilities:
//
//   bit2int(b, n [, msbfirst])  Pack column-vector of bits into integers
//                                (n bits per int). Default msbfirst=true.
//   int2bit(d, n [, msbfirst])  Inverse: unpack integers into n-bit groups
//   bi2de(b [, base [, msbf]])  Legacy synonym (rows = numbers, default
//                                LSB-first / 'right-msb'). Optional base.
//   de2bi(d [, n [, base [, msbf]]])  Legacy inverse: rows = digit groups
//   vec2mat(v, n [, padval])    Reshape vector into N-column matrix with
//                                padding (default 0). Row-major fill.
//                                Two outputs: [m, padded] (count of pad
//                                values added to fill the last row).
//
// PMR HARD RULE: every fn takes std::pmr::memory_resource *mr.
// Scratch via ScratchArena/ScratchVec. No std::vector for transient
// buffers.

#include <keel/arena.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <stem/comm.h>
#include <numkit/comm/source/base_conversions.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>

namespace numkit::comm {

namespace {

void bi2de_argcheck(const Value &b, keel::i32 base)
{
    if (base < 2)
        throw Error("bi2de: base must be >= 2",
                    0, 0, "bi2de", "", "numkit:bi2de:BadBase");
    if (b.dims().is3D())
        throw Error("bi2de: input must be 2D",
                    0, 0, "bi2de", "", "numkit:bi2de:Not2D");
}

} // namespace

Value bit2int(const Value &b, keel::i32 n, bool msbfirst,
              keel::Allocator *mr)
{
    if (n <= 0 || n > 64)
        throw Error("bit2int: n must be in 1..64",
                    0, 0, "bit2int", "", "numkit:bit2int:BadN");
    const keel::usize L = b.numel();
    const keel::usize un = keel::as<keel::usize>(n);
    if (L % un != 0)
        throw Error("bit2int: numel(b) must be divisible by n",
                    0, 0, "bit2int", "", "numkit:bit2int:BadLen");
    const keel::usize M = L / un;
    Value out = Value::matrix(M, 1, ValueType::DOUBLE, mr);
    if (M == 0) return out;
    auto scratch = keel::get_scratch(mr);
    (void)stem::comm::bit_to_int(b.viewDouble(scratch), n, msbfirst,
                                 keel::MutArrayRef<keel::f64>(out.doubleDataMut(), M));
    return out;
}

Value int2bit(const Value &d, keel::i32 n, bool msbfirst,
              keel::Allocator *mr)
{
    if (n <= 0 || n > 64)
        throw Error("int2bit: n must be in 1..64",
                    0, 0, "int2bit", "", "numkit:int2bit:BadN");
    const keel::usize M = d.numel();
    const keel::usize un = keel::as<keel::usize>(n);
    Value out = Value::matrix(un, M, ValueType::DOUBLE, mr);
    if (M == 0) return out;
    auto scratch = keel::get_scratch(mr);
    (void)stem::comm::int_to_bit(
        d.viewDouble(scratch), n, msbfirst,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), un * M), un, M));
    return out;
}

Value bi2de(const Value &b, keel::i32 base, bool msbfirst,
            keel::Allocator *mr)
{
    bi2de_argcheck(b, base);
    const keel::usize R = b.dims().rows();
    const keel::usize C = b.dims().cols();
    Value out = Value::matrix(R, 1, ValueType::DOUBLE, mr);
    if (R == 0) return out;
    auto scratch = keel::get_scratch(mr);
    (void)stem::comm::bi2de_2d(
        keel::MatRef<keel::f64>(b.viewDouble(scratch), R, C), base, msbfirst,
        keel::MutArrayRef<keel::f64>(out.doubleDataMut(), R));
    return out;
}

Value de2bi(const Value &d, keel::i32 n_user, keel::i32 base, bool msbfirst,
            keel::Allocator *mr)
{
    if (base < 2)
        throw Error("de2bi: base must be >= 2",
                    0, 0, "de2bi", "", "numkit:de2bi:BadBase");
    const keel::usize R = d.numel();
    auto scratch = keel::get_scratch(mr);
    const auto dv = d.viewDouble(scratch);
    const keel::usize width = (n_user > 0)
                            ? keel::as<keel::usize>(n_user)
                            : stem::comm::de2bi_auto_width(dv, base);
    Value out = Value::matrix(R, width, ValueType::DOUBLE, mr);
    if (R == 0) return out;
    (void)stem::comm::de2bi_2d(
        dv, width, base, msbfirst,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), R * width), R, width));
    return out;
}

keel::Pair<Value, keel::i32>
vec2mat(const Value &v, keel::i32 n, keel::f64 padval, keel::Allocator *mr)
{
    if (n <= 0)
        throw Error("vec2mat: n must be positive",
                    0, 0, "vec2mat", "", "numkit:vec2mat:BadN");
    const keel::usize L = v.numel();
    const keel::usize cols = keel::as<keel::usize>(n);
    const keel::usize rows = (L + cols - 1) / cols;
    const keel::usize pad  = rows * cols - L;
    Value out = Value::matrix(rows, cols, ValueType::DOUBLE, mr);
    if (rows == 0) return {out, 0};
    auto scratch = keel::get_scratch(mr);
    (void)stem::comm::vec2mat_rowmajor(
        v.viewDouble(scratch), cols, padval,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), rows * cols), rows, cols));
    return {out, keel::as<keel::i32>(pad)};
}

} // namespace numkit::comm
