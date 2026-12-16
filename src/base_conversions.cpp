// Base conversions and padded reshaping builtins (bit2int, int2bit, bi2de, de2bi, vec2mat).

#include "comm_internal.hpp"
#include <numkit/comm.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::comm {

namespace {

bool parseMsbFlag(const Value &v, keel::StringRef who)
{
    if (!v.isText())
        throw Error(keel::format("{}: flag must be 'left-msb' or 'right-msb'", who),
                    0, 0, who, "", keel::format("numkit:{}:BadFlag", who));
    const keel::String s = v.toString();
    if (s == "left-msb") return true;
    if (s == "right-msb") return false;
    throw Error(keel::format("{}: unknown flag '{}'", who, s),
                0, 0, who, "", keel::format("numkit:{}:BadFlag", who));
}

} // namespace

Value bit2int(const Value &x, const Value &n, const Value &msbFirst, const Value &arg4,
              const Value &arg5, keel::Allocator *mr)
{
    const keel::i32 nVal = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(n, 2, "n", "bit2int"), 2, "n", "bit2int");
    if (nVal <= 0 || nVal > 64)
        throw Error("bit2int: n must be in 1..64", 0, 0, "bit2int", "", "numkit:bit2int:BadN");
    if (!x.isNumeric() && !x.isLogical())
        throw Error("bit2int: x must be numeric or logical", 0, 0, "bit2int", "", "numkit:bit2int:BadX");
    if (x.dims().ndim() > 2u)
        throw Error("bit2int: x must be 2-D", 0, 0, "bit2int", "", "numkit:bit2int:Not2D");

    bool msb = true;
    bool isSigned = false;
    auto parseSignedVal = [](const Value &val) -> bool {
        if ((!val.isLogical() && !val.isNumeric()) || !val.isScalar() || val.isComplex())
            throw Error("bit2int: IsSigned must be a logical or numeric scalar",
                        0, 0, "bit2int", "", "numkit:bit2int:BadNV");
        return val.toBool();
    };
    if (msbFirst.isText()) {
        if (!msbFirst.toString().equals_ignore_ascii_case("IsSigned") || !arg5.isEmpty())
            throw Error("bit2int: unrecognized name-value argument", 0, 0, "bit2int", "", "numkit:bit2int:BadNV");
        isSigned = parseSignedVal(arg4);
    } else {
        if (!msbFirst.isEmpty()) {
            if ((!msbFirst.isLogical() && !msbFirst.isNumeric()) || !msbFirst.isScalar() || msbFirst.isComplex())
                throw Error("bit2int: msbfirst must be a logical scalar", 0, 0, "bit2int", "", "numkit:bit2int:BadMsb");
            msb = msbFirst.toBool();
        }
        if (!arg4.isEmpty()) {
            if (!arg4.isText() || !arg4.toString().equals_ignore_ascii_case("IsSigned"))
                throw Error("bit2int: expected 'IsSigned' name-value pair", 0, 0, "bit2int", "", "numkit:bit2int:BadNV");
            isSigned = parseSignedVal(arg5);
        } else if (!arg5.isEmpty()) {
            throw Error("bit2int: unexpected trailing argument", 0, 0, "bit2int", "", "numkit:bit2int:BadNV");
        }
    }

    const keel::usize un = keel::as<keel::usize>(nVal);
    const keel::usize rows = x.dims().rows(), cols = x.dims().cols();
    if ((rows % un) != 0u)
        throw Error("bit2int: size(x, 1) must be divisible by n", 0, 0, "bit2int", "", "numkit:bit2int:BadLen");
    const keel::usize outRows = rows / un;
    const ValueType outTy = x.isLogical() ? ValueType::DOUBLE : x.type();
    if (outRows == 0u || cols == 0u) return Value::matrix(outRows, cols, outTy, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> outBuf(outRows * cols, 0.0, scratch.allocator());
    detail::throwIfErr(
        stem::comm::bit_to_int_2d(
            keel::MatRef<keel::f64>(coerce::viewDouble(x, scratch), rows, cols),
            nVal, msb, isSigned,
            keel::MutMatRef<keel::f64>({outBuf.data(), outRows * cols}, outRows, cols)),
        "bit2int", "numkit:bit2int:BadBits", "bit2int: input elements must be 0 or 1");
    return fromBuffer(Dims{outRows, cols}, outBuf.as_ref(), outTy, mr);
}

Value int2bit(const Value &x, const Value &n, const Value &msbFirst, keel::Allocator *mr)
{
    const keel::i32 nVal = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(n, 2, "n", "int2bit"), 2, "n", "int2bit");
    if (nVal <= 0 || nVal > 64)
        throw Error("int2bit: n must be in 1..64", 0, 0, "int2bit", "", "numkit:int2bit:BadN");
    if (!x.isNumeric() && !x.isLogical())
        throw Error("int2bit: x must be numeric or logical", 0, 0, "int2bit", "", "numkit:int2bit:BadX");
    if (x.dims().ndim() > 2u)
        throw Error("int2bit: x must be 2-D", 0, 0, "int2bit", "", "numkit:int2bit:Not2D");

    const bool msb = !msbFirst.isEmpty() ? msbFirst.toBool() : true;
    const keel::usize un = keel::as<keel::usize>(nVal);
    const keel::usize rows = x.dims().rows(), cols = x.dims().cols();
    const keel::usize outRows = rows * un;
    const ValueType outTy = x.isLogical() ? ValueType::DOUBLE : x.type();
    if (outRows == 0u || cols == 0u) return Value::matrix(outRows, cols, outTy, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> outBuf(outRows * cols, 0.0, scratch.allocator());
    detail::throwIfErr(
        stem::comm::int_to_bit_2d(
            keel::MatRef<keel::f64>(coerce::viewDouble(x, scratch), rows, cols),
            nVal, msb,
            keel::MutMatRef<keel::f64>({outBuf.data(), outRows * cols}, outRows, cols)),
        "int2bit", "numkit:int2bit:BadInt", "int2bit: input elements must be finite integers");
    return fromBuffer(Dims{outRows, cols}, outBuf.as_ref(), outTy, mr);
}

Value bi2de(const Value &b, const Value &arg2, const Value &arg3, keel::Allocator *mr)
{
    keel::i32 base = 2;
    bool msb = false;
    auto absorb = [&](const Value &v, keel::i32 pos) {
        if (v.isText()) msb = parseMsbFlag(v, "bi2de");
        else if (!v.isEmpty())
            base = argcheck::expectedInteger(argcheck::expectedReal(v, pos, "base", "bi2de"), pos, "base", "bi2de");
    };
    absorb(arg2, 2);
    absorb(arg3, 3);
    if (base < 2) throw Error("bi2de: base must be >= 2", 0, 0, "bi2de", "", "numkit:bi2de:BadBase");
    argcheck::require2DMatrix(b, "bi2de", "b", 1, "Not2D");

    const keel::usize rows = b.dims().rows(), cols = b.dims().cols();
    Value out = Value::matrix(rows, 1, ValueType::DOUBLE, mr);
    if (rows == 0u) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    detail::throwIfErr(
        stem::comm::bi2de_2d(keel::MatRef<keel::f64>(coerce::viewDouble(b, scratch), rows, cols),
                             base, msb, {out.dataMut<keel::f64>(), rows}),
        "bi2de", "numkit:bi2de:OutOfRange", "bi2de: digits must be finite integers in [0, p-1]");
    return out;
}

Value de2bi(const Value &d, const Value &arg2, const Value &arg3, const Value &arg4,
            keel::Allocator *mr)
{
    keel::i32 nUser = -1;
    keel::i32 base = 2;
    bool msb = false;
    keel::i32 numericFound = 0;
    auto absorb = [&](const Value &v, keel::i32 pos, bool present) {
        if (!present) return;
        if (v.isText()) {
            msb = parseMsbFlag(v, "de2bi");
        } else if (numericFound == 0) {
            if (!v.isEmpty())
                nUser = argcheck::expectedPositiveInteger(argcheck::expectedReal(v, pos, "n", "de2bi"), pos, "n", "de2bi");
            ++numericFound;
        } else {
            if (!v.isEmpty())
                base = argcheck::expectedInteger(argcheck::expectedReal(v, pos, "base", "de2bi"), pos, "base", "de2bi");
            ++numericFound;
        }
    };
    const bool has4 = !arg4.isEmpty() || arg4.isText();
    const bool has3 = has4 || !arg3.isEmpty() || arg3.isText();
    const bool has2 = has3 || !arg2.isEmpty() || arg2.isText();
    absorb(arg2, 2, has2);
    absorb(arg3, 3, has3);
    absorb(arg4, 4, has4);
    if (base < 2) throw Error("de2bi: base must be >= 2", 0, 0, "de2bi", "", "numkit:de2bi:BadBase");
    if (!d.isNumeric() && !d.isLogical())
        throw Error("de2bi: d must be numeric or logical", 0, 0, "de2bi", "", "numkit:de2bi:BadD");

    const keel::usize r = d.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto dv = coerce::viewDouble(d, scratch);
    if (!stem::comm::validate_nonneg_integers(dv))
        throw Error("de2bi: inputs must be finite non-negative integers", 0, 0, "de2bi", "", "numkit:de2bi:NegInput");
    const keel::usize minWidth = stem::comm::de2bi_auto_width(dv, base);
    if (nUser > 0 && keel::as<keel::usize>(nUser) < minWidth)
        throw Error("de2bi: specified number of columns n is too small for input values",
                    0, 0, "de2bi", "", "numkit:de2bi:SmallN");
    const keel::usize width = (nUser > 0) ? keel::as<keel::usize>(nUser) : minWidth;
    const ValueType outTy = d.isNumeric() ? d.type() : ValueType::DOUBLE;
    if (r == 0u || width == 0u) return Value::matrix(r, width, outTy, mr);

    keel::Array<keel::f64> outBuf(r * width, 0.0, scratch.allocator());
    detail::throwIfErr(
        stem::comm::de2bi_2d(dv, width, base, msb,
                             keel::MutMatRef<keel::f64>({outBuf.data(), r * width}, r, width)),
        "de2bi", "numkit:de2bi:Invalid", "de2bi: conversion failed");
    return fromBuffer(Dims{r, width}, outBuf.as_ref(), outTy, mr);
}

void vec2mat(const Value &vec, const Value &matCol, const Value &padding,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i32 n = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(matCol, 2, "n", "vec2mat"), 2, "n", "vec2mat");
    const keel::usize len = vec.numel();
    const keel::usize cols = keel::as<keel::usize>(n);
    const keel::usize rows = (len + cols - 1u) / cols;
    const keel::usize pad = rows * cols - len;

    const bool useComplex = vec.isComplex() || (!padding.isEmpty() && padding.isComplex());
    Value out = Value::matrix(rows, cols, useComplex ? ValueType::COMPLEX : ValueType::DOUBLE, mr);
    if (rows > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        if (useComplex) {
            const keel::c64 padVal = !padding.isEmpty() ? padding.toComplexScalar() : keel::c64(0.0, 0.0);
            keel::discard(stem::comm::vec2mat_rowmajor_complex(
                coerce::viewComplex(vec, scratch), cols, padVal,
                keel::MutMatRef<keel::c64>({out.dataMut<keel::c64>(), rows * cols}, rows, cols)));
        } else {
            const keel::f64 padVal = !padding.isEmpty() ? padding.toScalar() : 0.0;
            keel::discard(stem::comm::vec2mat_rowmajor(
                coerce::viewDouble(vec, scratch), cols, padVal,
                keel::MutMatRef<keel::f64>({out.dataMut<keel::f64>(), rows * cols}, rows, cols)));
        }
    }
    if (!outs.empty()) outs[0] = keel::move(out);
    if (outs.size() >= 2u) outs[1] = Value::scalar(keel::as<keel::f64>(pad), mr);
}

} // namespace numkit::comm
