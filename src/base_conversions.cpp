// Base conversions and padded reshaping builtins (bit2int, int2bit, bi2de, de2bi, vec2mat).

#include "comm_internal.hpp"
#include <numkit/comm.hpp>

namespace numkit::comm {

namespace {

bool parseMsbFlag(const Value &v, const char *who)
{
    if (!detail::isText(v))
        throw Error(keel::format("{}: flag must be 'left-msb' or 'right-msb'", who),
                    0, 0, who, "", keel::format("numkit:{}:BadFlag", who));
    const keel::String s = v.toString();
    if (s == "left-msb") return true;
    if (s == "right-msb") return false;
    throw Error(keel::format("{}: unknown flag '{}'", who, s),
                0, 0, who, "", keel::format("numkit:{}:BadFlag", who));
}

} // namespace

Value bit2int(const Value &x, const Value &n, const Value &msbFirst, const Value &,
              const Value &, keel::Allocator *mr)
{
    const keel::i32 nVal = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(n, 2, "n", "bit2int"), 2, "n", "bit2int");
    if (nVal <= 0 || nVal > 64)
        throw Error("bit2int: n must be in 1..64", 0, 0, "bit2int", "", "numkit:bit2int:BadN");
    const bool msb = !msbFirst.isEmpty() ? (msbFirst.toScalar() != 0.0) : true;
    const keel::usize len = x.numel();
    const keel::usize un = keel::as<keel::usize>(nVal);
    if ((len % un) != 0u)
        throw Error("bit2int: numel(b) must be divisible by n", 0, 0, "bit2int", "", "numkit:bit2int:BadLen");
    const keel::usize m = len / un;
    Value out = Value::matrix(m, 1, ValueType::DOUBLE, mr);
    if (m == 0u) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    (void)stem::comm::bit_to_int(x.viewDouble(scratch), nVal, msb, {out.doubleDataMut(), m});
    return out;
}

Value int2bit(const Value &x, const Value &n, const Value &msbFirst, keel::Allocator *mr)
{
    const keel::i32 nVal = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(n, 2, "n", "int2bit"), 2, "n", "int2bit");
    if (nVal <= 0 || nVal > 64)
        throw Error("int2bit: n must be in 1..64", 0, 0, "int2bit", "", "numkit:int2bit:BadN");
    const bool msb = !msbFirst.isEmpty() ? (msbFirst.toScalar() != 0.0) : true;
    const keel::usize m = x.numel();
    const keel::usize un = keel::as<keel::usize>(nVal);
    Value out = Value::matrix(un, m, ValueType::DOUBLE, mr);
    if (m == 0u) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    (void)stem::comm::int_to_bit(x.viewDouble(scratch), nVal, msb,
                                 keel::MutMatRef<keel::f64>({out.doubleDataMut(), un * m}, un, m));
    return out;
}

Value bi2de(const Value &b, const Value &arg2, const Value &arg3, keel::Allocator *mr)
{
    keel::i32 base = 2;
    bool msb = false;
    auto absorb = [&](const Value &v, keel::i32 pos) {
        if (detail::isText(v)) msb = parseMsbFlag(v, "bi2de");
        else if (!v.isEmpty())
            base = argcheck::expectedInteger(argcheck::expectedReal(v, pos, "base", "bi2de"), pos, "base", "bi2de");
    };
    absorb(arg2, 2);
    absorb(arg3, 3);
    if (base < 2) throw Error("bi2de: base must be >= 2", 0, 0, "bi2de", "", "numkit:bi2de:BadBase");
    if (b.dims().is3D()) throw Error("bi2de: input must be 2D", 0, 0, "bi2de", "", "numkit:bi2de:Not2D");

    const keel::usize rows = b.dims().rows(), cols = b.dims().cols();
    Value out = Value::matrix(rows, 1, ValueType::DOUBLE, mr);
    if (rows == 0u) return out;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    (void)stem::comm::bi2de_2d(keel::MatRef<keel::f64>(b.viewDouble(scratch), rows, cols),
                               base, msb, {out.doubleDataMut(), rows});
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
        if (detail::isText(v)) {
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
    const bool has4 = !arg4.isEmpty() || detail::isText(arg4);
    const bool has3 = has4 || !arg3.isEmpty() || detail::isText(arg3);
    const bool has2 = has3 || !arg2.isEmpty() || detail::isText(arg2);
    absorb(arg2, 2, has2);
    absorb(arg3, 3, has3);
    absorb(arg4, 4, has4);
    if (base < 2) throw Error("de2bi: base must be >= 2", 0, 0, "de2bi", "", "numkit:de2bi:BadBase");

    const keel::usize r = d.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto dv = d.viewDouble(scratch);
    const keel::usize width = (nUser > 0) ? keel::as<keel::usize>(nUser) : stem::comm::de2bi_auto_width(dv, base);
    Value out = Value::matrix(r, width, ValueType::DOUBLE, mr);
    if (r == 0u) return out;
    (void)stem::comm::de2bi_2d(dv, width, base, msb,
                               keel::MutMatRef<keel::f64>({out.doubleDataMut(), r * width}, r, width));
    return out;
}

void vec2mat(const Value &vec, const Value &matCol, const Value &padding,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i32 n = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(matCol, 2, "n", "vec2mat"), 2, "n", "vec2mat");
    const keel::f64 padVal = !padding.isEmpty() ? padding.toScalar() : 0.0;
    const keel::usize len = vec.numel();
    const keel::usize cols = keel::as<keel::usize>(n);
    const keel::usize rows = (len + cols - 1u) / cols;
    const keel::usize pad = rows * cols - len;

    Value out = Value::matrix(rows, cols, ValueType::DOUBLE, mr);
    if (rows > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        (void)stem::comm::vec2mat_rowmajor(
            vec.viewDouble(scratch), cols, padVal,
            keel::MutMatRef<keel::f64>({out.doubleDataMut(), rows * cols}, rows, cols));
    }
    if (!outs.empty()) outs[0] = keel::move(out);
    if (outs.size() >= 2u) outs[1] = Value::scalar(keel::as<keel::f64>(pad), mr);
}

} // namespace numkit::comm
