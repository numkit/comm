// Shared M01 modulation/demodulation validation, NV parsing, bit-packing, and LLR dispatch.

#include "comm_internal.hpp"
#include <numkit/comm.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::comm::detail {

namespace {

ValueType parseModOutDt(const Value &val, keel::StringRef fn)
{
    if (!val.isText())
        throw Error(keel::format("{}: OutputDataType must be 'double' or 'single'", fn),
                    0, 0, fn, "", keel::format("numkit:{}:BadOutType", fn));
    const keel::String s = toLowerAscii(val.toString());
    if (s == "double") return ValueType::COMPLEX;
    if (s == "single") return ValueType::COMPLEX_SINGLE;
    throw Error(keel::format("{}: OutputDataType must be 'double' or 'single'", fn),
                0, 0, fn, "", keel::format("numkit:{}:BadOutType", fn));
}

void parseDemodOutDt(const Value &val, keel::StringRef fn, DemodNvOpts &out)
{
    if (!val.isText())
        throw Error(keel::format("{}: OutputDataType must be a string", fn),
                    0, 0, fn, "", keel::format("numkit:{}:BadOutType", fn));
    const keel::String s = toLowerAscii(val.toString());
    out.hasOutType = true;
    out.outTypeFullPrec = false;
    if (s == "full precision") { out.outTypeFullPrec = true; return; }
    if (s == "double") { out.outType = ValueType::DOUBLE; return; }
    if (s == "single") { out.outType = ValueType::SINGLE; return; }
    if (s == "logical") { out.outType = ValueType::LOGICAL; return; }
    if (s == "int8") { out.outType = ValueType::INT8; return; }
    if (s == "int16") { out.outType = ValueType::INT16; return; }
    if (s == "int32") { out.outType = ValueType::INT32; return; }
    if (s == "uint8") { out.outType = ValueType::UINT8; return; }
    if (s == "uint16") { out.outType = ValueType::UINT16; return; }
    if (s == "uint32") { out.outType = ValueType::UINT32; return; }
    throw Error(keel::format("{}: unsupported OutputDataType '{}'", fn, s),
                0, 0, fn, "", keel::format("numkit:{}:BadOutType", fn));
}

void checkOutDtCompatible(const DemodNvOpts &opts, keel::StringRef fn)
{
    if (!opts.hasOutType || opts.outTypeFullPrec) return;
    const bool isLlr = (opts.outKind == DemodOutKind::Llr || opts.outKind == DemodOutKind::ApproxLlr);
    if (isLlr && opts.outType != ValueType::DOUBLE && opts.outType != ValueType::SINGLE)
        throw Error(keel::format("{}: LLR OutputDataType must be 'Full precision', 'double', or 'single'", fn),
                    0, 0, fn, "", keel::format("numkit:{}:BadOutType", fn));
}

} // namespace

stem::comm::SymbolOrder parseSymbolOrderStrict(keel::StringRef s, keel::StringRef fn)
{
    if (s.equals_ignore_ascii_case("bin")) return stem::comm::SymbolOrder::Binary;
    if (s.equals_ignore_ascii_case("gray")) return stem::comm::SymbolOrder::Gray;
    throw Error(keel::format("{}: symbol order must be 'bin' or 'gray'", fn),
                0, 0, fn, "", keel::format("numkit:{}:BadSymbolOrder", fn));
}

Value castOutputDataType(const Value &v, ValueType target, keel::Allocator *mr)
{
    if (v.type() == target) return v;
    if (v.isComplex() && target == ValueType::COMPLEX_SINGLE)
        return numkit::coerce::narrowDoubleToType(v, ValueType::SINGLE, mr);
    return numkit::coerce::narrowDoubleToType(v, target, mr);
}

keel::usize bitsPerSymbolPow2(keel::usize mTotal, keel::StringRef fn)
{
    if (mTotal < 2u || !keel::is_power_of_two(mTotal))
        throw Error(keel::format("{}: constellation size must be a power of 2 (>= 2) in bit/LLR mode", fn),
                    0, 0, fn, "", keel::format("numkit:{}:NotPow2", fn));
    return keel::as<keel::usize>(keel::countr_zero(keel::as<keel::u64>(mTotal)));
}

void parseModNv(keel::ArrayRef<Value> nv, keel::StringRef fn, bool allowUap, bool allowOutDt, ModNvOpts &out)
{
    if (nv.empty()) return;
    argcheck::ArgParser parser(nv, fn, 3u);
    parser.forEachRawNvPair([&](keel::StringRef rawKey, const Value &val) {
        const keel::String key = toLowerAscii(rawKey);
        if (key == "inputtype") {
            if (!val.isText())
                throw Error(keel::format("{}: InputType must be 'integer' or 'bit'", fn),
                            0, 0, fn, "", keel::format("numkit:{}:BadInputType", fn));
            const keel::String v = toLowerAscii(val.toString());
            if (v == "bit") out.bitInput = true;
            else if (v == "integer") out.bitInput = false;
            else throw Error(keel::format("{}: InputType must be 'integer' or 'bit'", fn),
                             0, 0, fn, "", keel::format("numkit:{}:BadInputType", fn));
        } else if (allowUap && key == "unitaveragepower") {
            out.unitAvgPower = val.toBool();
        } else if (allowOutDt && key == "outputdatatype") {
            out.outType = parseModOutDt(val, fn);
            out.hasOutType = true;
        } else if (key != "plotconstellation") {
            throw Error(keel::format("{}: unknown option '{}'", fn, rawKey),
                        0, 0, fn, "", keel::format("numkit:{}:BadOption", fn));
        }
    }, keel::format("numkit:{}:BadNV", fn));
}

void parseDemodNv(keel::ArrayRef<Value> nv, keel::StringRef fn, bool allowUap, DemodNvOpts &out)
{
    if (!nv.empty()) {
        argcheck::ArgParser parser(nv, fn, 3u);
        parser.forEachRawNvPair([&](keel::StringRef rawKey, const Value &val) {
            const keel::String key = toLowerAscii(rawKey);
            if (key == "outputtype") {
                if (!val.isText())
                    throw Error(keel::format("{}: OutputType must be a string", fn),
                                0, 0, fn, "", keel::format("numkit:{}:BadOutputType", fn));
                const keel::String v = toLowerAscii(val.toString());
                if (v == "integer") out.outKind = DemodOutKind::Integer;
                else if (v == "bit") out.outKind = DemodOutKind::Bit;
                else if (v == "llr") out.outKind = DemodOutKind::Llr;
                else if (v == "approxllr") out.outKind = DemodOutKind::ApproxLlr;
                else throw Error(keel::format("{}: invalid OutputType '{}'", fn, v),
                                 0, 0, fn, "", keel::format("numkit:{}:BadOutputType", fn));
            } else if (allowUap && key == "unitaveragepower") {
                out.unitAvgPower = val.toBool();
            } else if (key == "noisevariance") {
                if (!val.isScalar() || !val.isNumeric() || val.isComplex())
                    throw Error(keel::format("{}: NoiseVariance must be a positive real scalar", fn),
                                0, 0, fn, "", keel::format("numkit:{}:BadNoiseVariance", fn));
                out.noiseVar = val.toScalar();
                if (!keel::is_finite(out.noiseVar) || !(out.noiseVar > 0.0))
                    throw Error(keel::format("{}: NoiseVariance must be positive and finite", fn),
                                0, 0, fn, "", keel::format("numkit:{}:BadNoiseVariance", fn));
            } else if (key == "outputdatatype") {
                parseDemodOutDt(val, fn, out);
            } else if (key != "plotconstellation") {
                throw Error(keel::format("{}: unknown option '{}'", fn, rawKey),
                            0, 0, fn, "", keel::format("numkit:{}:BadOption", fn));
            }
        }, keel::format("numkit:{}:BadNV", fn));
    }
    checkOutDtCompatible(out, fn);
}

Value packBits2D(const Value &bits, keel::usize bps, keel::StringRef fn, keel::Allocator *mr)
{
    if ((!bits.isNumeric() && !bits.isLogical()) || bits.isComplex())
        throw Error(keel::format("{}: bit input must be real numeric or logical", fn),
                    0, 0, fn, "", keel::format("numkit:{}:InvalidBit", fn));
    const keel::usize h = bits.dims().rows();
    const keel::usize w = bits.dims().cols();
    if (bits.numel() != h * w)
        throw Error(keel::format("{}: bit input must be 2-D", fn),
                    0, 0, fn, "", keel::format("numkit:{}:BitLength", fn));
    const bool rowVec = (h == 1u && w > 1u);
    const keel::usize bitLen = rowVec ? w : h;
    if (bitLen == 0u || (bitLen % bps) != 0u)
        throw Error(keel::format("{}: bit input length must be a multiple of log2(M)", fn),
                    0, 0, fn, "", keel::format("numkit:{}:BitLength", fn));
    const keel::usize nSyms = bitLen / bps;
    const keel::usize nCols = rowVec ? 1u : w;
    Value syms = rowVec ? Value::matrix(1u, nSyms, ValueType::DOUBLE, mr)
                        : Value::matrix(nSyms, nCols, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = numkit::coerce::viewDouble(bits, scratch);
    const keel::MatRef<keel::f64> inMat = rowVec ? keel::MatRef<keel::f64>(xv, w, 1u)
                                                 : keel::MatRef<keel::f64>(xv, h, w);
    const keel::MutMatRef<keel::f64> outMat(
        keel::MutArrayRef<keel::f64>(syms.dataMut<keel::f64>(), nSyms * nCols), nSyms, nCols);
    if (!stem::comm::pack_bits_to_symbols_2d(inMat, bps, outMat).is_ok())
        throw Error(keel::format("{}: bit input must contain only 0 and 1", fn),
                    0, 0, fn, "", keel::format("numkit:{}:InvalidBit", fn));
    return syms;
}

Value demodConstellation(const Value &y, keel::ArrayRef<keel::c64> constellation,
                           const DemodNvOpts &opts, keel::StringRef fn, keel::Allocator *mr)
{
    if (!y.isNumeric())
        throw Error(keel::format("{}: input signal must be numeric", fn),
                    0, 0, fn, "", keel::format("numkit:{}:InputType", fn));
    const keel::usize mTotal = constellation.size();
    const keel::usize n = y.numel();
    const keel::usize h = y.dims().rows();
    const keel::usize w = y.dims().cols();
    const bool isSng = isSinglePrecision(y);
    ValueType targetType = isSng ? ValueType::SINGLE : ValueType::DOUBLE;
    if (opts.hasOutType && !opts.outTypeFullPrec) targetType = opts.outType;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (opts.outKind == DemodOutKind::Llr || opts.outKind == DemodOutKind::ApproxLlr) {
        if (n != h * w)
            throw Error(keel::format("{}: input signal must be 2-D", fn),
                        0, 0, fn, "", keel::format("numkit:{}:InputShape", fn));
        const keel::usize bps = bitsPerSymbolPow2(mTotal, fn);
        const bool rowVec = (h == 1u && w > 1u);
        const Dims outDims = rowVec ? Dims(1u, w * bps) : Dims(h * bps, w);
        keel::Array<keel::f64> llrOut(n * bps, 0.0, scratch.allocator());
        if (n > 0u) {
            const auto mode = (opts.outKind == DemodOutKind::ApproxLlr)
                ? stem::comm::SoftDemodMode::ApproxLlr : stem::comm::SoftDemodMode::ExactLlr;
            throwIfErr(stem::comm::constellation_llr(
                numkit::coerce::viewComplex(y, scratch), constellation, opts.noiseVar, mode, llrOut.as_mut_ref()),
                fn, keel::format("numkit:{}:LLR", fn).c_str(), "failed LLR demodulation");
        }
        return fromBuffer(outDims, llrOut.as_ref(), targetType, mr);
    }

    keel::Array<keel::i32> idx(n, 0, scratch.allocator());
    if (n > 0u) {
        throwIfErr(stem::comm::genqam_demod(numkit::coerce::viewComplex(y, scratch), constellation, idx.as_mut_ref()),
                   fn, keel::format("numkit:{}:Demod", fn).c_str(), "demodulation failed");
    }
    if (opts.outKind == DemodOutKind::Bit) {
        if (n != h * w)
            throw Error(keel::format("{}: input signal must be 2-D in bit mode", fn),
                        0, 0, fn, "", keel::format("numkit:{}:InputShape", fn));
        const keel::usize bps = bitsPerSymbolPow2(mTotal, fn);
        const bool rowVec = (h == 1u && w > 1u);
        const keel::usize nSyms = rowVec ? w : h;
        const keel::usize nCols = rowVec ? 1u : w;
        keel::Array<keel::f64> symsDbl(n, 0.0, scratch.allocator());
        if (n > 0u) keel::vmath::convert(idx.as_ref(), symsDbl.as_mut_ref());
        keel::Array<keel::f64> bitsDbl(n * bps, 0.0, scratch.allocator());
        const keel::MatRef<keel::f64> inMat(symsDbl.as_ref(), nSyms, nCols);
        const keel::MutMatRef<keel::f64> outMat(bitsDbl.as_mut_ref(), nSyms * bps, nCols);
        keel::discard(stem::comm::unpack_symbols_to_bits_2d(inMat, bps, outMat));
        const Dims outDims = rowVec ? Dims(1u, nSyms * bps) : Dims(nSyms * bps, nCols);
        return fromBuffer(outDims, bitsDbl.as_ref(), targetType, mr);
    }
    return fromBuffer(y.dims(), idx.as_ref(), targetType, mr);
}

} // namespace numkit::comm::detail
