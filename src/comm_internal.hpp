// Internal helpers shared by flattened `modules/comm/src/*.cpp` translation units.
#pragma once

#include <keel/array.h>
#include <keel/bits.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/error.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/vmath.h>
#include <stem/comm.h>

#include <numkit/sys/rng_context.hpp>
#include <numkit/value/slice_iter.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/arg_parser.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/value.hpp>

namespace numkit::comm::detail {

[[nodiscard]] inline keel::String toLowerAscii(keel::StringRef sv)
{
    keel::String s(sv);
    s.to_ascii_lower_in_place();
    return s;
}

[[nodiscard]] inline keel::Allocator *resolveAlloc(keel::Allocator *mr) noexcept
{
    return mr ? mr : keel::default_allocator();
}

[[nodiscard]] inline sys::RngContext &resolveRng(sys::RngContext *rng) noexcept
{
    static thread_local sys::RngContext kDefaultRng;
    return rng ? *rng : kDefaultRng;
}

[[nodiscard]] inline stem::comm::SymbolOrder parseSymbolOrder(keel::StringRef s) noexcept
{
    return s.equals_ignore_ascii_case("bin") ? stem::comm::SymbolOrder::Binary
                                             : stem::comm::SymbolOrder::Gray;
}

template <typename Payload, typename Fn>
void forEachNv(keel::ArrayRef<Value> args, keel::StringRef fnName, Payload &p, Fn &&fn)
{
    if (args.size() < 2u) return;
    argcheck::ArgParser parser(args, fnName, 1u);
    parser.forEachRawNvPair([&](keel::StringRef key, const Value &val) { fn(p, key, val); });
}

inline void addClone(BuiltinClass &cls, keel::StringRef clsName)
{
    keel::String cname = keel::String::from(clsName);
    cls.methods.put(keel::String::from("clone"),
                    [cname = keel::move(cname)](Value &self, keel::ArrayRef<Value>, keel::usize,
                                                keel::MutArrayRef<Value> outs, CallContext &ctx) {
                        auto *mr = ctx.engine ? ctx.engine->allocator() : keel::default_allocator();
                        if (const ObjectState *os = numkit::objects::stateConst(self))
                            outs[0] = numkit::objects::create(cname, os->deepCopy(mr), /*isHandle=*/true, mr);
                    });
}

inline void noopResetFn(Value &, keel::ArrayRef<Value>, keel::usize,
                        keel::MutArrayRef<Value> outs, CallContext &)
{
    if (!outs.empty()) outs[0] = Value();
}

[[nodiscard]] inline keel::i32 roundI32(keel::f64 v) noexcept
{
    return keel::as<keel::i32>(keel::round_i64(v));
}

[[nodiscard]] inline keel::usize nonNegInt(const Value &v, keel::i32 pos, keel::StringRef name, keel::StringRef fn)
{
    const keel::i32 iv = argcheck::expectedInteger(
        argcheck::expectedReal(v, pos, name, fn), pos, name, fn);
    if (iv < 0)
        throw Error(keel::format("{}: {} must be a non-negative integer", fn, name),
                    0, 0, fn, "", keel::format("numkit:{}:negArg", fn));
    return keel::as<keel::usize>(iv);
}

inline void throwIfErr(keel::Error err, keel::StringRef fn, keel::StringRef id, keel::StringRef msg)
{
    if (!err.is_ok()) throw Error(msg, 0, 0, fn, "", id);
}

[[nodiscard]] inline keel::Array<keel::i32> toInt32Scratch(const Value &x, keel::ArenaTemp &scratch)
{
    const keel::usize n = x.numel();
    keel::Array<keel::i32> out(scratch.allocator());
    out.resize_uninit(n);
    if (n > 0u) keel::vmath::convert(numkit::coerce::viewDouble(x, scratch), out.as_mut_ref());
    return out;
}

template <typename Fn>
[[nodiscard]] inline Value runRealCols(const Value &x, keel::Allocator *mr, Fn &&fn)
{
    const auto &d = x.dims();
    const keel::usize sliceLen = (d.rows() == 1u && d.cols() >= 1u) ? d.cols() : d.rows();
    return numkit::transformVecOrCols(
        x, sliceLen, mr,
        [&](keel::usize, keel::ArrayRef<keel::f64> in, keel::MutArrayRef<keel::f64> out,
            keel::Allocator *alloc) { fn(in, out, alloc); });
}

inline void checkCarrierFreqs(keel::f64 fc, keel::f64 fs, keel::StringRef fn,
                              keel::StringRef idFs, keel::StringRef idFc, keel::StringRef idNyq,
                              bool strictNyq = false)
{
    if (!(fs > 0.0)) throw Error(keel::format("{}: Fs must be positive", fn), 0, 0, fn, "", idFs);
    if (!(fc > 0.0)) throw Error(keel::format("{}: Fc must be positive", fn), 0, 0, fn, "", idFc);
    if (strictNyq ? (fs <= 2.0 * fc) : (fs < 2.0 * fc))
        throw Error(keel::format("{}: Fs must be {} 2*Fc", fn, strictNyq ? ">" : ">="), 0, 0, fn, "", idNyq);
}

inline bool callPlotExt(PluginContext *ctx, keel::StringRef name, keel::ArrayRef<Value> args,
                        keel::usize nargout, keel::MutArrayRef<Value> outs)
{
    if (!ctx) return false;
    const ExternalFunc *fn = ctx->findExternal(name, nullptr);
    if (!fn) return false;
    CallContext cctx{};
    cctx.engine = ctx;
    (*fn)(args, nargout, outs, cctx);
    return true;
}

void registerCommModClasses(PluginContext &ctx);
void registerCommFilterClasses(PluginContext &ctx);
void registerCommSyncClasses(PluginContext &ctx);

// M01 shared helpers (implemented in modulation_helpers.cpp)
enum class DemodOutKind : keel::u8 {
    Integer = 0,
    Bit = 1,
    Llr = 2,
    ApproxLlr = 3,
};

struct ModNvOpts {
    bool bitInput = false;
    bool unitAvgPower = false;
    bool hasOutType = false;
    ValueType outType = ValueType::COMPLEX;
};

struct DemodNvOpts {
    DemodOutKind outKind = DemodOutKind::Integer;
    bool unitAvgPower = false;
    keel::f64 noiseVar = 1.0;
    bool hasOutType = false;
    ValueType outType = ValueType::DOUBLE;
    bool outTypeFullPrec = false;
};

[[nodiscard]] stem::comm::SymbolOrder parseSymbolOrderStrict(keel::StringRef s, keel::StringRef fn);
[[nodiscard]] inline bool isSinglePrecision(const Value &v) noexcept
{
    return v.type() == ValueType::SINGLE || v.type() == ValueType::COMPLEX_SINGLE;
}
[[nodiscard]] Value castOutputDataType(const Value &v, ValueType target, keel::Allocator *mr);
[[nodiscard]] keel::usize bitsPerSymbolPow2(keel::usize mTotal, keel::StringRef fn);
void parseModNv(keel::ArrayRef<Value> nv, keel::StringRef fn, bool allowUap, bool allowOutDt, ModNvOpts &out);
void parseDemodNv(keel::ArrayRef<Value> nv, keel::StringRef fn, bool allowUap, DemodNvOpts &out);
[[nodiscard]] Value packBits2D(const Value &bits, keel::usize bps, keel::StringRef fn, keel::Allocator *mr);
[[nodiscard]] Value demodConstellation(const Value &y, keel::ArrayRef<keel::c64> constellation,
                                       const DemodNvOpts &opts, keel::StringRef fn, keel::Allocator *mr);

} // namespace numkit::comm::detail
