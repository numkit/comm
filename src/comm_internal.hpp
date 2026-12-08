// Internal helpers shared by flattened `modules/comm/src/*.cpp` translation units.
#pragma once

#include <keel/array.h>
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

#include <numkit/ops/rng_context.hpp>
#include <numkit/ops/slice_iter.hpp>
#include <numkit/ops/value_factory.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/arg_parser.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::comm::detail {

inline constexpr keel::f64 kPi = 3.14159265358979323846;

[[nodiscard]] inline bool isText(const Value &v) noexcept
{
    return v.isChar() || v.isString();
}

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

[[nodiscard]] inline ops::RngContext &resolveRng(ops::RngContext *rng) noexcept
{
    static thread_local ops::RngContext kDefaultRng;
    return rng ? *rng : kDefaultRng;
}

[[nodiscard]] inline stem::comm::SymbolOrder parseSymbolOrder(keel::StringRef s) noexcept
{
    return s.equals_ignore_ascii_case("bin") ? stem::comm::SymbolOrder::Binary
                                             : stem::comm::SymbolOrder::Gray;
}

[[nodiscard]] inline Value allocComplexLike(keel::Allocator *mr, const Value &x)
{
    const auto &d = x.dims();
    if (x.isScalar()) return Value::matrix(1, 1, ValueType::COMPLEX, mr);
    if (d.is3D()) return Value::matrix3d(d.rows(), d.cols(), d.pages(), ValueType::COMPLEX, mr);
    return Value::matrix(d.rows(), d.cols(), ValueType::COMPLEX, mr);
}

[[nodiscard]] inline Value allocDoubleLike(keel::Allocator *mr, const Value &x)
{
    const auto &d = x.dims();
    if (x.isScalar()) return Value::scalar(0.0, mr);
    if (d.is3D()) return Value::matrix3d(d.rows(), d.cols(), d.pages(), ValueType::DOUBLE, mr);
    return Value::matrix(d.rows(), d.cols(), ValueType::DOUBLE, mr);
}

[[nodiscard]] inline keel::i32 roundI32(keel::f64 v) noexcept
{
    return keel::as<keel::i32>(keel::round_i64(v));
}

inline void throwIfErr(keel::Error err, const char *fn, const char *id, const char *msg)
{
    if (!err.is_ok()) throw Error(msg, 0, 0, fn, "", id);
}

[[nodiscard]] inline keel::Array<keel::i32> toInt32Scratch(const Value &x, keel::ArenaTemp &scratch)
{
    const keel::usize n = x.numel();
    keel::Array<keel::i32> out(n, 0, scratch.allocator());
    if (n > 0u) keel::vmath::convert(x.viewDouble(scratch), out.as_mut_ref());
    return out;
}

template <typename Fn>
[[nodiscard]] inline Value runRealCols(const Value &x, keel::Allocator *mr, Fn &&fn)
{
    const auto &d = x.dims();
    const keel::usize sliceLen = (d.rows() == 1u && d.cols() >= 1u) ? d.cols() : d.rows();
    return ops::transformVecOrCols(
        x, sliceLen, mr,
        [&](keel::usize, keel::ArrayRef<keel::f64> in, keel::MutArrayRef<keel::f64> out,
            keel::Allocator *alloc) { fn(in, out, alloc); });
}

inline void checkCarrierFreqs(keel::f64 fc, keel::f64 fs, const char *fn,
                              const char *idFs, const char *idFc, const char *idNyq,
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

} // namespace numkit::comm::detail
