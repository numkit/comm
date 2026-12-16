// comm.RaisedCosineTransmitFilter, comm.RaisedCosineReceiveFilter, and comm.AWGNChannel System Objects.

#include "comm_internal.hpp"
#include <numkit/comm.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::comm {

namespace {

// ── RaisedCosineTransmitFilter & RaisedCosineReceiveFilter ──────────────────
struct RaisedCosinePayload final : public NativePayload {
    bool isRx = false;
    bool sqrtShape = true;
    keel::f64 rolloff = 0.25;
    keel::i32 span = 10;
    keel::i32 sps = 8;
    keel::i32 decimation = 1;
    keel::i32 decimationOffset = 0;
    keel::f64 gain = 1.0;
    keel::Array<keel::f64> taps;
    keel::Array<keel::c64> delayState;
    keel::usize delayCols = 0u;

    explicit RaisedCosinePayload(keel::Allocator *mr = nullptr) : taps(mr), delayState(mr) {}

    void ensureTaps(keel::Allocator *mr)
    {
        if (!taps.empty()) return;
        auto res = stem::comm::rcos_filter_taps(rolloff, span, sps, sqrtShape, gain, detail::resolveAlloc(mr));
        if (res.is_ok()) taps = keel::move(*res);
    }

    keel::Arc<NativePayload> clone(keel::Allocator *alloc = nullptr) const override
    {
        auto *a = detail::resolveAlloc(alloc);
        auto p = keel::make_arc_in<RaisedCosinePayload>(a, a);
        p->isRx = isRx; p->sqrtShape = sqrtShape; p->rolloff = rolloff; p->span = span;
        p->sps = sps; p->decimation = decimation; p->decimationOffset = decimationOffset; p->gain = gain;
        p->taps = taps.clone(a); p->delayState = delayState.clone(a); p->delayCols = delayCols;
        return p;
    }
};

void rcosApplyKV(RaisedCosinePayload &p, keel::StringRef k, const Value &val)
{
    if (k.equals_ignore_ascii_case("Shape")) p.sqrtShape = !val.toString().equals_ignore_ascii_case("Normal");
    else if (k.equals_ignore_ascii_case("RolloffFactor")) p.rolloff = val.toScalar();
    else if (k.equals_ignore_ascii_case("FilterSpanInSymbols")) p.span = keel::max(1, detail::roundI32(val.toScalar()));
    else if (k.equals_ignore_ascii_case("OutputSamplesPerSymbol") || k.equals_ignore_ascii_case("InputSamplesPerSymbol"))
        p.sps = keel::max(1, detail::roundI32(val.toScalar()));
    else if (k.equals_ignore_ascii_case("DecimationFactor")) p.decimation = keel::max(1, detail::roundI32(val.toScalar()));
    else if (k.equals_ignore_ascii_case("DecimationOffset")) p.decimationOffset = keel::max(0, detail::roundI32(val.toScalar()));
    else if (k.equals_ignore_ascii_case("Gain")) p.gain = val.toScalar();
    p.taps.clear();
    p.delayState.clear();
    p.delayCols = 0u;
}

void rcosStepImpl(Value &self, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1u, 1u, "comm.RaisedCosineFilter.step");
    auto *mr = ctx.engine ? ctx.engine->allocator() : keel::default_allocator();
    auto &p = *static_cast<RaisedCosinePayload *>(objects::stateMut(self)->native.get());
    p.ensureTaps(mr);
    const Value &x = args[0];
    const keel::usize nr = x.dims().rows(), nc = x.dims().cols();
    const keel::usize histLen = !p.taps.empty() ? (p.taps.size() - 1u) : 0u;
    if (p.delayCols != nc || p.delayState.size() != histLen * nc) {
        p.delayState.assign(histLen * nc, keel::c64(0.0, 0.0));
        p.delayCols = nc;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewComplex(x, scratch);
    const keel::usize outRows = p.isRx ? (nr / keel::as<keel::usize>(keel::max(1, p.decimation)))
                                       : (nr * keel::as<keel::usize>(keel::max(1, p.sps)));
    const keel::usize nOut = outRows * nc;
    keel::Array<keel::c64> outCx(nOut, keel::c64(0.0, 0.0), scratch.allocator());
    if (nOut > 0u) {
        keel::MutMatRef<keel::c64> del(p.delayState.as_mut_ref(), histLen, nc);
        keel::MutMatRef<keel::c64> outMat(outCx.as_mut_ref(), outRows, nc);
        if (p.isRx) {
            keel::discard(stem::comm::rcos_rx_step(keel::MatRef<keel::c64>(xv, nr, nc), p.taps.as_ref(),
                                           keel::as<keel::usize>(keel::max(1, p.decimation)),
                                           keel::as<keel::usize>(keel::max(0, p.decimationOffset)), del, outMat));
        } else {
            keel::discard(stem::comm::rcos_tx_step(keel::MatRef<keel::c64>(xv, nr, nc), p.taps.as_ref(),
                                           keel::as<keel::usize>(keel::max(1, p.sps)), del, outMat));
        }
    }
    if (x.isComplex()) {
        outs[0] = fromBuffer(Dims{outRows, nc}, outCx.as_ref(), ValueType::COMPLEX, mr);
        return;
    }
    Value y = Value::matrix(outRows, nc, ValueType::DOUBLE, mr);
    if (nOut > 0u) keel::vmath::real(outCx.as_ref(), keel::MutArrayRef<keel::f64>(y.dataMut<keel::f64>(), nOut));
    outs[0] = keel::move(y);
}

BuiltinClass makeRaisedCosineClass(keel::StringRef clsName, bool isRx)
{
    BuiltinClass cls;
    cls.name = keel::String::from(clsName);
    cls.isHandle = true;
    cls.construct = [isRx](keel::ArrayRef<Value> args, CallContext &ctx) {
        auto *mr = ctx.engine ? ctx.engine->allocator() : keel::default_allocator();
        return isRx ? raisedCosineReceiveFilter(args, mr) : raisedCosineTransmitFilter(args, mr);
    };
    cls.subsref = &rcosStepImpl;
    cls.methods.put(keel::String::from("step"), &rcosStepImpl);
    auto resetFn = [](Value &self, keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value> outs, CallContext &) {
        auto &p = *static_cast<RaisedCosinePayload *>(objects::stateMut(self)->native.get());
        p.delayState.clear();
        p.delayCols = 0u;
        if (!outs.empty()) outs[0] = Value();
    };
    cls.methods.put(keel::String::from("reset"), resetFn);
    cls.methods.put(keel::String::from("release"), resetFn);
    cls.methods.put(keel::String::from("coeffs"), [](Value &self, keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx) {
        auto *mr = ctx.engine ? ctx.engine->allocator() : keel::default_allocator();
        auto &p = *static_cast<RaisedCosinePayload *>(objects::stateMut(self)->native.get());
        p.ensureTaps(mr);
        Value s = structs::create(mr);
        structs::setFieldAll(s, "Numerator", numkit::fromVectorDouble(p.taps.as_ref(), true, mr));
        outs[0] = keel::move(s);
    });
    cls.propGet = [](const Value &self, keel::StringRef name, Value &out, CallContext &ctx) -> bool {
        auto *mr = ctx.engine ? ctx.engine->allocator() : keel::default_allocator();
        const auto &p = *static_cast<const RaisedCosinePayload *>(objects::stateConst(self)->native.get());
        if (name.equals_ignore_ascii_case("Shape")) { out = Value::fromString(p.sqrtShape ? "Square root" : "Normal", mr); return true; }
        if (name.equals_ignore_ascii_case("RolloffFactor")) { out = Value::scalar(p.rolloff, mr); return true; }
        if (name.equals_ignore_ascii_case("FilterSpanInSymbols")) { out = Value::scalar(keel::as<keel::f64>(p.span), mr); return true; }
        if (name.equals_ignore_ascii_case("OutputSamplesPerSymbol") || name.equals_ignore_ascii_case("InputSamplesPerSymbol")) { out = Value::scalar(keel::as<keel::f64>(p.sps), mr); return true; }
        if (name.equals_ignore_ascii_case("DecimationFactor")) { out = Value::scalar(keel::as<keel::f64>(p.decimation), mr); return true; }
        if (name.equals_ignore_ascii_case("DecimationOffset")) { out = Value::scalar(keel::as<keel::f64>(p.decimationOffset), mr); return true; }
        if (name.equals_ignore_ascii_case("Gain")) { out = Value::scalar(p.gain, mr); return true; }
        return false;
    };
    detail::addClone(cls, clsName);
    return cls;
}

// ── comm.AWGNChannel ────────────────────────────────────────────────────
struct AwgnChannelPayload final : public NativePayload {
    keel::String noiseMethod;
    keel::f64 ebNo = 10.0, esNo = 10.0, snr = 10.0, variance = 1.0;
    keel::f64 bitsPerSymbol = 1.0, signalPower = 1.0, samplesPerSymbol = 1.0;

    AwgnChannelPayload() : noiseMethod(keel::String::from("Signal to noise ratio (Eb/No)")) {}

    keel::Arc<NativePayload> clone(keel::Allocator *alloc = nullptr) const override
    {
        auto p = keel::make_arc_in<AwgnChannelPayload>(detail::resolveAlloc(alloc));
        p->noiseMethod = noiseMethod.clone();
        p->ebNo = ebNo; p->esNo = esNo; p->snr = snr; p->variance = variance;
        p->bitsPerSymbol = bitsPerSymbol; p->signalPower = signalPower; p->samplesPerSymbol = samplesPerSymbol;
        return p;
    }
};

void awgnChanApplyKV(AwgnChannelPayload &p, keel::StringRef k, const Value &val)
{
    if (k.equals_ignore_ascii_case("NoiseMethod")) p.noiseMethod = val.toString();
    else if (k.equals_ignore_ascii_case("EbNo")) p.ebNo = val.toScalar();
    else if (k.equals_ignore_ascii_case("EsNo")) p.esNo = val.toScalar();
    else if (k.equals_ignore_ascii_case("SNR")) p.snr = val.toScalar();
    else if (k.equals_ignore_ascii_case("Variance")) p.variance = val.toScalar();
    else if (k.equals_ignore_ascii_case("BitsPerSymbol")) p.bitsPerSymbol = val.toScalar();
    else if (k.equals_ignore_ascii_case("SignalPower")) p.signalPower = val.toScalar();
    else if (k.equals_ignore_ascii_case("SamplesPerSymbol")) p.samplesPerSymbol = val.toScalar();
}

void awgnChanStepImpl(Value &self, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1u, 2u, "comm.AWGNChannel.step");
    auto *mr = ctx.engine ? ctx.engine->allocator() : keel::default_allocator();
    const auto &p = *static_cast<const AwgnChannelPayload *>(objects::stateConst(self)->native.get());
    const Value &x = args[0];
    keel::f64 noiseVar = p.variance;
    if (p.noiseMethod.equals_ignore_ascii_case("Signal to noise ratio (SNR)"))
        noiseVar = p.signalPower / keel::pow(10.0, p.snr / 10.0);
    else if (p.noiseMethod.equals_ignore_ascii_case("Signal to noise ratio (Es/No)"))
        noiseVar = (p.signalPower * p.samplesPerSymbol) / keel::pow(10.0, p.esNo / 10.0);
    else if (p.noiseMethod.equals_ignore_ascii_case("Signal to noise ratio (Eb/No)"))
        noiseVar = (p.signalPower * p.samplesPerSymbol) / (p.bitsPerSymbol * keel::pow(10.0, p.ebNo / 10.0));

    auto &rng = ctx.engine ? ctx.engine->rng() : detail::resolveRng(nullptr);
    const keel::usize nr = x.dims().rows(), nc = x.dims().cols(), n = x.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (x.isComplex()) {
        Value y = Value::matrix(nr, nc, ValueType::COMPLEX, mr);
        keel::MutArrayRef<keel::c64> od(y.dataMut<keel::c64>(), n);
        rng.fillComplexNormal(od, keel::sqrt(0.5 * noiseVar));
        keel::vmath::add(coerce::viewComplex(x, scratch), keel::ArrayRef<keel::c64>(od.data(), n), od);
        outs[0] = keel::move(y);
        return;
    }
    Value y = Value::matrix(nr, nc, ValueType::DOUBLE, mr);
    keel::MutArrayRef<keel::f64> od(y.dataMut<keel::f64>(), n);
    rng.fillNormal(od, keel::sqrt(noiseVar));
    keel::vmath::add(coerce::viewDouble(x, scratch), keel::ArrayRef<keel::f64>(od.data(), n), od);
    outs[0] = keel::move(y);
}

BuiltinClass makeAwgnChannelClass()
{
    BuiltinClass cls;
    cls.name = keel::String::from("comm.AWGNChannel");
    cls.isHandle = true;
    cls.construct = [](keel::ArrayRef<Value> args, CallContext &ctx) {
        return awgnChannel(args, ctx.engine ? ctx.engine->allocator() : keel::default_allocator());
    };
    cls.subsref = &awgnChanStepImpl;
    cls.methods.put(keel::String::from("step"), &awgnChanStepImpl);
    cls.methods.put(keel::String::from("reset"), &detail::noopResetFn);
    cls.methods.put(keel::String::from("release"), &detail::noopResetFn);
    detail::addClone(cls, "comm.AWGNChannel");
    return cls;
}

} // namespace

Value raisedCosineTransmitFilter(keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    auto *a = detail::resolveAlloc(mr);
    auto payload = keel::make_arc_in<RaisedCosinePayload>(a, a);
    payload->isRx = false;
    detail::forEachNv(opts, "comm.RaisedCosineTransmitFilter", *payload, rcosApplyKV);
    auto st = keel::make_arc_in<ObjectState>(a, a);
    st->native = keel::move(payload);
    return objects::create("comm.RaisedCosineTransmitFilter", keel::move(st), /*isHandle=*/true, a);
}

Value raisedCosineReceiveFilter(keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    auto *a = detail::resolveAlloc(mr);
    auto payload = keel::make_arc_in<RaisedCosinePayload>(a, a);
    payload->isRx = true;
    detail::forEachNv(opts, "comm.RaisedCosineReceiveFilter", *payload, rcosApplyKV);
    auto st = keel::make_arc_in<ObjectState>(a, a);
    st->native = keel::move(payload);
    return objects::create("comm.RaisedCosineReceiveFilter", keel::move(st), /*isHandle=*/true, a);
}

Value awgnChannel(keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    auto *a = detail::resolveAlloc(mr);
    auto payload = keel::make_arc_in<AwgnChannelPayload>(a);
    detail::forEachNv(opts, "comm.AWGNChannel", *payload, awgnChanApplyKV);
    auto st = keel::make_arc_in<ObjectState>(a, a);
    st->native = keel::move(payload);
    return objects::create("comm.AWGNChannel", keel::move(st), /*isHandle=*/true, a);
}

namespace detail {

void registerCommFilterClasses(PluginContext &ctx)
{
    ctx.registerClass(makeRaisedCosineClass("comm.RaisedCosineTransmitFilter", false));
    ctx.registerClass(makeRaisedCosineClass("comm.RaisedCosineReceiveFilter", true));
    ctx.registerClass(makeAwgnChannelClass());
}

} // namespace detail

} // namespace numkit::comm
