// comm.BarkerCode, comm.DBPSK*, and comm.QPSK* System Objects.

#include "comm_internal.hpp"
#include <numkit/comm.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::comm {

namespace {

// ── 1. comm.BarkerCode ──────────────────────────────────────────────────
struct BarkerPayload final : public NativePayload {
    keel::i32 length = 7;
    keel::i32 samplesPerFrame = 7;
    keel::String outputDataType;
    keel::usize cursor = 0u;

    BarkerPayload() : outputDataType(keel::String::from("double")) {}

    keel::Arc<NativePayload> clone(keel::Allocator *alloc = nullptr) const override
    {
        auto p = keel::make_arc_in<BarkerPayload>(detail::resolveAlloc(alloc));
        p->length = length; p->samplesPerFrame = samplesPerFrame;
        p->outputDataType = outputDataType.clone(); p->cursor = cursor;
        return p;
    }
};

void barkerValidateLen(keel::i32 len)
{
    if (stem::comm::barker_seq(len).empty())
        throw Error("comm.BarkerCode: Length must be one of 1, 2, 3, 4, 5, 7, 11, or 13.",
                    0, 0, "comm.BarkerCode", "", "numkit:comm:InvalidBarkerLength");
}

void barkerApplyKV(BarkerPayload &p, keel::StringRef k, const Value &val)
{
    if (k.equals_ignore_ascii_case("Length")) {
        p.length = detail::roundI32(val.toScalar());
        barkerValidateLen(p.length);
        p.cursor = 0u;
    } else if (k.equals_ignore_ascii_case("SamplesPerFrame")) {
        p.samplesPerFrame = keel::max(1, detail::roundI32(val.toScalar()));
    } else if (k.equals_ignore_ascii_case("OutputDataType")) {
        p.outputDataType = val.toString();
    }
}

void barkerStepImpl(Value &self, keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    auto *mr = ctx.engine ? ctx.engine->allocator() : keel::default_allocator();
    auto &p = *static_cast<BarkerPayload *>(objects::stateMut(self)->native.get());
    barkerValidateLen(p.length);
    const keel::usize n = keel::as<keel::usize>(keel::max(1, p.samplesPerFrame));
    Value y = Value::matrix(n, 1, ValueType::DOUBLE, mr);
    keel::discard(stem::comm::barker_step(p.length, p.cursor, {y.dataMut<keel::f64>(), n}));
    outs[0] = keel::move(y);
}

BuiltinClass makeBarkerClass()
{
    BuiltinClass cls;
    cls.name = keel::String::from("comm.BarkerCode");
    cls.isHandle = true;
    cls.construct = [](keel::ArrayRef<Value> args, CallContext &ctx) {
        return barkerCode(args, ctx.engine ? ctx.engine->allocator() : keel::default_allocator());
    };
    cls.subsref = &barkerStepImpl;
    cls.methods.put(keel::String::from("step"), &barkerStepImpl);
    auto resetFn = [](Value &self, keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value> outs, CallContext &) {
        if (ObjectState *os = objects::stateMut(self); os && os->native)
            static_cast<BarkerPayload *>(os->native.get())->cursor = 0u;
        if (!outs.empty()) outs[0] = Value();
    };
    cls.methods.put(keel::String::from("reset"), resetFn);
    cls.methods.put(keel::String::from("release"), resetFn);
    cls.propGet = [](const Value &self, keel::StringRef name, Value &out, CallContext &ctx) -> bool {
        auto *mr = ctx.engine ? ctx.engine->allocator() : keel::default_allocator();
        const auto &p = *static_cast<const BarkerPayload *>(objects::stateConst(self)->native.get());
        if (name.equals_ignore_ascii_case("Length")) { out = Value::scalar(keel::as<keel::f64>(p.length), mr); return true; }
        if (name.equals_ignore_ascii_case("SamplesPerFrame")) { out = Value::scalar(keel::as<keel::f64>(p.samplesPerFrame), mr); return true; }
        if (name.equals_ignore_ascii_case("OutputDataType")) { out = Value::fromString(p.outputDataType, mr); return true; }
        return false;
    };
    cls.propSet = [](Value &self, keel::StringRef name, const Value &val, CallContext &) -> bool {
        auto &p = *static_cast<BarkerPayload *>(objects::stateMut(self)->native.get());
        if (name.equals_ignore_ascii_case("Length") || name.equals_ignore_ascii_case("SamplesPerFrame") ||
            name.equals_ignore_ascii_case("OutputDataType")) {
            barkerApplyKV(p, name, val);
            return true;
        }
        return false;
    };
    detail::addClone(cls, "comm.BarkerCode");
    return cls;
}

// ── 2. comm.DBPSKModulator & comm.DBPSKDemodulator ──────────────────────
struct DbpskPayload final : public NativePayload {
    keel::f64 phaseRotation = 0.0;
    bool bitIO = false, isDemod = false;
    keel::f64 prevPhase = 0.0;
    keel::c64 prevSym{1.0, 0.0};

    keel::Arc<NativePayload> clone(keel::Allocator *alloc = nullptr) const override
    {
        auto p = keel::make_arc_in<DbpskPayload>(detail::resolveAlloc(alloc));
        p->phaseRotation = phaseRotation; p->bitIO = bitIO; p->isDemod = isDemod;
        p->prevPhase = prevPhase; p->prevSym = prevSym;
        return p;
    }
};

void dbpskApplyKV(DbpskPayload &p, keel::StringRef k, const Value &val)
{
    if (k.equals_ignore_ascii_case("PhaseRotation")) p.phaseRotation = val.toScalar();
    else if (k.equals_ignore_ascii_case("BitInput") || k.equals_ignore_ascii_case("BitOutput")) p.bitIO = val.toBool();
}

void dbpskStepImpl(Value &self, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1u, 1u, "comm.DBPSK.step");
    auto *mr = ctx.engine ? ctx.engine->allocator() : keel::default_allocator();
    auto &p = *static_cast<DbpskPayload *>(objects::stateMut(self)->native.get());
    const Value &x = args[0];
    const keel::usize nr = x.dims().rows(), nc = x.dims().cols();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (!p.isDemod) {
        Value y = Value::matrix(nr, nc, ValueType::COMPLEX, mr);
        if (nr * nc > 0u) {
            keel::discard(stem::comm::dbpsk_mod_step(
                keel::MatRef<keel::f64>(coerce::viewDouble(x, scratch), nr, nc), p.phaseRotation, p.prevPhase,
                keel::MutMatRef<keel::c64>({y.dataMut<keel::c64>(), nr * nc}, nr, nc)));
        }
        outs[0] = keel::move(y);
        return;
    }
    Value y = Value::matrix(nr, nc, ValueType::DOUBLE, mr);
    if (nr * nc > 0u) {
        keel::discard(stem::comm::dbpsk_demod_step(
            keel::MatRef<keel::c64>(coerce::viewComplex(x, scratch), nr, nc), p.phaseRotation, p.prevSym,
            keel::MutMatRef<keel::f64>({y.dataMut<keel::f64>(), nr * nc}, nr, nc)));
    }
    outs[0] = keel::move(y);
}

BuiltinClass makeDbpskClass(keel::StringRef clsName, bool isDemod)
{
    BuiltinClass cls;
    cls.name = keel::String::from(clsName);
    cls.isHandle = true;
    cls.construct = [isDemod](keel::ArrayRef<Value> args, CallContext &ctx) {
        auto *mr = ctx.engine ? ctx.engine->allocator() : keel::default_allocator();
        return isDemod ? dbpskDemodulator(args, mr) : dbpskModulator(args, mr);
    };
    cls.subsref = &dbpskStepImpl;
    cls.methods.put(keel::String::from("step"), &dbpskStepImpl);
    auto resetFn = [](Value &self, keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value> outs, CallContext &) {
        auto &p = *static_cast<DbpskPayload *>(objects::stateMut(self)->native.get());
        p.prevPhase = 0.0; p.prevSym = keel::c64(1.0, 0.0);
        if (!outs.empty()) outs[0] = Value();
    };
    cls.methods.put(keel::String::from("reset"), resetFn);
    cls.methods.put(keel::String::from("release"), resetFn);
    cls.propGet = [](const Value &self, keel::StringRef name, Value &out, CallContext &ctx) -> bool {
        auto *mr = ctx.engine ? ctx.engine->allocator() : keel::default_allocator();
        const auto &p = *static_cast<const DbpskPayload *>(objects::stateConst(self)->native.get());
        if (name.equals_ignore_ascii_case("PhaseRotation")) { out = Value::scalar(p.phaseRotation, mr); return true; }
        if (name.equals_ignore_ascii_case("BitInput") || name.equals_ignore_ascii_case("BitOutput")) { out = Value::logicalScalar(p.bitIO, mr); return true; }
        return false;
    };
    cls.propSet = [](Value &self, keel::StringRef name, const Value &val, CallContext &) -> bool {
        auto &p = *static_cast<DbpskPayload *>(objects::stateMut(self)->native.get());
        if (name.equals_ignore_ascii_case("PhaseRotation") || name.equals_ignore_ascii_case("BitInput") ||
            name.equals_ignore_ascii_case("BitOutput")) {
            dbpskApplyKV(p, name, val);
            return true;
        }
        return false;
    };
    detail::addClone(cls, clsName);
    return cls;
}

// ── 3. comm.QPSKModulator & comm.QPSKDemodulator ────────────────────────
struct QpskPayload final : public NativePayload {
    keel::f64 phaseOffset = keel::kPi / 4.0;
    bool bitIO = false, gray = true, isDemod = false;

    keel::Arc<NativePayload> clone(keel::Allocator *alloc = nullptr) const override
    {
        auto p = keel::make_arc_in<QpskPayload>(detail::resolveAlloc(alloc));
        p->phaseOffset = phaseOffset; p->bitIO = bitIO; p->gray = gray; p->isDemod = isDemod;
        return p;
    }
};

void qpskApplyKV(QpskPayload &p, keel::StringRef k, const Value &val)
{
    if (k.equals_ignore_ascii_case("PhaseOffset")) p.phaseOffset = val.toScalar();
    else if (k.equals_ignore_ascii_case("BitInput") || k.equals_ignore_ascii_case("BitOutput")) p.bitIO = val.toBool();
    else if (k.equals_ignore_ascii_case("SymbolMapping")) p.gray = !val.toString().equals_ignore_ascii_case("Binary");
}

void qpskStepImpl(Value &self, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1u, 1u, "comm.QPSK.step");
    auto *mr = ctx.engine ? ctx.engine->allocator() : keel::default_allocator();
    const auto &p = *static_cast<const QpskPayload *>(objects::stateConst(self)->native.get());
    const Value &x = args[0];
    const keel::usize nr = x.dims().rows(), nc = x.dims().cols();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (!p.isDemod) {
        if (p.bitIO && (nr % 2u) != 0u)
            throw Error("comm.QPSKModulator: BitInput requires an even number of rows.", 0, 0, "step", "", "numkit:comm:QpskBitLength");
        const keel::usize outRows = p.bitIO ? (nr / 2u) : nr;
        Value y = Value::matrix(outRows, nc, ValueType::COMPLEX, mr);
        if (outRows * nc > 0u) {
            keel::discard(stem::comm::qpsk_mod_step(
                keel::MatRef<keel::f64>(coerce::viewDouble(x, scratch), nr, nc), p.phaseOffset, p.bitIO, p.gray,
                keel::MutMatRef<keel::c64>({y.dataMut<keel::c64>(), outRows * nc}, outRows, nc)));
        }
        outs[0] = keel::move(y);
        return;
    }
    const keel::usize outRows = p.bitIO ? (nr * 2u) : nr;
    Value y = Value::matrix(outRows, nc, ValueType::DOUBLE, mr);
    if (outRows * nc > 0u) {
        keel::discard(stem::comm::qpsk_demod_step(
            keel::MatRef<keel::c64>(coerce::viewComplex(x, scratch), nr, nc), p.phaseOffset, p.bitIO, p.gray,
            keel::MutMatRef<keel::f64>({y.dataMut<keel::f64>(), outRows * nc}, outRows, nc)));
    }
    outs[0] = keel::move(y);
}

BuiltinClass makeQpskClass(keel::StringRef clsName, bool isDemod)
{
    BuiltinClass cls;
    cls.name = keel::String::from(clsName);
    cls.isHandle = true;
    cls.construct = [isDemod](keel::ArrayRef<Value> args, CallContext &ctx) {
        auto *mr = ctx.engine ? ctx.engine->allocator() : keel::default_allocator();
        return isDemod ? qpskDemodulator(args, mr) : qpskModulator(args, mr);
    };
    cls.subsref = &qpskStepImpl;
    cls.methods.put(keel::String::from("step"), &qpskStepImpl);
    cls.methods.put(keel::String::from("reset"), &detail::noopResetFn);
    cls.methods.put(keel::String::from("release"), &detail::noopResetFn);
    cls.propGet = [](const Value &self, keel::StringRef name, Value &out, CallContext &ctx) -> bool {
        auto *mr = ctx.engine ? ctx.engine->allocator() : keel::default_allocator();
        const auto &p = *static_cast<const QpskPayload *>(objects::stateConst(self)->native.get());
        if (name.equals_ignore_ascii_case("PhaseOffset")) { out = Value::scalar(p.phaseOffset, mr); return true; }
        if (name.equals_ignore_ascii_case("BitInput") || name.equals_ignore_ascii_case("BitOutput")) { out = Value::logicalScalar(p.bitIO, mr); return true; }
        if (name.equals_ignore_ascii_case("SymbolMapping")) { out = Value::fromString(p.gray ? "Gray" : "Binary", mr); return true; }
        return false;
    };
    cls.propSet = [](Value &self, keel::StringRef name, const Value &val, CallContext &) -> bool {
        auto &p = *static_cast<QpskPayload *>(objects::stateMut(self)->native.get());
        if (name.equals_ignore_ascii_case("PhaseOffset") || name.equals_ignore_ascii_case("BitInput") ||
            name.equals_ignore_ascii_case("BitOutput") || name.equals_ignore_ascii_case("SymbolMapping")) {
            qpskApplyKV(p, name, val);
            return true;
        }
        return false;
    };
    detail::addClone(cls, clsName);
    return cls;
}

} // namespace

Value barkerCode(keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    auto *a = detail::resolveAlloc(mr);
    auto payload = keel::make_arc_in<BarkerPayload>(a);
    detail::forEachNv(opts, "comm.BarkerCode", *payload, barkerApplyKV);
    auto st = keel::make_arc_in<ObjectState>(a, a);
    st->native = keel::move(payload);
    return objects::create("comm.BarkerCode", keel::move(st), /*isHandle=*/true, a);
}

Value dbpskModulator(keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    auto *a = detail::resolveAlloc(mr);
    auto payload = keel::make_arc_in<DbpskPayload>(a);
    payload->isDemod = false;
    if (opts.size() == 1u && opts[0].isScalar()) payload->phaseRotation = opts[0].toScalar();
    else detail::forEachNv(opts, "comm.DBPSKModulator", *payload, dbpskApplyKV);
    auto st = keel::make_arc_in<ObjectState>(a, a);
    st->native = keel::move(payload);
    return objects::create("comm.DBPSKModulator", keel::move(st), /*isHandle=*/true, a);
}

Value dbpskDemodulator(keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    auto *a = detail::resolveAlloc(mr);
    auto payload = keel::make_arc_in<DbpskPayload>(a);
    payload->isDemod = true;
    if (opts.size() == 1u && opts[0].isScalar()) payload->phaseRotation = opts[0].toScalar();
    else detail::forEachNv(opts, "comm.DBPSKDemodulator", *payload, dbpskApplyKV);
    auto st = keel::make_arc_in<ObjectState>(a, a);
    st->native = keel::move(payload);
    return objects::create("comm.DBPSKDemodulator", keel::move(st), /*isHandle=*/true, a);
}

Value qpskModulator(keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    auto *a = detail::resolveAlloc(mr);
    auto payload = keel::make_arc_in<QpskPayload>(a);
    payload->isDemod = false;
    detail::forEachNv(opts, "comm.QPSKModulator", *payload, qpskApplyKV);
    auto st = keel::make_arc_in<ObjectState>(a, a);
    st->native = keel::move(payload);
    return objects::create("comm.QPSKModulator", keel::move(st), /*isHandle=*/true, a);
}

Value qpskDemodulator(keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    auto *a = detail::resolveAlloc(mr);
    auto payload = keel::make_arc_in<QpskPayload>(a);
    payload->isDemod = true;
    detail::forEachNv(opts, "comm.QPSKDemodulator", *payload, qpskApplyKV);
    auto st = keel::make_arc_in<ObjectState>(a, a);
    st->native = keel::move(payload);
    return objects::create("comm.QPSKDemodulator", keel::move(st), /*isHandle=*/true, a);
}

namespace detail {

void registerCommModClasses(PluginContext &ctx)
{
    ctx.registerClass(makeBarkerClass());
    ctx.registerClass(makeDbpskClass("comm.DBPSKModulator", false));
    ctx.registerClass(makeDbpskClass("comm.DBPSKDemodulator", true));
    ctx.registerClass(makeQpskClass("comm.QPSKModulator", false));
    ctx.registerClass(makeQpskClass("comm.QPSKDemodulator", true));
}

} // namespace detail

} // namespace numkit::comm
