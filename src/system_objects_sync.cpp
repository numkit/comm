// comm.CRCGenerator, CRCDetector, OFDM, ConstellationDiagram, and SymbolSynchronizer System Objects.

#include "comm_internal.hpp"
#include <numkit/comm.hpp>
#include <numkit/value/object.hpp>

namespace numkit::comm {

namespace {

template <typename Payload, typename Fn>
void forEachNv(keel::ArrayRef<Value> args, const char *fnName, Payload &p, Fn &&fn)
{
    if (args.size() < 2u) return;
    argcheck::ArgParser parser(args, fnName, 1u);
    parser.forEachRawNvPair([&](keel::StringRef key, const Value &val) { fn(p, key, val); });
}

void addClone(BuiltinClass &cls, const char *clsName)
{
    keel::String cname = keel::String::from(clsName);
    cls.methods.put(keel::String::from("clone"),
                    [cname = keel::move(cname)](Value &self, keel::ArrayRef<Value>, keel::usize,
                                                keel::MutArrayRef<Value> outs, CallContext &ctx) {
                        auto *mr = ctx.engine ? ctx.engine->allocator() : keel::default_allocator();
                        if (const ObjectState *os = self.objectStateConst())
                            outs[0] = Value::object(cname, os->deepCopy(mr), mr);
                    });
}

void noopResetFn(Value &, keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value> outs, CallContext &)
{
    if (!outs.empty()) outs[0] = Value();
}

// ── 6. comm.CRCGenerator & comm.CRCDetector ─────────────────────────────
struct CrcPayload final : public NativePayload {
    bool isDetector = false;
    keel::Array<keel::u8> poly;
    keel::i32 checksumsPerFrame = 1;

    explicit CrcPayload(keel::Allocator *mr = nullptr) : poly(mr)
    {
        poly.resize(17u, 0u);
        poly[0] = 1u; poly[4] = 1u; poly[11] = 1u; poly[16] = 1u;
    }

    keel::Arc<NativePayload> clone(keel::Allocator *alloc = nullptr) const override
    {
        auto *a = detail::resolveAlloc(alloc);
        auto p = keel::make_arc_in<CrcPayload>(a, a);
        p->isDetector = isDetector;
        p->poly = poly.clone(a);
        p->checksumsPerFrame = checksumsPerFrame;
        return p;
    }
};

keel::Array<keel::u8> parseCrcPolyVal(const Value &v, keel::Allocator *alloc)
{
    if (detail::isText(v)) {
        auto res = stem::comm::crc_parse_poly_text(v.toString(), alloc);
        if (res.is_ok()) return keel::move(*res);
        return keel::Array<keel::u8>(alloc);
    }
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    auto res = stem::comm::crc_parse_poly_numeric(v.viewDouble(scratch), alloc);
    if (res.is_ok()) return keel::move(*res);
    return keel::Array<keel::u8>(alloc);
}

void crcApplyArgs(CrcPayload &p, keel::ArrayRef<Value> args, keel::Allocator *alloc)
{
    if (!args.empty() && ((args.size() % 2u) == 1u)) {
        p.poly = parseCrcPolyVal(args[0], alloc);
        args = args.slice(1u);
    }
    forEachNv(args, p.isDetector ? "comm.CRCDetector" : "comm.CRCGenerator", p,
              [alloc](CrcPayload &pl, keel::StringRef k, const Value &val) {
                  if (k.equals_ignore_ascii_case("Polynomial")) pl.poly = parseCrcPolyVal(val, alloc);
                  else if (k.equals_ignore_ascii_case("ChecksumsPerFrame")) pl.checksumsPerFrame = keel::max(1, detail::roundI32(val.toScalar()));
              });
}

void crcStepImpl(Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
                 keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1u, 1u, "comm.CRC.step");
    auto *mr = ctx.engine ? ctx.engine->allocator() : keel::default_allocator();
    const auto &p = *static_cast<const CrcPayload *>(self.objectStateConst()->native.get());
    const Value &x = args[0];
    const keel::usize deg = (p.poly.size() > 1u) ? (p.poly.size() - 1u) : 0u;
    const keel::usize n = x.numel();
    const bool isLog = x.isLogical();

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto inBits = x.viewLogicalBytes(scratch);
    if (!p.isDetector) {
        const keel::usize outLen = n + deg;
        keel::Array<keel::u8> outBits(outLen, 0u, scratch.allocator());
        if (outLen > 0u) (void)stem::comm::crc_generate(inBits, p.poly.as_ref(), outBits.as_mut_ref(), scratch.allocator());
        if (isLog) {
            Value y = Value::matrix(outLen, 1, ValueType::LOGICAL, mr);
            if (outLen > 0u) keel::copy_n(outBits.data(), outLen, y.logicalDataMut());
            outs[0] = keel::move(y);
        } else {
            outs[0] = ops::fromVectorDouble(outBits.as_ref(), false, mr);
        }
        return;
    }

    if (n < deg)
        throw Error("comm.CRCDetector: input length must be at least the CRC polynomial degree.",
                    0, 0, "step", "", "numkit:comm:CrcShortInput");
    const keel::usize msgLen = n - deg;
    keel::Array<keel::u8> msgBits(msgLen, 0u, scratch.allocator());
    bool errFlag = false;
    (void)stem::comm::crc_detect(inBits, p.poly.as_ref(), msgBits.as_mut_ref(), errFlag, scratch.allocator());
    if (isLog) {
        Value y = Value::matrix(msgLen, 1, ValueType::LOGICAL, mr);
        if (msgLen > 0u) keel::copy_n(msgBits.data(), msgLen, y.logicalDataMut());
        outs[0] = keel::move(y);
    } else {
        outs[0] = ops::fromVectorDouble(msgBits.as_ref(), false, mr);
    }
    if (nargout >= 2u && outs.size() >= 2u) outs[1] = Value::logicalScalar(errFlag, mr);
}

BuiltinClass makeCrcClass(const char *clsName, bool isDet)
{
    BuiltinClass cls;
    cls.name = keel::String::from(clsName);
    cls.isHandle = true;
    cls.construct = [isDet](keel::ArrayRef<Value> args, CallContext &ctx) {
        auto *mr = ctx.engine ? ctx.engine->allocator() : keel::default_allocator();
        return isDet ? crcDetector(args, mr) : crcGenerator(args, mr);
    };
    cls.subsref = &crcStepImpl;
    cls.methods.put(keel::String::from("step"), &crcStepImpl);
    cls.methods.put(keel::String::from("reset"), &noopResetFn);
    cls.methods.put(keel::String::from("release"), &noopResetFn);
    addClone(cls, clsName);
    return cls;
}

// ── 7. comm.OFDMModulator & comm.OFDMDemodulator ────────────────────────
struct OfdmPayload final : public NativePayload {
    bool isDemod = false;
    keel::i32 fftLength = 64, guardLeft = 6, guardRight = 5, cpLength = 16, numSymbols = 1;
    bool insertDCNull = false;

    keel::Arc<NativePayload> clone(keel::Allocator *alloc = nullptr) const override
    {
        auto p = keel::make_arc_in<OfdmPayload>(detail::resolveAlloc(alloc));
        p->isDemod = isDemod; p->fftLength = fftLength; p->guardLeft = guardLeft;
        p->guardRight = guardRight; p->cpLength = cpLength; p->numSymbols = numSymbols; p->insertDCNull = insertDCNull;
        return p;
    }
};

void ofdmApplyArgs(OfdmPayload &p, keel::ArrayRef<Value> args)
{
    if (!args.empty() && args[0].isObject() && args[0].objectClassNameRef() == "comm.OFDMModulator") {
        if (const ObjectState *os = args[0].objectStateConst(); os && os->native) {
            const auto &src = *static_cast<const OfdmPayload *>(os->native.get());
            p.fftLength = src.fftLength; p.guardLeft = src.guardLeft; p.guardRight = src.guardRight;
            p.cpLength = src.cpLength; p.numSymbols = src.numSymbols; p.insertDCNull = src.insertDCNull;
        }
        args = args.slice(1u);
    }
    forEachNv(args, p.isDemod ? "comm.OFDMDemodulator" : "comm.OFDMModulator", p,
              [](OfdmPayload &pl, keel::StringRef k, const Value &val) {
                  if (k.equals_ignore_ascii_case("FFTLength")) pl.fftLength = keel::max(2, detail::roundI32(val.toScalar()));
                  else if (k.equals_ignore_ascii_case("NumGuardBandCarriers") && val.numel() >= 2u) {
                      keel::ArenaTemp s = keel::get_scratch();
                      const auto dv = val.viewDouble(s);
                      pl.guardLeft = keel::max(0, detail::roundI32(dv[0]));
                      pl.guardRight = keel::max(0, detail::roundI32(dv[1]));
                  } else if (k.equals_ignore_ascii_case("CyclicPrefixLength")) {
                      keel::ArenaTemp s = keel::get_scratch();
                      pl.cpLength = keel::max(0, detail::roundI32(val.viewDouble(s)[0]));
                  } else if (k.equals_ignore_ascii_case("NumSymbols")) {
                      pl.numSymbols = keel::max(1, detail::roundI32(val.toScalar()));
                  } else if (k.equals_ignore_ascii_case("InsertDCNull") || k.equals_ignore_ascii_case("RemoveDCCarrier")) {
                      pl.insertDCNull = val.toBool();
                  }
              });
}

void ofdmStepImpl(Value &self, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1u, 2u, "comm.OFDM.step");
    auto *mr = ctx.engine ? ctx.engine->allocator() : keel::default_allocator();
    const auto &p = *static_cast<const OfdmPayload *>(self.objectStateConst()->native.get());
    const Value fftV = Value::scalar(keel::as<keel::f64>(p.fftLength), mr);
    const Value cpV = Value::scalar(keel::as<keel::f64>(p.cpLength), mr);
    outs[0] = p.isDemod
        ? ofdmdemod(args[0], fftV, cpV, Value(), Value(), Value(), Value(), Value(), mr)
        : ofdmmod(args[0], fftV, cpV, Value(), Value(), Value(), Value(), Value(), mr);
}

BuiltinClass makeOfdmClass(const char *clsName, bool isDemod)
{
    BuiltinClass cls;
    cls.name = keel::String::from(clsName);
    cls.isHandle = true;
    cls.construct = [isDemod](keel::ArrayRef<Value> args, CallContext &ctx) {
        auto *mr = ctx.engine ? ctx.engine->allocator() : keel::default_allocator();
        return isDemod ? ofdmDemodulator(args, mr) : ofdmModulator(args, mr);
    };
    cls.subsref = &ofdmStepImpl;
    cls.methods.put(keel::String::from("step"), &ofdmStepImpl);
    cls.methods.put(keel::String::from("reset"), &noopResetFn);
    cls.methods.put(keel::String::from("release"), &noopResetFn);
    cls.propGet = [](const Value &self, keel::StringRef name, Value &out, CallContext &ctx) -> bool {
        auto *mr = ctx.engine ? ctx.engine->allocator() : keel::default_allocator();
        const auto &p = *static_cast<const OfdmPayload *>(self.objectStateConst()->native.get());
        if (name.equals_ignore_ascii_case("FFTLength")) { out = Value::scalar(keel::as<keel::f64>(p.fftLength), mr); return true; }
        if (name.equals_ignore_ascii_case("CyclicPrefixLength")) { out = Value::scalar(keel::as<keel::f64>(p.cpLength), mr); return true; }
        if (name.equals_ignore_ascii_case("NumSymbols")) { out = Value::scalar(keel::as<keel::f64>(p.numSymbols), mr); return true; }
        if (name.equals_ignore_ascii_case("InsertDCNull") || name.equals_ignore_ascii_case("RemoveDCCarrier")) { out = Value::logicalScalar(p.insertDCNull, mr); return true; }
        if (name.equals_ignore_ascii_case("NumGuardBandCarriers")) {
            Value g = Value::matrix(2, 1, ValueType::DOUBLE, mr);
            g.doubleDataMut()[0] = keel::as<keel::f64>(p.guardLeft);
            g.doubleDataMut()[1] = keel::as<keel::f64>(p.guardRight);
            out = keel::move(g);
            return true;
        }
        return false;
    };
    addClone(cls, clsName);
    return cls;
}

// ── 8. comm.ConstellationDiagram ────────────────────────────────────────
struct ConstellationPayload final : public NativePayload {
    Value refConstellation;
    keel::String symSource, name, title;
    keel::i32 symToDisplay = 1000;
    bool showGrid = true;
    keel::Array<keel::f64> position, xLimits, yLimits;

    explicit ConstellationPayload(keel::Allocator *mr = nullptr)
        : symSource(keel::String::from("Auto")), name(keel::String::from("Constellation Diagram"))
        , title(keel::String::from("")), position(mr), xLimits(mr), yLimits(mr)
    {
        position.resize(4u, 100.0); position[2] = 460.0; position[3] = 460.0;
        xLimits.resize(2u, -1.5); xLimits[1] = 1.5;
        yLimits.resize(2u, -1.5); yLimits[1] = 1.5;
    }

    keel::Arc<NativePayload> clone(keel::Allocator *alloc = nullptr) const override
    {
        auto *a = detail::resolveAlloc(alloc);
        auto p = keel::make_arc_in<ConstellationPayload>(a, a);
        p->refConstellation = refConstellation;
        p->symSource = symSource.clone(); p->name = name.clone(); p->title = title.clone();
        p->symToDisplay = symToDisplay; p->showGrid = showGrid;
        p->position = position.clone(a); p->xLimits = xLimits.clone(a); p->yLimits = yLimits.clone(a);
        return p;
    }
};

void constDiagApplyKV(ConstellationPayload &p, keel::StringRef k, const Value &val)
{
    if (k.equals_ignore_ascii_case("ReferenceConstellation")) p.refConstellation = val;
    else if (k.equals_ignore_ascii_case("SymbolsToDisplaySource")) p.symSource = val.toString();
    else if (k.equals_ignore_ascii_case("SymbolsToDisplay")) p.symToDisplay = keel::max(1, detail::roundI32(val.toScalar()));
    else if (k.equals_ignore_ascii_case("Name")) p.name = val.toString();
    else if (k.equals_ignore_ascii_case("Title")) p.title = val.toString();
    else if (k.equals_ignore_ascii_case("ShowGrid")) p.showGrid = val.toBool();
    else if (k.equals_ignore_ascii_case("Position")) p.position = val.toDoubleArray(p.position.allocator());
    else if (k.equals_ignore_ascii_case("XLimits")) p.xLimits = val.toDoubleArray(p.xLimits.allocator());
    else if (k.equals_ignore_ascii_case("YLimits")) p.yLimits = val.toDoubleArray(p.yLimits.allocator());
}

void constDiagStepImpl(Value &, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &)
{
    argcheck::checkNargin(args.size(), 1u, 8u, "comm.ConstellationDiagram.step");
    if (!outs.empty()) outs[0] = Value();
}

BuiltinClass makeConstellationDiagramClass()
{
    BuiltinClass cls;
    cls.name = keel::String::from("comm.ConstellationDiagram");
    cls.isHandle = true;
    cls.construct = [](keel::ArrayRef<Value> args, CallContext &ctx) {
        return constellationDiagram(args, ctx.engine ? ctx.engine->allocator() : keel::default_allocator());
    };
    cls.subsref = &constDiagStepImpl;
    cls.methods.put(keel::String::from("step"), &constDiagStepImpl);
    cls.methods.put(keel::String::from("reset"), &noopResetFn);
    cls.methods.put(keel::String::from("release"), &noopResetFn);
    cls.methods.put(keel::String::from("show"), &noopResetFn);
    cls.methods.put(keel::String::from("hide"), &noopResetFn);
    cls.propGet = [](const Value &self, keel::StringRef name, Value &out, CallContext &ctx) -> bool {
        auto *mr = ctx.engine ? ctx.engine->allocator() : keel::default_allocator();
        const auto &p = *static_cast<const ConstellationPayload *>(self.objectStateConst()->native.get());
        if (name.equals_ignore_ascii_case("ReferenceConstellation")) { out = p.refConstellation; return true; }
        if (name.equals_ignore_ascii_case("SymbolsToDisplaySource")) { out = Value::fromString(p.symSource, mr); return true; }
        if (name.equals_ignore_ascii_case("SymbolsToDisplay")) { out = Value::scalar(keel::as<keel::f64>(p.symToDisplay), mr); return true; }
        if (name.equals_ignore_ascii_case("Name")) { out = Value::fromString(p.name, mr); return true; }
        if (name.equals_ignore_ascii_case("Title")) { out = Value::fromString(p.title, mr); return true; }
        if (name.equals_ignore_ascii_case("ShowGrid")) { out = Value::logicalScalar(p.showGrid, mr); return true; }
        if (name.equals_ignore_ascii_case("Position")) { out = ops::fromVectorDouble(p.position.as_ref(), true, mr); return true; }
        if (name.equals_ignore_ascii_case("XLimits")) { out = ops::fromVectorDouble(p.xLimits.as_ref(), true, mr); return true; }
        if (name.equals_ignore_ascii_case("YLimits")) { out = ops::fromVectorDouble(p.yLimits.as_ref(), true, mr); return true; }
        return false;
    };
    cls.propSet = [](Value &self, keel::StringRef name, const Value &val, CallContext &) -> bool {
        auto &p = *static_cast<ConstellationPayload *>(self.objectStateMut()->native.get());
        if (name.equals_ignore_ascii_case("ReferenceConstellation") || name.equals_ignore_ascii_case("SymbolsToDisplaySource") ||
            name.equals_ignore_ascii_case("SymbolsToDisplay") || name.equals_ignore_ascii_case("Name") ||
            name.equals_ignore_ascii_case("Title") || name.equals_ignore_ascii_case("ShowGrid") ||
            name.equals_ignore_ascii_case("Position") || name.equals_ignore_ascii_case("XLimits") ||
            name.equals_ignore_ascii_case("YLimits")) {
            constDiagApplyKV(p, name, val);
            return true;
        }
        return false;
    };
    addClone(cls, "comm.ConstellationDiagram");
    return cls;
}

// ── 9. comm.SymbolSynchronizer ──────────────────────────────────────────
struct SymbolSyncPayload final : public NativePayload {
    keel::String tedMethod;
    keel::i32 sps = 2;
    keel::f64 dampingFactor = 1.0, normLoopBw = 0.01, detectorGain = 2.7;
    stem::comm::SymbolSyncState st;

    SymbolSyncPayload() : tedMethod(keel::String::from("Zero-Crossing (decision-directed)")) {}

    keel::Arc<NativePayload> clone(keel::Allocator *alloc = nullptr) const override
    {
        auto p = keel::make_arc_in<SymbolSyncPayload>(detail::resolveAlloc(alloc));
        p->tedMethod = tedMethod.clone();
        p->sps = sps; p->dampingFactor = dampingFactor; p->normLoopBw = normLoopBw;
        p->detectorGain = detectorGain; p->st = st;
        return p;
    }
};

void symSyncApplyKV(SymbolSyncPayload &p, keel::StringRef k, const Value &val)
{
    if (k.equals_ignore_ascii_case("TimingErrorDetector")) p.tedMethod = val.toString();
    else if (k.equals_ignore_ascii_case("SamplesPerSymbol")) { p.sps = keel::max(2, detail::roundI32(val.toScalar())); stem::comm::symbol_sync_reset(p.st); }
    else if (k.equals_ignore_ascii_case("DampingFactor")) p.dampingFactor = val.toScalar();
    else if (k.equals_ignore_ascii_case("NormalizedLoopBandwidth")) p.normLoopBw = val.toScalar();
    else if (k.equals_ignore_ascii_case("DetectorGain")) p.detectorGain = val.toScalar();
}

void symSyncStepImpl(Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
                     keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1u, 1u, "comm.SymbolSynchronizer.step");
    auto *mr = ctx.engine ? ctx.engine->allocator() : keel::default_allocator();
    auto &p = *static_cast<SymbolSyncPayload *>(self.objectStateMut()->native.get());
    const Value &x = args[0];
    const bool isGardner = p.tedMethod.as_ref().find('G') != keel::kInvalidIndex ||
                           p.tedMethod.as_ref().find('g') != keel::kInvalidIndex;
    const bool wantErr = (nargout >= 2u && outs.size() > 1u);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::c64> syms(scratch.allocator());
    keel::Array<keel::f64> tErr(scratch.allocator());
    (void)stem::comm::symbol_sync_step(x.viewComplex(scratch), p.sps, p.dampingFactor, p.normLoopBw,
                                       p.detectorGain, isGardner, p.st, syms, wantErr ? &tErr : nullptr);
    const keel::usize ns = syms.size();
    if (x.isComplex()) {
        outs[0] = Value::fromBuffer(Dims{ns, 1u}, syms.as_ref(), ValueType::COMPLEX, mr);
    } else {
        Value y = Value::matrix(ns, 1u, ValueType::DOUBLE, mr);
        if (ns > 0u) keel::vmath::real(syms.as_ref(), keel::MutArrayRef<keel::f64>(y.doubleDataMut(), ns));
        outs[0] = keel::move(y);
    }
    if (wantErr) outs[1] = ops::fromVectorDouble(tErr.as_ref(), false, mr);
}

BuiltinClass makeSymbolSyncClass()
{
    BuiltinClass cls;
    cls.name = keel::String::from("comm.SymbolSynchronizer");
    cls.isHandle = true;
    cls.construct = [](keel::ArrayRef<Value> args, CallContext &ctx) {
        return symbolSynchronizer(args, ctx.engine ? ctx.engine->allocator() : keel::default_allocator());
    };
    cls.subsref = &symSyncStepImpl;
    cls.methods.put(keel::String::from("step"), &symSyncStepImpl);
    auto resetFn = [](Value &self, keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value> outs, CallContext &) {
        if (ObjectState *os = self.objectStateMut(); os && os->native)
            stem::comm::symbol_sync_reset(static_cast<SymbolSyncPayload *>(os->native.get())->st);
        if (!outs.empty()) outs[0] = Value();
    };
    cls.methods.put(keel::String::from("reset"), resetFn);
    cls.methods.put(keel::String::from("release"), resetFn);
    cls.propGet = [](const Value &self, keel::StringRef name, Value &out, CallContext &ctx) -> bool {
        auto *mr = ctx.engine ? ctx.engine->allocator() : keel::default_allocator();
        const auto &p = *static_cast<const SymbolSyncPayload *>(self.objectStateConst()->native.get());
        if (name.equals_ignore_ascii_case("TimingErrorDetector")) { out = Value::fromString(p.tedMethod, mr); return true; }
        if (name.equals_ignore_ascii_case("SamplesPerSymbol")) { out = Value::scalar(keel::as<keel::f64>(p.sps), mr); return true; }
        if (name.equals_ignore_ascii_case("DampingFactor")) { out = Value::scalar(p.dampingFactor, mr); return true; }
        if (name.equals_ignore_ascii_case("NormalizedLoopBandwidth")) { out = Value::scalar(p.normLoopBw, mr); return true; }
        if (name.equals_ignore_ascii_case("DetectorGain")) { out = Value::scalar(p.detectorGain, mr); return true; }
        return false;
    };
    cls.propSet = [](Value &self, keel::StringRef name, const Value &val, CallContext &) -> bool {
        auto &p = *static_cast<SymbolSyncPayload *>(self.objectStateMut()->native.get());
        if (name.equals_ignore_ascii_case("TimingErrorDetector") || name.equals_ignore_ascii_case("SamplesPerSymbol") ||
            name.equals_ignore_ascii_case("DampingFactor") || name.equals_ignore_ascii_case("NormalizedLoopBandwidth") ||
            name.equals_ignore_ascii_case("DetectorGain")) {
            symSyncApplyKV(p, name, val);
            return true;
        }
        return false;
    };
    addClone(cls, "comm.SymbolSynchronizer");
    return cls;
}

} // namespace

Value crcGenerator(keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    auto *a = detail::resolveAlloc(mr);
    auto payload = keel::make_arc_in<CrcPayload>(a, a);
    payload->isDetector = false;
    crcApplyArgs(*payload, opts, a);
    auto st = keel::make_arc_in<ObjectState>(a, a);
    st->native = keel::move(payload);
    return Value::object("comm.CRCGenerator", keel::move(st), a);
}

Value crcDetector(keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    auto *a = detail::resolveAlloc(mr);
    auto payload = keel::make_arc_in<CrcPayload>(a, a);
    payload->isDetector = true;
    crcApplyArgs(*payload, opts, a);
    auto st = keel::make_arc_in<ObjectState>(a, a);
    st->native = keel::move(payload);
    return Value::object("comm.CRCDetector", keel::move(st), a);
}

Value ofdmModulator(keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    auto *a = detail::resolveAlloc(mr);
    auto payload = keel::make_arc_in<OfdmPayload>(a);
    payload->isDemod = false;
    ofdmApplyArgs(*payload, opts);
    auto st = keel::make_arc_in<ObjectState>(a, a);
    st->native = keel::move(payload);
    return Value::object("comm.OFDMModulator", keel::move(st), a);
}

Value ofdmDemodulator(keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    auto *a = detail::resolveAlloc(mr);
    auto payload = keel::make_arc_in<OfdmPayload>(a);
    payload->isDemod = true;
    ofdmApplyArgs(*payload, opts);
    auto st = keel::make_arc_in<ObjectState>(a, a);
    st->native = keel::move(payload);
    return Value::object("comm.OFDMDemodulator", keel::move(st), a);
}

Value constellationDiagram(keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    auto *a = detail::resolveAlloc(mr);
    auto payload = keel::make_arc_in<ConstellationPayload>(a, a);
    forEachNv(opts, "comm.ConstellationDiagram", *payload, constDiagApplyKV);
    auto st = keel::make_arc_in<ObjectState>(a, a);
    st->native = keel::move(payload);
    return Value::object("comm.ConstellationDiagram", keel::move(st), a);
}

Value symbolSynchronizer(keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    auto *a = detail::resolveAlloc(mr);
    auto payload = keel::make_arc_in<SymbolSyncPayload>(a);
    forEachNv(opts, "comm.SymbolSynchronizer", *payload, symSyncApplyKV);
    auto st = keel::make_arc_in<ObjectState>(a, a);
    st->native = keel::move(payload);
    return Value::object("comm.SymbolSynchronizer", keel::move(st), a);
}

namespace detail {

void registerCommSyncClasses(PluginContext &ctx)
{
    ctx.registerClass(makeCrcClass("comm.CRCGenerator", false));
    ctx.registerClass(makeCrcClass("comm.CRCDetector", true));
    ctx.registerClass(makeOfdmClass("comm.OFDMModulator", false));
    ctx.registerClass(makeOfdmClass("comm.OFDMDemodulator", true));
    ctx.registerClass(makeConstellationDiagramClass());
    ctx.registerClass(makeSymbolSyncClass());
}

} // namespace detail

} // namespace numkit::comm
