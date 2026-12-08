// Convolutional coding builtins: poly2trellis, convenc, vitdec, istrellis.

#include "comm_internal.hpp"
#include <numkit/comm.hpp>

namespace numkit::comm {

namespace {

struct TrellisBuffers {
    keel::usize numStates = 0u;
    keel::usize numOutputSymbols = 0u;
    keel::i32 n = 0;
    keel::Array<keel::u32> nextStates;
    keel::Array<keel::u32> outputs;
};

TrellisBuffers readTrellis(const Value &t, const char *who, keel::Allocator *alloc)
{
    if (!t.isStruct() || t.numel() != 1u)
        throw Error(keel::format("{}: trellis must be a 1x1 struct", who), 0, 0, who, "", keel::format("numkit:{}:trellis", who));
    const auto &el = t.structArrayElem(0);
    auto field = [&](const char *f) -> const Value & {
        const Value *v = el.get(f);
        if (!v) throw Error(keel::format("{}: trellis is missing field '{}'", who, f), 0, 0, who, "", keel::format("numkit:{}:trellis", who));
        return *v;
    };
    TrellisBuffers tb;
    tb.numStates = keel::as<keel::usize>(field("numStates").toScalar());
    tb.numOutputSymbols = keel::as<keel::usize>(field("numOutputSymbols").toScalar());
    tb.n = keel::as<keel::i32>(keel::round(keel::log2(keel::as<keel::f64>(tb.numOutputSymbols))));
    const keel::usize sz = tb.numStates * 2u;
    tb.nextStates = keel::Array<keel::u32>(sz, 0u, alloc);
    tb.outputs = keel::Array<keel::u32>(sz, 0u, alloc);
    if (sz > 0u) {
        (void)stem::comm::read_trellis_tables(
            {field("nextStates").doubleData(), sz}, {field("outputs").doubleData(), sz},
            tb.nextStates.as_mut_ref(), tb.outputs.as_mut_ref());
    }
    return tb;
}

bool isPow2Int(keel::f64 v) noexcept
{
    if (v < 1.0 || v != keel::floor(v)) return false;
    const keel::u64 u = keel::as<keel::u64>(v);
    return (u & (u - 1ULL)) == 0ULL;
}

} // namespace

Value poly2trellis(const Value &constraintLength, const Value &codeGenerator,
                   const Value &feedbackConnection, keel::Allocator *mr)
{
    if (!feedbackConnection.isEmpty())
        throw Error("poly2trellis: FeedbackConnection (feedback codes) is not supported in this revision",
                    0, 0, "poly2trellis", "", "numkit:poly2trellis:feedback");
    if (constraintLength.numel() != 1u)
        throw Error("poly2trellis: only a scalar ConstraintLength (rate 1/n) is supported in this revision (rate k/n deferred)",
                    0, 0, "poly2trellis", "", "numkit:poly2trellis:rate");
    const keel::i64 k = keel::as<keel::i64>(constraintLength.toScalar());
    if (k < 1) throw Error("poly2trellis: ConstraintLength must be >= 1", 0, 0, "poly2trellis", "", "numkit:poly2trellis:K");
    const keel::usize n = codeGenerator.numel();
    if (n == 0u) throw Error("poly2trellis: CodeGenerator must be non-empty", 0, 0, "poly2trellis", "", "numkit:poly2trellis:gen");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::u64> gens(n, 0ULL, scratch.allocator());
    keel::vmath::convert(codeGenerator.viewDouble(scratch), gens.as_mut_ref());

    auto trRes = stem::comm::poly2trellis(keel::as<keel::i32>(k), gens.as_ref(), scratch.allocator());
    if (!trRes.is_ok())
        throw Error("poly2trellis: CodeGenerator entries must be octal numbers (digits 0-7)", 0, 0, "poly2trellis", "", "numkit:poly2trellis:octal");
    const auto &tr = *trRes;

    Value ns = Value::matrix(tr.num_states, tr.num_input_symbols, ValueType::DOUBLE, mr);
    Value ou = Value::matrix(tr.num_states, tr.num_input_symbols, ValueType::DOUBLE, mr);
    const keel::usize sz = tr.next_states.size();
    if (sz > 0u) {
        keel::vmath::convert(tr.next_states.as_ref(), keel::MutArrayRef<keel::f64>(ns.doubleDataMut(), sz));
        keel::vmath::convert(tr.outputs.as_ref(), keel::MutArrayRef<keel::f64>(ou.doubleDataMut(), sz));
    }

    Value t = Value::structArray(1, 1, mr);
    auto &el = t.structArrayElem(0);
    el.put(keel::String::from("numInputSymbols"), Value::scalar(keel::as<keel::f64>(tr.num_input_symbols), mr));
    el.put(keel::String::from("numOutputSymbols"), Value::scalar(keel::as<keel::f64>(tr.num_output_symbols), mr));
    el.put(keel::String::from("numStates"), Value::scalar(keel::as<keel::f64>(tr.num_states), mr));
    el.put(keel::String::from("nextStates"), keel::move(ns));
    el.put(keel::String::from("outputs"), keel::move(ou));
    return t;
}

Value convenc(const Value &msg, const Value &trellis, const Value &puncPat, const Value &,
              keel::Allocator *mr)
{
    if (!puncPat.isEmpty())
        throw Error("convenc: puncture pattern / initial state are not supported in this revision",
                    0, 0, "convenc", "", "numkit:convenc:opts");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const TrellisBuffers tb = readTrellis(trellis, "convenc", scratch.allocator());
    const keel::usize len = msg.numel();
    const keel::usize outLen = len * keel::as<keel::usize>(tb.n);
    const bool col = (msg.dims().cols() == 1u && msg.dims().rows() > 1u);
    if (outLen == 0u || tb.numStates == 0u)
        return col ? Value::matrix(outLen, 1, ValueType::DOUBLE, mr) : Value::matrix(1, outLen, ValueType::DOUBLE, mr);

    keel::Array<keel::u8> outBits(outLen, 0u, scratch.allocator());
    (void)stem::comm::convenc(msg.viewLogicalBytes(scratch),
                              keel::MatRef<keel::u32>(tb.nextStates.as_ref(), tb.numStates, 2u),
                              keel::MatRef<keel::u32>(tb.outputs.as_ref(), tb.numStates, 2u),
                              tb.n, outBits.as_mut_ref());
    return ops::fromVectorDouble(outBits.as_ref(), !col, mr);
}

Value vitdec(const Value &code, const Value &trellis, const Value &, const Value &opMode,
             const Value &decType, const Value &, const Value &, const Value &,
             const Value &, const Value &, const Value &, keel::Allocator *mr)
{
    const keel::String dt = detail::isText(decType) ? detail::toLowerAscii(decType.toString()) : keel::String("hard");
    if (dt != "hard")
        throw Error("vitdec: only hard-decision decoding is supported in this revision (soft/unquant deferred)",
                    0, 0, "vitdec", "", "numkit:vitdec:dectype");
    const keel::String mode = detail::isText(opMode) ? detail::toLowerAscii(opMode.toString()) : keel::String("trunc");
    if (mode != "trunc" && mode != "term")
        throw Error("vitdec: opmode must be 'trunc' or 'term' in this revision ('cont' deferred)",
                    0, 0, "vitdec", "", "numkit:vitdec:opmode");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const TrellisBuffers tb = readTrellis(trellis, "vitdec", scratch.allocator());
    const keel::usize total = code.numel();
    if (tb.n <= 0 || (total % keel::as<keel::usize>(tb.n)) != 0u)
        throw Error("vitdec: code length must be a multiple of log2(numOutputSymbols)", 0, 0, "vitdec", "", "numkit:vitdec:len");

    const keel::usize len = total / keel::as<keel::usize>(tb.n);
    const bool col = (code.dims().cols() == 1u && code.dims().rows() > 1u);
    if (len == 0u || tb.numStates == 0u)
        return col ? Value::matrix(len, 1, ValueType::DOUBLE, mr) : Value::matrix(1, len, ValueType::DOUBLE, mr);

    keel::Array<keel::u8> outBits(len, 0u, scratch.allocator());
    (void)stem::comm::vitdec_hard(code.viewLogicalBytes(scratch),
                                  keel::MatRef<keel::u32>(tb.nextStates.as_ref(), tb.numStates, 2u),
                                  keel::MatRef<keel::u32>(tb.outputs.as_ref(), tb.numStates, 2u),
                                  tb.n, mode == "term", outBits.as_mut_ref(), scratch.allocator());
    return ops::fromVectorDouble(outBits.as_ref(), !col, mr);
}

Value istrellis(const Value &trellis, keel::Allocator *mr)
{
    auto no = [&]() { return Value::logicalScalar(false, mr); };
    if (!trellis.isStruct() || trellis.numel() != 1u) return no();
    const auto &el = trellis.structArrayElem(0);
    const Value *nIv = el.get("numInputSymbols"), *nOv = el.get("numOutputSymbols");
    const Value *nSv = el.get("numStates"), *nsV = el.get("nextStates"), *ouV = el.get("outputs");
    if (!nIv || !nOv || !nSv || !nsV || !ouV) return no();
    if (!nIv->isScalar() || !nOv->isScalar() || !nSv->isScalar()) return no();

    const keel::f64 nI = nIv->toScalar(), nO = nOv->toScalar(), nS = nSv->toScalar();
    if (!isPow2Int(nI) || !isPow2Int(nO) || !isPow2Int(nS)) return no();
    if (nsV->isStruct() || nsV->isCell() || ouV->isStruct() || ouV->isCell()) return no();

    const keel::usize sn = keel::as<keel::usize>(nS), in = keel::as<keel::usize>(nI);
    if (nsV->dims().rows() != sn || nsV->dims().cols() != in || ouV->dims().rows() != sn || ouV->dims().cols() != in)
        return no();

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const bool ok = stem::comm::validate_trellis_tables(
        nsV->viewDouble(scratch), ouV->viewDouble(scratch), sn, keel::as<keel::usize>(nO));
    return Value::logicalScalar(ok, mr);
}

} // namespace numkit::comm
