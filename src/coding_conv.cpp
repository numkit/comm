// Convolutional coding builtins: poly2trellis, convenc, vitdec, istrellis.

#include "comm_internal.hpp"
#include <numkit/comm.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::comm {

namespace {

struct TrellisBuffers {
    keel::usize numInputSymbols = 0u;
    keel::usize numOutputSymbols = 0u;
    keel::usize numStates = 0u;
    keel::i32 k = 0;
    keel::i32 n = 0;
    keel::Array<keel::u32> nextStates;
    keel::Array<keel::u32> outputs;
};

bool isPow2Int(keel::f64 v) noexcept
{
    if (v < 1.0 || !keel::is_finite(v) || !keel::is_integer(v) || v > 9007199254740992.0) return false;
    return keel::is_power_of_two(keel::as<keel::u64>(v));
}

bool checkTrellisDetail(const Value &t, keel::Allocator *alloc, TrellisBuffers *outTb,
                        keel::String *outErr)
{
    auto fail = [&](keel::StringRef msg) {
        if (outErr) *outErr = keel::String::from(msg);
        return false;
    };
    if (!t.isStruct() || t.numel() != 1u)
        return fail("Trellis must be a 1-by-1 structure.");
    const auto &el = structs::arrayElem(t, 0);
    const Value *nIv = el.get("numInputSymbols");
    const Value *nOv = el.get("numOutputSymbols");
    const Value *nSv = el.get("numStates");
    const Value *nsV = el.get("nextStates");
    const Value *ouV = el.get("outputs");
    if (!nIv || !nOv || !nSv || !nsV || !ouV)
        return fail("Trellis is missing one or more required fields.");
    if (!nIv->isNumeric() || !nIv->isScalar() || !nOv->isNumeric() || !nOv->isScalar() ||
        !nSv->isNumeric() || !nSv->isScalar())
        return fail("Trellis symbol/state counts must be numeric scalars.");

    const keel::f64 nI = nIv->toScalar();
    const keel::f64 nO = nOv->toScalar();
    const keel::f64 nS = nSv->toScalar();
    if (!isPow2Int(nI) || !isPow2Int(nO) || !isPow2Int(nS))
        return fail("Trellis numInputSymbols, numOutputSymbols, and numStates must be powers of 2.");
    if (!nsV->isNumeric() || !ouV->isNumeric())
        return fail("Trellis nextStates and outputs must be numeric matrices.");

    const keel::usize in = keel::as<keel::usize>(nI);
    const keel::usize ou = keel::as<keel::usize>(nO);
    const keel::usize sn = keel::as<keel::usize>(nS);
    if (nsV->dims().ndim() > 2u || ouV->dims().ndim() > 2u ||
        nsV->dims().rows() != sn || nsV->dims().cols() != in ||
        ouV->dims().rows() != sn || ouV->dims().cols() != in)
        return fail("Trellis nextStates and outputs dimensions must equal [numStates, numInputSymbols].");

    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    auto nsView = coerce::viewDouble(*nsV, scratch);
    auto ouView = coerce::viewDouble(*ouV, scratch);
    if (!stem::comm::validate_trellis_tables(nsView, ouView, sn, ou))
        return fail("Trellis nextStates or outputs entries are out of valid range.");

    if (outTb) {
        outTb->numInputSymbols = in;
        outTb->numOutputSymbols = ou;
        outTb->numStates = sn;
        outTb->k = keel::as<keel::i32>(keel::round_i64(keel::log2(nI)));
        outTb->n = keel::as<keel::i32>(keel::round_i64(keel::log2(nO)));
        const keel::usize sz = sn * in;
        outTb->nextStates = keel::Array<keel::u32>(sz, 0u, alloc);
        outTb->outputs = keel::Array<keel::u32>(sz, 0u, alloc);
        if (sz > 0u) {
            detail::throwIfErr(
                stem::comm::read_trellis_tables(nsView, ouView,
                                                outTb->nextStates.as_mut_ref(),
                                                outTb->outputs.as_mut_ref()),
                "trellis", "numkit:trellis:invalid", "trellis: invalid table values");
        }
    }
    return true;
}

TrellisBuffers readTrellis(const Value &t, keel::StringRef who, keel::Allocator *alloc)
{
    TrellisBuffers tb;
    keel::String errMsg;
    if (!checkTrellisDetail(t, alloc, &tb, &errMsg)) {
        throw Error(keel::format("{}: {}", who, errMsg),
                    0, 0, who, "", keel::format("numkit:{}:trellis", who));
    }
    return tb;
}

keel::Array<keel::u8> toBinaryU8(const Value &v, keel::StringRef who, keel::StringRef id,
                                 keel::ArenaTemp &scratch)
{
    if (!v.isNumeric() && !v.isLogical())
        throw Error(keel::format("{}: expected numeric or logical binary input", who), 0, 0, who, "", id);
    auto dv = coerce::viewDouble(v, scratch);
    if (!stem::comm::validate_binary_01(dv))
        throw Error(keel::format("{}: input elements must be 0 or 1", who), 0, 0, who, "", id);
    keel::Array<keel::u8> bits(v.numel(), 0u, scratch.allocator());
    if (v.numel() > 0u) keel::discard(stem::comm::copy_huffman_digits(dv, bits.as_mut_ref()));
    return bits;
}

keel::usize parseNonnegScalarInt(const Value &v, keel::usize lo, keel::usize hi,
                                 keel::StringRef who, keel::StringRef id, keel::StringRef msg)
{
    if (!v.isNumeric() || !v.isScalar()) throw Error(msg, 0, 0, who, "", id);
    const keel::f64 d = v.toScalar();
    if (!keel::is_finite(d) || !keel::is_integer(d) ||
        d < keel::as<keel::f64>(lo) || d > keel::as<keel::f64>(hi))
        throw Error(msg, 0, 0, who, "", id);
    return keel::as<keel::usize>(keel::round_i64(d));
}

stem::comm::VitDecOpMode parseVitOpMode(const Value &opMode)
{
    if (!opMode.isText() || (opMode.isString() && !opMode.isScalar()))
        throw Error("vitdec: opmode must be 'trunc', 'term', or 'cont'", 0, 0, "vitdec", "", "numkit:vitdec:opmode");
    const keel::String low = detail::toLowerAscii(opMode.toString());
    if (low == "trunc") return stem::comm::VitDecOpMode::Trunc;
    if (low == "term") return stem::comm::VitDecOpMode::Term;
    if (low == "cont") return stem::comm::VitDecOpMode::Cont;
    throw Error("vitdec: opmode must be 'trunc', 'term', or 'cont'", 0, 0, "vitdec", "", "numkit:vitdec:opmode");
}

stem::comm::VitDecType parseVitDecType(const Value &decType)
{
    if (decType.isEmpty()) return stem::comm::VitDecType::Hard;
    if (!decType.isText() || (decType.isString() && !decType.isScalar()))
        throw Error("vitdec: dectype must be 'hard', 'unquant', or 'soft'", 0, 0, "vitdec", "", "numkit:vitdec:dectype");
    const keel::String low = detail::toLowerAscii(decType.toString());
    if (low == "hard") return stem::comm::VitDecType::Hard;
    if (low == "unquant") return stem::comm::VitDecType::Unquant;
    if (low == "soft") return stem::comm::VitDecType::Soft;
    throw Error("vitdec: dectype must be 'hard', 'unquant', or 'soft'", 0, 0, "vitdec", "", "numkit:vitdec:dectype");
}

template <class T>
Value u32MatToValue(keel::MatRef<T> m, keel::Allocator *mr)
{
    Value out = Value::matrix(m.rows(), m.cols(), ValueType::DOUBLE, mr);
    if (m.size() > 0u)
        keel::vmath::convert(keel::ArrayRef<T>(m.data(), m.size()),
                             keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), m.size()));
    return out;
}

} // namespace

Value poly2trellis(const Value &constraintLength, const Value &codeGenerator,
                   const Value &feedbackConnection, keel::Allocator *mr)
{
    if (!constraintLength.isNumeric() || constraintLength.isEmpty() || !constraintLength.dims().isVector())
        throw Error("poly2trellis: ConstraintLength must be a non-empty numeric vector",
                    0, 0, "poly2trellis", "", "numkit:poly2trellis:K");
    const keel::usize k = constraintLength.numel();
    if (!codeGenerator.isNumeric() || codeGenerator.isEmpty() || codeGenerator.dims().ndim() > 2u ||
        codeGenerator.dims().rows() != k || codeGenerator.dims().cols() == 0u)
        throw Error("poly2trellis: CodeGenerator must be a k-by-n matrix matching ConstraintLength",
                    0, 0, "poly2trellis", "", "numkit:poly2trellis:gen");
    if (!feedbackConnection.isEmpty() &&
        (!feedbackConnection.isNumeric() || !feedbackConnection.dims().isVector() ||
         feedbackConnection.numel() != k))
        throw Error("poly2trellis: FeedbackConnection must match ConstraintLength size",
                    0, 0, "poly2trellis", "", "numkit:poly2trellis:feedback");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto kView = coerce::viewDouble(constraintLength, scratch);
    if (!stem::comm::all_finite_integers_in_range(kView, 1.0, 30.0))
        throw Error("poly2trellis: ConstraintLength entries must be positive integers",
                    0, 0, "poly2trellis", "", "numkit:poly2trellis:K");
    keel::Array<keel::i32> kArr = detail::toInt32Scratch(constraintLength, scratch);

    auto cgView = coerce::viewDouble(codeGenerator, scratch);
    if (!stem::comm::validate_nonneg_integers(cgView))
        throw Error("poly2trellis: CodeGenerator entries must be non-negative octal integers",
                    0, 0, "poly2trellis", "", "numkit:poly2trellis:octal");
    const keel::usize n = codeGenerator.dims().cols();
    keel::Array<keel::u64> gens(k * n, 0ULL, scratch.allocator());
    keel::vmath::convert(cgView, gens.as_mut_ref());

    keel::Array<keel::u64> fbArr(scratch.allocator());
    if (!feedbackConnection.isEmpty()) {
        auto fbView = coerce::viewDouble(feedbackConnection, scratch);
        if (!stem::comm::validate_nonneg_integers(fbView))
            throw Error("poly2trellis: FeedbackConnection entries must be non-negative octal integers",
                        0, 0, "poly2trellis", "", "numkit:poly2trellis:feedback");
        fbArr.resize(k, 0ULL);
        keel::vmath::convert(fbView, fbArr.as_mut_ref());
    }

    auto trRes = stem::comm::poly2trellis(kArr.as_ref(),
                                          keel::MatRef<keel::u64>(gens.as_ref(), k, n),
                                          fbArr.as_ref(), scratch.allocator());
    if (!trRes.is_ok())
        throw Error("poly2trellis: CodeGenerator or FeedbackConnection contains invalid octal or polynomial entries",
                    0, 0, "poly2trellis", "", "numkit:poly2trellis:octal");
    const auto &tr = *trRes;

    Value t = structs::create(mr);
    structs::fieldMut(t, "numInputSymbols") = Value::scalar(keel::as<keel::f64>(tr.num_input_symbols), mr);
    structs::fieldMut(t, "numOutputSymbols") = Value::scalar(keel::as<keel::f64>(tr.num_output_symbols), mr);
    structs::fieldMut(t, "numStates") = Value::scalar(keel::as<keel::f64>(tr.num_states), mr);
    structs::fieldMut(t, "nextStates") = u32MatToValue(tr.next_states_view(), mr);
    structs::fieldMut(t, "outputs") = u32MatToValue(tr.outputs_view(), mr);
    return t;
}

void convenc(const Value &msg, const Value &trellis, const Value &puncPat, const Value &initState,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const TrellisBuffers tb = readTrellis(trellis, "convenc", scratch.allocator());
    if (!msg.isEmpty() && !msg.dims().isVector())
        throw Error("convenc: msg must be a vector", 0, 0, "convenc", "", "numkit:convenc:msg");
    if (tb.k <= 0 || (msg.numel() % keel::as<keel::usize>(tb.k)) != 0u)
        throw Error("convenc: msg length must be a multiple of log2(numInputSymbols)",
                    0, 0, "convenc", "", "numkit:convenc:len");

    keel::Array<keel::u8> msgBits = toBinaryU8(msg, "convenc", "numkit:convenc:bits", scratch);
    keel::Array<keel::u8> puncBits(scratch.allocator());
    if (!puncPat.isEmpty()) {
        if (!puncPat.dims().isVector())
            throw Error("convenc: puncture pattern must be a vector", 0, 0, "convenc", "", "numkit:convenc:punc");
        puncBits = toBinaryU8(puncPat, "convenc", "numkit:convenc:punc", scratch);
    }

    const keel::usize st0 = initState.isEmpty()
        ? 0u
        : parseNonnegScalarInt(initState, 0u, tb.numStates > 0u ? tb.numStates - 1u : 0u,
                               "convenc", "numkit:convenc:initState",
                               "convenc: initState must be an integer in [0, numStates - 1]");

    const keel::usize outLen = stem::comm::convenc_output_len(
        msg.numel(), tb.k, tb.n, puncBits.as_ref());
    keel::Array<keel::u8> outBits(outLen, 0u, scratch.allocator());
    keel::usize finalState = st0;
    detail::throwIfErr(
        stem::comm::convenc_ex(
            msgBits.as_ref(),
            keel::MatRef<keel::u32>(tb.nextStates.as_ref(), tb.numStates, tb.numInputSymbols),
            keel::MatRef<keel::u32>(tb.outputs.as_ref(), tb.numStates, tb.numInputSymbols),
            tb.k, tb.n, st0, puncBits.as_ref(), outBits.as_mut_ref(), &finalState),
        "convenc", "numkit:convenc:invalid", "convenc: invalid inputs or puncture pattern");

    const bool col = (msg.dims().cols() == 1u && msg.dims().rows() > 1u);
    if (!outs.empty()) {
        if (msg.isLogical()) {
            const Dims d = col ? Dims{outLen, 1u} : Dims{1u, outLen};
            outs[0] = fromBuffer(d, outBits.as_ref(), ValueType::LOGICAL, mr);
        } else {
            outs[0] = numkit::fromVectorDouble(outBits.as_ref(), !col, mr);
        }
    }
    if (outs.size() >= 2u) outs[1] = Value::scalar(keel::as<keel::f64>(finalState), mr);
}

void vitdec(const Value &code, const Value &trellis, const Value &tblen, const Value &opMode,
            const Value &decType, const Value &arg6, const Value &arg7, const Value &arg8,
            const Value &arg9, const Value &arg10, const Value &arg11,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const auto mode = parseVitOpMode(opMode);
    if (mode != stem::comm::VitDecOpMode::Cont && outs.size() > 1u)
        throw Error("vitdec: metric/state outputs are only supported for 'cont' opmode",
                    0, 0, "vitdec", "", "numkit:vitdec:nout");
    const auto dt = parseVitDecType(decType);
    const keel::usize tblenVal = parseNonnegScalarInt(
        tblen, 1u, 1000000u, "vitdec", "numkit:vitdec:tblen", "vitdec: tblen must be a positive integer");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const TrellisBuffers tb = readTrellis(trellis, "vitdec", scratch.allocator());

    const Value *extras[6] = {&arg6, &arg7, &arg8, &arg9, &arg10, &arg11};
    keel::usize idx = 0u;
    keel::i32 nsdec = 0;
    if (dt == stem::comm::VitDecType::Soft) {
        if (extras[0]->isEmpty())
            throw Error("vitdec: 'soft' decision decoding requires nsdec",
                        0, 0, "vitdec", "", "numkit:vitdec:nsdec");
        nsdec = keel::as<keel::i32>(parseNonnegScalarInt(
            *extras[0], 1u, 16u, "vitdec", "numkit:vitdec:nsdec",
            "vitdec: nsdec must be an integer in [1, 16]"));
        idx = 1u;
    }

    const Value *a0 = extras[idx];
    const Value *a1 = (idx + 1u < 6u) ? extras[idx + 1u] : nullptr;
    const Value *a2 = (idx + 2u < 6u) ? extras[idx + 2u] : nullptr;
    const Value *a3 = (idx + 3u < 6u) ? extras[idx + 3u] : nullptr;
    const Value *a4 = (idx + 4u < 6u) ? extras[idx + 4u] : nullptr;
    if (a4 && !a4->isEmpty())
        throw Error("vitdec: too many optional arguments", 0, 0, "vitdec", "", "numkit:vitdec:nargin");

    const Value *puncV = nullptr;
    const Value *imV = nullptr;
    const Value *isV = nullptr;
    const Value *iiV = nullptr;
    const bool has1 = (a1 && !a1->isEmpty());
    const bool has2 = (a2 && !a2->isEmpty());
    const bool has3 = (a3 && !a3->isEmpty());
    if (!a0->isEmpty() && has1 && has2 && !has3) {
        imV = a0; isV = a1; iiV = a2;
    } else if (has1 && has2 && has3) {
        puncV = a0; imV = a1; isV = a2; iiV = a3;
    } else if (!has1 && !has2 && !has3) {
        puncV = a0;
    } else {
        throw Error("vitdec: invalid optional puncture/initial-state arguments",
                    0, 0, "vitdec", "", "numkit:vitdec:opts");
    }
    if (imV && mode != stem::comm::VitDecOpMode::Cont)
        throw Error("vitdec: initial state arguments are only valid in 'cont' opmode",
                    0, 0, "vitdec", "", "numkit:vitdec:initstate");

    if (!code.isEmpty() && ((!code.isNumeric() && !code.isLogical()) || code.isComplex() || !code.dims().isVector()))
        throw Error("vitdec: code must be a real numeric or logical vector", 0, 0, "vitdec", "", "numkit:vitdec:code");
    auto codeView = coerce::viewDouble(code, scratch);
    if (dt == stem::comm::VitDecType::Hard && !stem::comm::validate_binary_01(codeView))
        throw Error("vitdec: hard-decision code must contain binary 0/1 elements", 0, 0, "vitdec", "", "numkit:vitdec:hard");
    if (dt == stem::comm::VitDecType::Soft) {
        const keel::f64 maxSym = keel::as<keel::f64>((1ULL << nsdec) - 1ULL);
        if (!stem::comm::all_finite_integers_in_range(codeView, 0.0, maxSym))
            throw Error("vitdec: soft-decision code values must be integers in [0, 2^nsdec - 1]",
                        0, 0, "vitdec", "", "numkit:vitdec:soft");
    }

    keel::Array<keel::u8> puncBits(scratch.allocator());
    if (puncV && !puncV->isEmpty()) {
        if (!puncV->dims().isVector())
            throw Error("vitdec: puncture pattern must be a vector", 0, 0, "vitdec", "", "numkit:vitdec:punc");
        puncBits = toBinaryU8(*puncV, "vitdec", "numkit:vitdec:punc", scratch);
    }

    auto stepsRes = stem::comm::vitdec_num_steps(code.numel(), tb.n, puncBits.as_ref());
    if (!stepsRes.is_ok())
        throw Error("vitdec: code length does not match trellis output rate or puncture pattern",
                    0, 0, "vitdec", "", "numkit:vitdec:len");
    const keel::usize numSteps = *stepsRes;
    const keel::usize decLen = numSteps * keel::as<keel::usize>(tb.k);

    keel::Array<keel::f64> initMetric(scratch.allocator());
    keel::Array<keel::u32> initStates(scratch.allocator());
    keel::Array<keel::u32> initInputs(scratch.allocator());
    if (imV) {
        if (!imV->isNumeric() || imV->isComplex() || imV->numel() != tb.numStates ||
            !isV->isNumeric() || isV->dims().rows() != tb.numStates || isV->dims().cols() != tblenVal ||
            !iiV->isNumeric() || iiV->dims().rows() != tb.numStates || iiV->dims().cols() != tblenVal)
            throw Error("vitdec: initial metric/states/inputs dimensions do not match trellis and tblen",
                        0, 0, "vitdec", "", "numkit:vitdec:initdims");
        auto imv = coerce::viewDouble(*imV, scratch);
        auto isv = coerce::viewDouble(*isV, scratch);
        auto iiv = coerce::viewDouble(*iiV, scratch);
        if (!stem::comm::all_finite(imv) ||
            !stem::comm::all_finite_integers_in_range(isv, 0.0, keel::as<keel::f64>(tb.numStates - 1u)) ||
            !stem::comm::all_finite_integers_in_range(iiv, 0.0, keel::as<keel::f64>(tb.numInputSymbols - 1u)))
            throw Error("vitdec: initial state values are out of trellis range",
                        0, 0, "vitdec", "", "numkit:vitdec:initvals");
        initMetric.assign(imv);
        initStates.resize_uninit(tb.numStates * tblenVal);
        initInputs.resize_uninit(tb.numStates * tblenVal);
        keel::vmath::convert(isv, initStates.as_mut_ref());
        keel::vmath::convert(iiv, initInputs.as_mut_ref());
    }

    const bool wantState = (outs.size() > 1u);
    keel::Array<keel::u8> outBits(decLen, 0u, scratch.allocator());
    keel::Array<keel::f64> finMetric(wantState ? tb.numStates : 0u, 0.0, scratch.allocator());
    keel::Array<keel::u32> finStates(wantState ? tb.numStates * tblenVal : 0u, 0u, scratch.allocator());
    keel::Array<keel::u32> finInputs(wantState ? tb.numStates * tblenVal : 0u, 0u, scratch.allocator());

    detail::throwIfErr(
        stem::comm::vitdec_ex(
            codeView,
            keel::MatRef<keel::u32>(tb.nextStates.as_ref(), tb.numStates, tb.numInputSymbols),
            keel::MatRef<keel::u32>(tb.outputs.as_ref(), tb.numStates, tb.numInputSymbols),
            tb.k, tb.n, tblenVal, mode, dt, nsdec, puncBits.as_ref(),
            initMetric.as_ref(),
            keel::MatRef<keel::u32>(initStates.as_ref(), imV ? tb.numStates : 0u, imV ? tblenVal : 0u),
            keel::MatRef<keel::u32>(initInputs.as_ref(), imV ? tb.numStates : 0u, imV ? tblenVal : 0u),
            outBits.as_mut_ref(),
            finMetric.as_mut_ref(),
            keel::MutMatRef<keel::u32>(finStates.as_mut_ref(), wantState ? tb.numStates : 0u, wantState ? tblenVal : 0u),
            keel::MutMatRef<keel::u32>(finInputs.as_mut_ref(), wantState ? tb.numStates : 0u, wantState ? tblenVal : 0u),
            scratch.allocator()),
        "vitdec", "numkit:vitdec:invalid", "vitdec: decoding failed");

    const bool col = (code.dims().cols() == 1u && code.dims().rows() > 1u);
    if (!outs.empty()) outs[0] = numkit::fromVectorDouble(outBits.as_ref(), !col, mr);
    if (outs.size() >= 2u) outs[1] = fromRow(finMetric.as_ref(), mr);
    if (outs.size() >= 3u)
        outs[2] = u32MatToValue(keel::MatRef<keel::u32>(finStates.as_ref(), tb.numStates, tblenVal), mr);
    if (outs.size() >= 4u)
        outs[3] = u32MatToValue(keel::MatRef<keel::u32>(finInputs.as_ref(), tb.numStates, tblenVal), mr);
}

void istrellis(const Value &trellis, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::String errMsg;
    const bool ok = checkTrellisDetail(trellis, scratch.allocator(), nullptr, &errMsg);
    if (!outs.empty()) outs[0] = Value::logicalScalar(ok, mr);
    if (outs.size() >= 2u)
        outs[1] = ok ? Value::matrix(0u, 0u, ValueType::CHAR, mr) : Value::fromString(errMsg, mr);
}

} // namespace numkit::comm
