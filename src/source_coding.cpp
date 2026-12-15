// Source coding builtins: Huffman, arithmetic, scalar quantization, Lloyd-Max, and DPCM.

#include "comm_internal.hpp"
#include <numkit/comm.hpp>
#include <numkit/value/datatypes.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::comm {

namespace {

struct FlatDict {
    keel::Array<keel::f64> syms;
    keel::Array<keel::u32> offsets;
    keel::Array<keel::u8> bits;
};

FlatDict readHuffmanDict(const Value &dict, keel::Allocator *alloc)
{
    if (dict.dims().cols() != 2u)
        throw Error("huffman codec: dict must be K-by-2 cell", 0, 0, "huffman", "", "numkit:huffman:DictShape");
    const keel::usize k = dict.dims().rows();
    FlatDict fd{
        keel::Array<keel::f64>(k, 0.0, alloc),
        keel::Array<keel::u32>(k + 1u, 0u, alloc),
        keel::Array<keel::u8>(alloc),
    };
    cells::forEach(dict, [&](keel::usize idx, const Value &elem) {
        if (idx < k) {
            fd.syms[idx] = elem.toScalar();
            return;
        }
        const keel::usize row = idx - k;
        const keel::usize len = elem.numel();
        const keel::usize prev = fd.bits.size();
        fd.offsets[row] = keel::as<keel::u32>(prev);
        fd.bits.resize(prev + len, 0u);
        if (len > 0u) {
            if (!elem.isNumeric() && !elem.isLogical())
                throw Error("huffman codec: dict codes must be numeric", 0, 0, "huffman", "", "numkit:huffman:DictBits");
            keel::ArenaTemp tmp = keel::get_scratch(alloc);
            detail::throwIfErr(
                stem::comm::copy_huffman_digits(coerce::viewDouble(elem, tmp), {fd.bits.data() + prev, len}),
                "huffman", "numkit:huffman:DictBits",
                "huffman codec: dict code elements must be non-negative integers");
        }
    });
    fd.offsets[k] = keel::as<keel::u32>(fd.bits.size());
    return fd;
}

bool isRowVec(const Value &v) noexcept
{
    return v.dims().ndim() == 2 && v.dims().rows() == 1u && v.dims().cols() >= 1u;
}

bool parseHuffmanMinVar(const Value &v)
{
    if (v.isEmpty()) return false;
    if (!v.isText() || (v.isString() && !v.isScalar()))
        throw Error("huffmandict: variance must be 'min' or 'max'", 0, 0, "huffmandict", "", "numkit:huffmandict:Variance");
    const keel::String low = detail::toLowerAscii(v.toString());
    if (low == "max") return false;
    if (low == "min") return true;
    throw Error("huffmandict: variance must be 'min' or 'max'", 0, 0, "huffmandict", "", "numkit:huffmandict:Variance");
}

} // namespace

void huffmandict(const Value &symbols, const Value &probs, const Value &arg3, const Value &arg4,
                 keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::usize k = symbols.numel();
    if (k == 0u) throw Error("huffmandict: symbols must be non-empty", 0, 0, "huffmandict", "", "numkit:huffmandict:Empty");
    if (probs.numel() != k) throw Error("huffmandict: probs must match length of symbols", 0, 0, "huffmandict", "", "numkit:huffmandict:LenMismatch");

    keel::usize nAry = 2u;
    bool minVar = false;
    if (arg3.isText()) {
        if (!arg4.isEmpty())
            throw Error("huffmandict: unexpected 4th argument after variance string", 0, 0, "huffmandict", "", "numkit:huffmandict:Variance");
        minVar = parseHuffmanMinVar(arg3);
    } else {
        if (!arg3.isEmpty()) {
            const keel::i32 nVal = argcheck::expectedPositiveInteger(
                argcheck::expectedReal(arg3, 3, "n", "huffmandict"), 3, "n", "huffmandict");
            if (nVal < 2)
                throw Error("huffmandict: n-ary radix N must be >= 2", 0, 0, "huffmandict", "", "numkit:huffmandict:Radix");
            nAry = keel::as<keel::usize>(nVal);
        }
        minVar = parseHuffmanMinVar(arg4);
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto pv = coerce::viewDouble(probs, scratch);
    const auto sv = coerce::viewDouble(symbols, scratch);
    const auto pErr = stem::comm::huffman_validate_probs(pv);
    if (!pErr.is_ok()) {
        if (pErr == keel::ErrorCode::InvalidArgument)
            throw Error("huffmandict: probabilities must lie in [0, 1]", 0, 0, "huffmandict", "", "numkit:huffmandict:InvalidProb");
        throw Error("huffmandict: probabilities must sum to 1", 0, 0, "huffmandict", "", "numkit:huffmandict:InvalidProbSum");
    }

    auto hdRes = stem::comm::huffman_dict_ex(pv, nAry, minVar, scratch.allocator());
    if (!hdRes.is_ok())
        throw Error("huffmandict: invalid probabilities", 0, 0, "huffmandict", "", "numkit:huffmandict:InvalidProb");
    const auto &hd = *hdRes;

    Value dict = cells::fromGrid(k, 2u, mr, [&](keel::usize r, keel::usize c) -> Value {
        if (c == 0u) return Value::scalar(sv[r], mr);
        const keel::usize beg = keel::as<keel::usize>(hd.offsets[r]);
        const keel::usize len = keel::as<keel::usize>(hd.offsets[r + 1u]) - beg;
        return numkit::fromVectorDouble(hd.bits.as_ref().slice(beg, len), true, mr);
    });
    if (!outs.empty()) outs[0] = keel::move(dict);
    if (outs.size() >= 2u) outs[1] = Value::scalar(hd.avg_len, mr);
}

Value huffmanenco(const Value &sig, const Value &dict, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const FlatDict fd = readHuffmanDict(dict, scratch.allocator());
    const keel::usize n = sig.numel();
    keel::Array<keel::usize> symIdx(n, 0u, scratch.allocator());
    if (n > 0u) {
        detail::throwIfErr(
            stem::comm::huffman_map_symbols(coerce::viewDouble(sig, scratch), fd.syms.as_ref(), symIdx.as_mut_ref()),
            "huffmanenco", "numkit:huffmanenco:UnknownSym", "huffmanenco: symbol not in dict");
    }
    auto encRes = stem::comm::huffman_encode(symIdx.as_ref(), fd.offsets.as_ref(), fd.bits.as_ref(), scratch.allocator());
    if (!encRes.is_ok()) throw Error("huffmanenco: failed to encode symbols", 0, 0, "huffmanenco", "", "numkit:huffmanenco:Encode");
    return numkit::fromVectorDouble(encRes->as_ref(), isRowVec(sig), mr);
}

Value huffmandeco(const Value &comp, const Value &dict, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const FlatDict fd = readHuffmanDict(dict, scratch.allocator());
    const keel::usize n = comp.numel();
    keel::Array<keel::u8> bvec(n, 0u, scratch.allocator());
    if (n > 0u) {
        if (!comp.isNumeric() && !comp.isLogical())
            throw Error("huffmandeco: encoded sequence must be numeric", 0, 0, "huffmandeco", "", "numkit:huffmandeco:NonBit");
        detail::throwIfErr(
            stem::comm::copy_huffman_digits(coerce::viewDouble(comp, scratch), bvec.as_mut_ref()),
            "huffmandeco", "numkit:huffmandeco:NonBit",
            "huffmandeco: input elements must be non-negative integers");
    }
    auto symsRes = stem::comm::huffman_decode(bvec.as_ref(), fd.offsets.as_ref(), fd.bits.as_ref(), scratch.allocator());
    if (!symsRes.is_ok())
        throw Error("huffmandeco: bit stream cannot be decoded with this dictionary", 0, 0, "huffmandeco", "", "numkit:huffmandeco:Decode");
    const auto &sidx = *symsRes;
    const keel::usize m = sidx.size();
    const bool row = isRowVec(comp);
    Value out = (m == 0u) ? Value::matrix(row ? 1u : 0u, row ? 0u : 1u, ValueType::DOUBLE, mr)
                          : Value::matrixUninit(row ? 1u : m, row ? m : 1u, ValueType::DOUBLE, mr);
    if (m > 0u) {
        keel::discard(stem::comm::huffman_unmap_symbols(sidx.as_ref(), fd.syms.as_ref(), {out.dataMut<keel::f64>(), m}));
    }
    return out;
}

Value arithenco(const Value &seq, const Value &counts, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::u64> cnt(counts.numel(), 0ULL, scratch.allocator());
    if (!coerce::tryCopyPositiveU64(counts, cnt.as_mut_ref()) || cnt.empty())
        throw Error("arithenco: counts must be non-empty positive integers", 0, 0, "arithenco", "", "numkit:arithenco:Counts");
    const keel::usize nSeq = seq.numel();
    keel::Array<keel::usize> svec(nSeq, 0u, scratch.allocator());
    if (nSeq > 0u && !coerce::tryCopyIndices1BasedTo0Based(seq, svec.as_mut_ref(), cnt.size()))
        throw Error("arithenco: symbol out of range [1, length(counts)]", 0, 0, "arithenco", "", "numkit:arithenco:Sym");
    auto bitsRes = stem::comm::arith_encode(svec.as_ref(), cnt.as_ref(), scratch.allocator());
    if (!bitsRes.is_ok()) throw Error("arithenco: failed to encode sequence", 0, 0, "arithenco", "", "numkit:arithenco:Encode");
    return numkit::fromVectorDouble(bitsRes->as_ref(), isRowVec(seq), mr);
}

Value arithdeco(const Value &code, const Value &counts, const Value &len, keel::Allocator *mr)
{
    const keel::usize outLen = keel::as<keel::usize>(argcheck::expectedPositiveInteger(
        argcheck::expectedReal(len, 3, "len", "arithdeco"), 3, "len", "arithdeco"));
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::u64> cnt(counts.numel(), 0ULL, scratch.allocator());
    if (!coerce::tryCopyPositiveU64(counts, cnt.as_mut_ref()) || cnt.empty())
        throw Error("arithdeco: counts must be positive integers", 0, 0, "arithdeco", "", "numkit:arithenco:Counts");
    const keel::usize minWord = stem::comm::arith_min_word_len(cnt.as_ref());
    if (code.numel() < minWord)
        throw Error("arithdeco: code shorter than required word length", 0, 0, "arithdeco", "", "numkit:arithdeco:Short");
    keel::Array<keel::u8> cbits(code.numel(), 0u, scratch.allocator());
    if (!coerce::tryCopyBits01(code, cbits.as_mut_ref()))
        throw Error("arithdeco: code bits must be 0 or 1", 0, 0, "arithdeco", "", "numkit:arithdeco:NonBit");
    keel::Array<keel::usize> seqIdx(outLen, 0u, scratch.allocator());
    detail::throwIfErr(
        stem::comm::arith_decode(cbits.as_ref(), cnt.as_ref(), outLen, seqIdx.as_mut_ref(), scratch.allocator()),
        "arithdeco", "numkit:arithdeco:Decode", "arithdeco: decoding failed");
    const bool row = isRowVec(code);
    Value out = Value::matrixUninit(row ? 1u : outLen, row ? outLen : 1u, ValueType::DOUBLE, mr);
    if (outLen > 0u) {
        keel::vmath::convert(seqIdx.as_ref(), keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), outLen));
        keel::Array<keel::f64> ones(outLen, 1.0, scratch.allocator());
        keel::vmath::add(keel::ArrayRef<keel::f64>(out.data<keel::f64>(), outLen), ones.as_ref(),
                         keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), outLen));
    }
    return out;
}

void quantiz(const Value &sig, const Value &partition, const Value &codebook,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::usize n = sig.numel();
    const bool row = isRowVec(sig);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto partView = coerce::viewDouble(partition, scratch);
    if (!stem::comm::is_strictly_increasing(partView))
        throw Error("quantiz: partition must be strictly increasing", 0, 0, "quantiz", "", "numkit:quantiz:invalidPartition");
    keel::Array<keel::usize> idx(n, 0u, scratch.allocator());

    if (outs.size() <= 1u && codebook.isEmpty()) {
        keel::discard(stem::comm::quantiz_index(coerce::viewDouble(sig, scratch), partView, idx.as_mut_ref()));
        if (!outs.empty()) outs[0] = numkit::fromVectorDouble(idx.as_ref(), row, mr);
        return;
    }
    if (codebook.isEmpty())
        throw Error("quantiz: codebook required for quantv/distor outputs", 0, 0, "quantiz", "", "numkit:quantiz:fewInputs");
    if (codebook.numel() != partition.numel() + 1u)
        throw Error("quantiz: length(codebook) must equal length(partition) + 1", 0, 0, "quantiz", "", "numkit:quantiz:invalidCodebook");

    const bool cbRow = isRowVec(codebook);
    Value quantv = (n == 0u) ? Value::matrix(cbRow ? 1u : 0u, cbRow ? 0u : 1u, ValueType::DOUBLE, mr)
                             : Value::matrixUninit(cbRow ? 1u : n, cbRow ? n : 1u, ValueType::DOUBLE, mr);
    const auto distRes = stem::comm::quantiz(
        coerce::viewDouble(sig, scratch), partView, coerce::viewDouble(codebook, scratch),
        idx.as_mut_ref(), {quantv.dataMut<keel::f64>(), n});
    const keel::f64 distor = distRes.is_ok() ? *distRes : keel::Limits<keel::f64>::quiet_nan();
    if (!outs.empty()) outs[0] = numkit::fromVectorDouble(idx.as_ref(), row, mr);
    if (outs.size() >= 2u) outs[1] = keel::move(quantv);
    if (outs.size() >= 3u) outs[2] = Value::scalar(distor, mr);
}

void lloyds(const Value &training, const Value &initCodebook, const Value &tol, const Value &,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!training.isNumeric() || training.numel() == 0u || !training.dims().isVector())
        throw Error("lloyds: training set must be a non-empty vector", 0, 0, "lloyds", "", "numkit:lloyds:InvalidTRAINING_SET");
    const keel::f64 tolVal = !tol.isEmpty() ? tol.toScalar() : 1e-7;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto tv = coerce::viewDouble(training, scratch);
    if (!stem::comm::has_positive_range(tv))
        throw Error("lloyds: training set must span a positive range", 0, 0, "lloyds", "", "numkit:lloyds:InvalidTRAINING_SET");
    if (initCodebook.numel() == 0u)
        throw Error("lloyds: ini_codebook must have at least 1 entry", 0, 0, "lloyds", "", "numkit:lloyds:InvalidINI_CODEBOOK");

    keel::Result<stem::comm::LloydsResult> llRes = keel::ErrorCode::InvalidArgument;
    if (initCodebook.numel() == 1u) {
        const keel::i64 k = keel::as<keel::i64>(keel::floor(initCodebook.toScalar()));
        if (k < 1) throw Error("lloyds: ini_codebook count must be positive", 0, 0, "lloyds", "", "numkit:lloyds:NonPositiveINI_CODEBOOK");
        llRes = stem::comm::lloyds(tv, keel::as<keel::usize>(k), tolVal, scratch.allocator());
    } else {
        llRes = stem::comm::lloyds(tv, coerce::viewDouble(initCodebook, scratch), tolVal, scratch.allocator());
    }
    if (!llRes.is_ok())
        throw Error("lloyds: invalid initial codebook or parameters", 0, 0, "lloyds", "", "numkit:lloyds:InvalidINI_CODEBOOK");
    const auto &res = *llRes;
    if (!outs.empty()) outs[0] = fromRow(res.partition.as_ref(), mr);
    if (outs.size() >= 2u) outs[1] = fromRow(res.codebook.as_ref(), mr);
    if (outs.size() >= 3u) outs[2] = Value::scalar(res.distortion, mr);
    if (outs.size() >= 4u) outs[3] = Value::scalar(res.rel_distortion, mr);
}

void dpcmenco(const Value &sig, const Value &codebook, const Value &partition, const Value &predictor,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (codebook.numel() != partition.numel() + 1u)
        throw Error("dpcmenco: length(codebook) must equal length(partition) + 1", 0, 0, "dpcmenco", "", "numkit:dpcmenco:InvalidPartitionSize");
    if (predictor.numel() < 2u)
        throw Error("dpcm: predictor must have at least 2 elements", 0, 0, "dpcm", "", "numkit:dpcm:InvalidPredictor");
    const keel::usize n = sig.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::usize> idx(n, 0u, scratch.allocator());
    Value qerr = (n == 0u) ? Value::matrix(1u, 0u, ValueType::DOUBLE, mr)
                           : Value::matrixUninit(1u, n, ValueType::DOUBLE, mr);
    keel::discard(stem::comm::dpcm_encode(coerce::viewDouble(sig, scratch), coerce::viewDouble(codebook, scratch),
                                  coerce::viewDouble(partition, scratch), coerce::viewDouble(predictor, scratch),
                                  idx.as_mut_ref(), {qerr.dataMut<keel::f64>(), n}, scratch.allocator()));
    if (!outs.empty()) outs[0] = numkit::fromVectorDouble(idx.as_ref(), true, mr);
    if (outs.size() >= 2u) outs[1] = keel::move(qerr);
}

void dpcmdeco(const Value &indx, const Value &codebook, const Value &predictor,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (predictor.numel() < 2u)
        throw Error("dpcm: predictor must have at least 2 elements", 0, 0, "dpcm", "", "numkit:dpcm:InvalidPredictor");
    const keel::usize n = indx.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::usize> iv(n, 0u, scratch.allocator());
    if (n > 0u) {
        detail::throwIfErr(
            stem::comm::dpcm_validate_indices(coerce::viewDouble(indx, scratch), codebook.numel(), iv.as_mut_ref()),
            "dpcmdeco", "numkit:dpcmdeco:OutOfRange", "dpcmdeco: index out of codebook range");
    }
    const bool row = isRowVec(indx);
    Value sig = Value::matrix(row ? 1u : n, row ? n : 1u, ValueType::DOUBLE, mr);
    Value qerr = Value::matrix(row ? 1u : n, row ? n : 1u, ValueType::DOUBLE, mr);
    if (n > 0u) {
        keel::discard(stem::comm::dpcm_decode(iv.as_ref(), coerce::viewDouble(codebook, scratch), coerce::viewDouble(predictor, scratch),
                                      {sig.dataMut<keel::f64>(), n}, {qerr.dataMut<keel::f64>(), n}, scratch.allocator()));
    }
    if (!outs.empty()) outs[0] = keel::move(sig);
    if (outs.size() >= 2u) outs[1] = keel::move(qerr);
}

void dpcmopt(const Value &training, const Value &ord, const Value &ini,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!training.isNumeric() || !training.dims().isVector())
        throw Error("dpcmopt: training set must be a vector", 0, 0, "dpcmopt", "", "numkit:dpcmopt:InvalidInput");
    const keel::i32 ordVal = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(ord, 2, "ord", "dpcmopt"), 2, "ord", "dpcmopt");
    if (ini.isEmpty() && outs.size() > 1u)
        throw Error("dpcmopt: ini_codebook required for codebook/partition outputs", 0, 0, "dpcmopt", "", "numkit:dpcmopt:NeedIniCodebook");
    const keel::usize n = training.numel();
    if (n < keel::as<keel::usize>(ordVal) + 3u)
        throw Error("The size of the training set is not large enough for the given predictor order.", 0, 0, "dpcmopt", "", "numkit:dpcmopt:InvalidInput");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(training, scratch);
    keel::Result<stem::comm::DpcmOptResult> optRes = keel::ErrorCode::InvalidArgument;
    if (ini.isEmpty()) {
        optRes = stem::comm::dpcm_opt(xv, ordVal, scratch.allocator());
    } else if (ini.numel() == 1u) {
        const keel::i64 k = keel::as<keel::i64>(keel::floor(ini.toScalar()));
        if (k < 1) throw Error("lloyds: ini_codebook count must be positive", 0, 0, "lloyds", "", "numkit:lloyds:NonPositiveINI_CODEBOOK");
        optRes = stem::comm::dpcm_opt(xv, ordVal, keel::as<keel::usize>(k), scratch.allocator());
    } else {
        optRes = stem::comm::dpcm_opt(xv, ordVal, coerce::viewDouble(ini, scratch), scratch.allocator());
    }
    if (!optRes.is_ok()) throw Error("lloyds: training set must span a positive range", 0, 0, "lloyds", "", "numkit:lloyds:InvalidTRAINING_SET");
    const auto &res = *optRes;
    if (!outs.empty()) outs[0] = fromRow(res.predictor.as_ref(), mr);
    if (outs.size() >= 2u) outs[1] = fromRow(res.codebook.as_ref(), mr);
    if (outs.size() >= 3u) outs[2] = fromRow(res.partition.as_ref(), mr);
}

} // namespace numkit::comm
