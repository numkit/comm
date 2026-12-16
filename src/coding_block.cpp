// Linear block coding builtins: gen2par, syndtable, hammgen, cyclpoly, cyclgen, encode, decode.

#include "comm_internal.hpp"
#include <numkit/comm.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::comm {

namespace {

void parseCodingMethod(keel::StringRef method, keel::String &base, bool &decimal, keel::StringRef who)
{
    const keel::String m = detail::toLowerAscii(method);
    decimal = m.contains("decimal");
    if (m.starts_with("hamming")) base.assign("hamming");
    else if (m.starts_with("linear")) base.assign("linear");
    else if (m.starts_with("cyclic")) base.assign("cyclic");
    else throw Error(keel::format("{}: unknown coding method '{}'", who, method),
                     0, 0, who, "", keel::format("numkit:{}:method", who));
}

void buildCodeMatrices(keel::StringRef base, keel::i64 n, keel::i64 k, const Value &opt, keel::StringRef who,
                       keel::Array<keel::u8> &genCol, keel::Array<keel::u8> &hCol, keel::Allocator *alloc)
{
    if (base == "hamming") {
        const keel::i64 m = n - k;
        if (((1LL << m) - 1LL) != n)
            throw Error(keel::format("{}: N and K do not form a Hamming code (2^(N-K)-1 must equal N)", who),
                        0, 0, who, "", keel::format("numkit:{}:nklen", who));
        auto [hV, gV] = hammgen<2u>(Value::scalar(keel::as<keel::f64>(m), alloc), opt, alloc);
        hCol = coerce::toLogicalArray(hV, alloc);
        genCol = coerce::toLogicalArray(gV, alloc);
        return;
    }
    if (base == "linear") {
        if (opt.isEmpty())
            throw Error(keel::format("{}: the linear method requires a generator matrix", who),
                        0, 0, who, "", keel::format("numkit:{}:genmat", who));
        if (keel::as<keel::i64>(opt.dims().rows()) != k || keel::as<keel::i64>(opt.dims().cols()) != n)
            throw Error(keel::format("{}: generator matrix must be K x N", who),
                        0, 0, who, "", keel::format("numkit:{}:gendims", who));
        genCol = coerce::toLogicalArray(opt, alloc);
        const keel::usize ku = keel::as<keel::usize>(k), nu = keel::as<keel::usize>(n);
        hCol.resize((nu - ku) * nu, 0u);
        const auto err = stem::comm::gen2par(
            keel::MatRef<keel::u8>(genCol.as_ref(), ku, nu),
            keel::MutMatRef<keel::u8>(hCol.as_mut_ref(), nu - ku, nu));
        if (!err.is_ok())
            throw Error(keel::format("{}: neither first nor last r columns form an identity matrix", who),
                        0, 0, who, "", keel::format("numkit:{}:notsystematic", who));
        return;
    }
    Value gp = opt;
    if (opt.isEmpty()) {
        gp = cyclpoly(Value::scalar(keel::as<keel::f64>(n), alloc), Value::scalar(keel::as<keel::f64>(k), alloc), Value(), alloc);
        if (gp.numel() == 0u)
            throw Error(keel::format("{}: no valid cyclic generator polynomial for (N,K)", who),
                        0, 0, who, "", keel::format("numkit:{}:genpoly", who));
    }
    auto [hV, gV] = cyclgen<2u>(Value::scalar(keel::as<keel::f64>(n), alloc), gp, Value::fromString("system", alloc), alloc);
    genCol = coerce::toLogicalArray(gV, alloc);
    hCol = coerce::toLogicalArray(hV, alloc);
}

} // namespace

Value gen2par(const Value &mat, keel::Allocator *mr)
{
    const keel::usize r = mat.dims().rows(), c = mat.dims().cols();
    if (r == 0u || c == 0u || r >= c)
        throw Error("gen2par: input must be r x c with r < c", 0, 0, "gen2par", "", "numkit:gen2par:shape");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto bits = coerce::toLogicalArray(mat, scratch.allocator());
    keel::Array<keel::u8> outBits((c - r) * c, 0u, scratch.allocator());
    detail::throwIfErr(
        stem::comm::gen2par(keel::MatRef<keel::u8>(bits.as_ref(), r, c),
                            keel::MutMatRef<keel::u8>(outBits.as_mut_ref(), c - r, c)),
        "gen2par", "numkit:gen2par:notsystematic",
        "gen2par: neither the first nor the last r columns form an identity matrix (input not systematic)");
    return fromBuffer(Dims{c - r, c}, outBits.as_ref(), ValueType::DOUBLE, mr);
}

Value syndtable(const Value &h, keel::Allocator *mr)
{
    const keel::usize nk = h.dims().rows(), n = h.dims().cols();
    if (nk == 0u || n == 0u)
        throw Error("syndtable: H must be a nonempty (n-k) x n parity-check matrix", 0, 0, "syndtable", "", "numkit:syndtable:empty");
    if (nk > 24u)
        throw Error("syndtable: n-k too large (table would be 2^(n-k) rows)", 0, 0, "syndtable", "", "numkit:syndtable:size");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if ((!h.isNumeric() && !h.isLogical()) || h.isComplex() ||
        !stem::comm::validate_binary_01(coerce::viewDouble(h, scratch)))
        throw Error("syndtable: H must contain only binary 0 and 1 values", 0, 0, "syndtable", "", "numkit:syndtable:nonbin");
    const auto hBits = coerce::toLogicalArray(h, scratch.allocator());
    const keel::usize m = keel::usize{1} << nk;
    keel::Array<keel::u8> tbl(m * n, 0u, scratch.allocator());
    keel::discard(stem::comm::syndtable(keel::MatRef<keel::u8>(hBits.as_ref(), nk, n),
                                keel::MutMatRef<keel::u8>(tbl.as_mut_ref(), m, n), scratch.allocator()));
    return fromBuffer(Dims{m, n}, tbl.as_ref(), ValueType::DOUBLE, mr);
}

void hammgen(const Value &m, const Value &poly, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i64 mVal = keel::as<keel::i64>(m.toScalar());
    if (mVal < 2) throw Error("hammgen: M must be an integer >= 2", 0, 0, "hammgen", "", "numkit:hammgen:M");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::u64 pmask = 0ULL;
    if (poly.isEmpty()) {
        pmask = stem::comm::default_prim_poly(keel::as<keel::i32>(mVal));
        if (pmask == 0ULL) throw Error("hammgen: M out of supported range [2,16]", 0, 0, "hammgen", "", "numkit:hammgen:range");
    } else {
        if (keel::as<keel::i64>(poly.numel()) != mVal + 1)
            throw Error("hammgen: P must be a binary row of length M+1", 0, 0, "hammgen", "", "numkit:hammgen:P");
        const auto maskRes = stem::comm::pack_prim_poly_mask(coerce::viewDouble(poly, scratch), keel::as<keel::i32>(mVal));
        if (!maskRes.is_ok())
            throw Error("hammgen: P must have nonzero constant and degree-M terms", 0, 0, "hammgen", "", "numkit:hammgen:P");
        pmask = *maskRes;
    }

    auto bmRes = stem::comm::hammgen(keel::as<keel::i32>(mVal), pmask, scratch.allocator());
    if (!bmRes.is_ok()) throw Error("hammgen: P must be a valid primitive polynomial", 0, 0, "hammgen", "", "numkit:hammgen:P");
    const auto &bm = *bmRes;
    if (!outs.empty()) outs[0] = fromBuffer(Dims{keel::as<keel::usize>(mVal), bm.n}, bm.h.as_ref(), ValueType::DOUBLE, mr);
    if (outs.size() >= 2u) outs[1] = fromBuffer(Dims{bm.k, bm.n}, bm.g.as_ref(), ValueType::DOUBLE, mr);
    if (outs.size() >= 3u) outs[2] = Value::scalar(keel::as<keel::f64>(bm.n), mr);
    if (outs.size() >= 4u) outs[3] = Value::scalar(keel::as<keel::f64>(bm.k), mr);
}

Value cyclpoly(const Value &n, const Value &k, const Value &opt, keel::Allocator *mr)
{
    const keel::i64 nVal = keel::as<keel::i64>(n.toScalar());
    const keel::i64 kVal = keel::as<keel::i64>(k.toScalar());
    if (nVal < 1) throw Error("cyclpoly: N must be a positive integer", 0, 0, "cyclpoly", "", "numkit:cyclpoly:N");
    if (kVal < 1 || kVal > nVal) throw Error("cyclpoly: K must satisfy 1 <= K <= N", 0, 0, "cyclpoly", "", "numkit:cyclpoly:K");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Result<stem::comm::CyclPolyResult> cpRes = keel::ErrorCode::InvalidArgument;
    if (!opt.isEmpty() && !opt.isText()) {
        const keel::i32 weight = argcheck::expectedPositiveInteger(
            argcheck::expectedReal(opt, 3, "opt", "cyclpoly"), 3, "opt", "cyclpoly");
        cpRes = stem::comm::cyclpoly_weight(
            keel::as<keel::i32>(nVal), keel::as<keel::i32>(kVal), weight, scratch.allocator());
    } else {
        const keel::String o = opt.isText() ? detail::toLowerAscii(opt.toString()) : keel::String();
        stem::comm::CyclPolyMode mode = stem::comm::CyclPolyMode::All;
        if (o.empty()) mode = stem::comm::CyclPolyMode::First;
        else if (o.starts_with("mi")) mode = stem::comm::CyclPolyMode::Min;
        else if (o.starts_with("ma")) mode = stem::comm::CyclPolyMode::Max;
        cpRes = stem::comm::cyclpoly(
            keel::as<keel::i32>(nVal), keel::as<keel::i32>(kVal), mode, scratch.allocator());
    }
    if (!cpRes.is_ok() || cpRes->num_polys == 0u) return Value::matrix(0, 0, ValueType::DOUBLE, mr);
    return fromBuffer(Dims{cpRes->num_polys, cpRes->poly_len}, cpRes->polys.as_ref(), ValueType::DOUBLE, mr);
}

void cyclgen(const Value &n, const Value &poly, const Value &opt, keel::MutArrayRef<Value> outs,
             keel::Allocator *mr)
{
    const keel::i64 nVal = keel::as<keel::i64>(n.toScalar());
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::usize nel = poly.numel();
    keel::Array<keel::u8> p(nel, 0u, scratch.allocator());
    const auto degRes = stem::comm::parse_cyclgen_poly(coerce::viewDouble(poly, scratch), p.as_mut_ref());
    if (!degRes.is_ok() || *degRes < 1)
        throw Error("cyclgen: generator polynomial must have degree >= 1", 0, 0, "cyclgen", "", "numkit:cyclgen:P");
    if (nVal - *degRes < 1)
        throw Error("cyclgen: N must exceed the generator polynomial degree", 0, 0, "cyclgen", "", "numkit:cyclgen:N");

    const bool systematic = !(opt.isText() && detail::toLowerAscii(opt.toString()).contains("no"));
    auto bmRes = stem::comm::cyclgen(keel::as<keel::i32>(nVal), p.as_ref(), systematic, scratch.allocator());
    if (!bmRes.is_ok()) throw Error("cyclgen: generator polynomial must divide x^N - 1", 0, 0, "cyclgen", "", "numkit:cyclgen:P2");
    const auto &bm = *bmRes;
    if (!outs.empty()) outs[0] = fromBuffer(Dims{bm.n - bm.k, bm.n}, bm.h.as_ref(), ValueType::DOUBLE, mr);
    if (outs.size() >= 2u) outs[1] = fromBuffer(Dims{bm.k, bm.n}, bm.g.as_ref(), ValueType::DOUBLE, mr);
    if (outs.size() >= 3u) outs[2] = Value::scalar(keel::as<keel::f64>(bm.k), mr);
}

void encode(const Value &msg, const Value &n, const Value &k, const Value &method, const Value &opt,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i64 nVal = keel::as<keel::i64>(n.toScalar()), kVal = keel::as<keel::i64>(k.toScalar());
    if (nVal < 1) throw Error("encode: N must be a positive integer", 0, 0, "encode", "", "numkit:encode:N");
    if (kVal < 1) throw Error("encode: K must be a positive integer", 0, 0, "encode", "", "numkit:encode:K");
    if (nVal <= kVal) throw Error("encode: N must exceed K", 0, 0, "encode", "", "numkit:encode:nlek");

    keel::String base;
    bool decimal = false;
    parseCodingMethod(method.isText() ? method.toString() : keel::String("hamming/binary"), base, decimal, "encode");

    const keel::usize r = msg.dims().rows(), c = msg.dims().cols(), nel = msg.numel();
    const bool isVec = (r == 1u || c == 1u), isRow = isVec && (r == 1u);
    const keel::usize kU = keel::as<keel::usize>(kVal), nU = keel::as<keel::usize>(nVal);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto mv = coerce::viewDouble(msg, scratch);
    keel::Array<keel::u8> msgWords(scratch.allocator());
    keel::usize numWords = 0u;
    keel::i64 added = 0;
    keel::i32 typeFlag = 0;

    if (decimal) {
        typeFlag = 1;
        if (!isVec) throw Error("encode: message must be a vector for the decimal format", 0, 0, "encode", "", "numkit:encode:msgvec");
        numWords = nel;
        msgWords.resize(numWords * kU, 0u);
        detail::throwIfErr(
            stem::comm::pack_block_words_decimal(mv, kU, keel::MutMatRef<keel::u8>(msgWords.as_mut_ref(), numWords, kU)),
            "encode", "numkit:encode:msgint", "encode: decimal message entries must be integers in [0, 2^K-1]");
    } else {
        if (!stem::comm::validate_binary_01(mv))
            throw Error("encode: binary message must contain only 0s and 1s", 0, 0, "encode", "", "numkit:encode:bin");
        if (isVec) {
            typeFlag = 2;
            added = keel::as<keel::i64>(nel % kU);
            if (added) added = kVal - added;
            numWords = (nel + keel::as<keel::usize>(added)) / kU;
            msgWords.resize(numWords * kU, 0u);
            keel::discard(stem::comm::pack_block_words_binary_vec(mv, kU, keel::MutMatRef<keel::u8>(msgWords.as_mut_ref(), numWords, kU)));
        } else {
            if (keel::as<keel::i64>(c) != kVal)
                throw Error("encode: message matrix must have K columns", 0, 0, "encode", "", "numkit:encode:cols");
            numWords = r;
            msgWords = coerce::toLogicalArray(msg, scratch.allocator());
        }
    }

    keel::Array<keel::u8> genCol(scratch.allocator()), hCol(scratch.allocator());
    buildCodeMatrices(base, nVal, kVal, opt, "encode", genCol, hCol, scratch.allocator());
    keel::Array<keel::u8> codeWords(numWords * nU, 0u, scratch.allocator());
    if (numWords > 0u) {
        keel::discard(stem::comm::block_encode(keel::MatRef<keel::u8>(msgWords.as_ref(), numWords, kU),
                                       keel::MatRef<keel::u8>(genCol.as_ref(), kU, nU),
                                       keel::MutMatRef<keel::u8>(codeWords.as_mut_ref(), numWords, nU)));
    }

    Value codeOut;
    if (typeFlag == 1) {
        codeOut = isRow ? Value::matrix(1, numWords, ValueType::DOUBLE, mr) : Value::matrix(numWords, 1, ValueType::DOUBLE, mr);
        keel::discard(stem::comm::unpack_block_words_decimal(keel::MatRef<keel::u8>(codeWords.as_ref(), numWords, nU),
                                                     {codeOut.dataMut<keel::f64>(), numWords}));
    } else if (typeFlag == 2) {
        const keel::usize lenOut = numWords * nU;
        codeOut = isRow ? Value::matrix(1, lenOut, ValueType::DOUBLE, mr) : Value::matrix(lenOut, 1, ValueType::DOUBLE, mr);
        keel::discard(stem::comm::unpack_block_words_binary_vec(keel::MatRef<keel::u8>(codeWords.as_ref(), numWords, nU),
                                                        {codeOut.dataMut<keel::f64>(), lenOut}));
    } else {
        codeOut = fromBuffer(Dims{numWords, nU}, codeWords.as_ref(), ValueType::DOUBLE, mr);
    }
    if (!outs.empty()) outs[0] = keel::move(codeOut);
    if (outs.size() >= 2u) outs[1] = Value::scalar(keel::as<keel::f64>(added), mr);
}

void decode(const Value &code, const Value &n, const Value &k, const Value &method, const Value &opt,
            const Value &, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::i64 nVal = keel::as<keel::i64>(n.toScalar()), kVal = keel::as<keel::i64>(k.toScalar());
    if (nVal < 1) throw Error("decode: N must be a positive integer", 0, 0, "decode", "", "numkit:decode:N");
    if (kVal < 1) throw Error("decode: K must be a positive integer", 0, 0, "decode", "", "numkit:decode:K");
    if (nVal <= kVal) throw Error("decode: N must exceed K", 0, 0, "decode", "", "numkit:decode:nlek");

    keel::String base;
    bool decimal = false;
    parseCodingMethod(method.isText() ? method.toString() : keel::String("hamming/binary"), base, decimal, "decode");

    const keel::usize r = code.dims().rows(), c = code.dims().cols(), nel = code.numel();
    const bool isVec = (r == 1u || c == 1u), isRow = isVec && (r == 1u);
    const keel::usize kU = keel::as<keel::usize>(kVal), nU = keel::as<keel::usize>(nVal);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto cv = coerce::viewDouble(code, scratch);
    keel::Array<keel::u8> codeWords(scratch.allocator());
    keel::usize numWords = 0u;
    keel::i32 typeFlag = 0;

    if (decimal) {
        typeFlag = 1;
        if (!isVec) throw Error("decode: code must be a vector for the decimal format", 0, 0, "decode", "", "numkit:decode:codevec");
        numWords = nel;
        codeWords.resize(numWords * nU, 0u);
        detail::throwIfErr(
            stem::comm::pack_block_words_decimal(cv, nU, keel::MutMatRef<keel::u8>(codeWords.as_mut_ref(), numWords, nU)),
            "decode", "numkit:decode:codeint", "decode: decimal code entries must be integers in [0, 2^N-1]");
    } else {
        if (!stem::comm::validate_binary_01(cv))
            throw Error("decode: binary code must contain only 0s and 1s", 0, 0, "decode", "", "numkit:decode:bin");
        if (isVec) {
            typeFlag = 2;
            const keel::usize rem = nel % nU;
            const keel::usize pad = (rem != 0u) ? (nU - rem) : 0u;
            numWords = (nel + pad) / nU;
            codeWords.resize(numWords * nU, 0u);
            keel::discard(stem::comm::pack_block_words_binary_vec(cv, nU, keel::MutMatRef<keel::u8>(codeWords.as_mut_ref(), numWords, nU)));
        } else {
            if (keel::as<keel::i64>(c) != nVal)
                throw Error("decode: code matrix must have N columns", 0, 0, "decode", "", "numkit:decode:cols");
            numWords = r;
            codeWords = coerce::toLogicalArray(code, scratch.allocator());
        }
    }

    keel::Array<keel::u8> genCol(scratch.allocator()), hCol(scratch.allocator());
    buildCodeMatrices(base, nVal, kVal, opt, "decode", genCol, hCol, scratch.allocator());
    keel::Array<keel::u8> msgWords(numWords * kU, 0u, scratch.allocator());
    keel::Array<keel::u8> corrWords(outs.size() >= 3u ? numWords * nU : 0u, 0u, scratch.allocator());
    keel::Array<keel::i32> errCnt(numWords, 0, scratch.allocator());
    const keel::MutMatRef<keel::u8> corrRef = (outs.size() >= 3u && numWords > 0u)
        ? keel::MutMatRef<keel::u8>(corrWords.as_mut_ref(), numWords, nU) : keel::MutMatRef<keel::u8>{};
    if (numWords > 0u) {
        detail::throwIfErr(
            stem::comm::block_decode_ex(keel::MatRef<keel::u8>(codeWords.as_ref(), numWords, nU),
                                        keel::MatRef<keel::u8>(genCol.as_ref(), kU, nU),
                                        keel::MatRef<keel::u8>(hCol.as_ref(), nU - kU, nU),
                                        keel::MutMatRef<keel::u8>(msgWords.as_mut_ref(), numWords, kU),
                                        errCnt.as_mut_ref(), corrRef, scratch.allocator()),
            "decode", "numkit:decode:gensys", "decode: generator matrix is not in systematic form");
    }

    auto formatWords = [&](keel::ArrayRef<keel::u8> words, keel::usize width) -> Value {
        if (typeFlag == 1) {
            Value v = isRow ? Value::matrix(1u, numWords, ValueType::DOUBLE, mr)
                            : Value::matrix(numWords, 1u, ValueType::DOUBLE, mr);
            keel::discard(stem::comm::unpack_block_words_decimal(
                keel::MatRef<keel::u8>(words, numWords, width), {v.dataMut<keel::f64>(), numWords}));
            return v;
        }
        if (typeFlag == 2) {
            const keel::usize lenOut = numWords * width;
            Value v = isRow ? Value::matrix(1u, lenOut, ValueType::DOUBLE, mr)
                            : Value::matrix(lenOut, 1u, ValueType::DOUBLE, mr);
            keel::discard(stem::comm::unpack_block_words_binary_vec(
                keel::MatRef<keel::u8>(words, numWords, width), {v.dataMut<keel::f64>(), lenOut}));
            return v;
        }
        return fromBuffer(Dims{numWords, width}, words, ValueType::DOUBLE, mr);
    };

    if (!outs.empty()) outs[0] = formatWords(msgWords.as_ref(), kU);
    if (outs.size() >= 2u) outs[1] = numkit::fromVectorDouble(errCnt.as_ref(), false, mr);
    if (outs.size() >= 3u) outs[2] = formatWords(corrWords.as_ref(), nU);
}

} // namespace numkit::comm
