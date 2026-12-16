// Discrete random-source and binary error-pattern generators (randsrc, randerr).

#include "comm_internal.hpp"
#include <numkit/comm.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::comm {

namespace {

bool parseStateOpt(const Value &stateVal, keel::StringRef fn, keel::u32 &stateOut)
{
    if (stateVal.isEmpty()) return false;
    const keel::f64 s = stateVal.toScalar();
    if (s < 0.0)
        throw Error(keel::format("{}: state must be a non-negative integer", fn),
                    0, 0, fn, "", keel::format("numkit:{}:InvalidState", fn));
    stateOut = keel::as<keel::u32>(s);
    return true;
}

} // namespace

Value randsrc(const Value &mVal, const Value &nVal, const Value &alphabetVal, const Value &stateVal,
              sys::RngContext *rng, keel::Allocator *mr)
{
    const keel::usize m = !mVal.isEmpty() ? detail::nonNegInt(mVal, 1, "m", "randsrc") : 1u;
    const keel::usize n = !nVal.isEmpty() ? detail::nonNegInt(nVal, 2, "n", "randsrc") : m;
    keel::u32 state = 0u;
    const bool haveState = parseStateOpt(stateVal, "randsrc", state);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::c64> alpha(scratch.allocator());
    keel::Array<keel::f64> cdf(scratch.allocator());
    bool isCplx = false;

    if (alphabetVal.isEmpty()) {
        alpha.resize(2u, keel::c64(0.0, 0.0));
        alpha[0] = keel::c64(-1.0, 0.0);
        alpha[1] = keel::c64(1.0, 0.0);
        cdf.resize(2u, 0.0);
        cdf[0] = 0.5;
        cdf[1] = 1.0;
    } else {
        const keel::usize r = alphabetVal.dims().rows();
        const keel::usize c = alphabetVal.dims().cols();
        if (r == 1u && c == 0u)
            throw Error("randsrc: alphabet must be non-empty", 0, 0, "randsrc", "", "numkit:randsrc:EmptyAlphabet");
        const auto av = coerce::viewComplex(alphabetVal, scratch);
        const auto err = stem::comm::parse_randsrc_alphabet(
            keel::MatRef<keel::c64>(av, r, c), alphabetVal.isComplex(), alpha, cdf, isCplx);
        if (!err.is_ok()) {
            if (err == keel::ErrorCode::OutOfRange)
                throw Error("randsrc: probabilities must be in [0, 1]", 0, 0, "randsrc", "", "numkit:randsrc:InvalidProbabilityVal");
            if (err == keel::ErrorCode::Singular)
                throw Error("randsrc: probabilities must sum to 1", 0, 0, "randsrc", "", "numkit:randsrc:InvalidProbabilitySum");
            throw Error("randsrc: alphabet must be a row vector or 2-row matrix", 0, 0, "randsrc", "", "numkit:randsrc:InvalidAlphabet");
        }
    }

    const keel::usize total = m * n;
    keel::Array<keel::f64> uniforms(total, 0.0, scratch.allocator());
    if (total > 0u) {
        if (haveState) sys::RngContext::fillRes53Seeded(state, uniforms.as_mut_ref());
        else detail::resolveRng(rng).fillRes53(uniforms.as_mut_ref());
    }

    if (isCplx) {
        Value out = Value::matrix(m, n, ValueType::COMPLEX, mr);
        if (total > 0u) keel::discard(stem::comm::sample_cdf_complex(alpha.as_ref(), cdf.as_ref(), uniforms.as_ref(), {out.dataMut<keel::c64>(), total}));
        return out;
    }
    Value out = Value::matrix(m, n, ValueType::DOUBLE, mr);
    if (total > 0u) keel::discard(stem::comm::sample_cdf_real(alpha.as_ref(), cdf.as_ref(), uniforms.as_ref(), {out.dataMut<keel::f64>(), total}));
    return out;
}

Value randerr(const Value &mVal, const Value &nVal, const Value &errSpecVal, const Value &stateVal,
              sys::RngContext *rng, keel::Allocator *mr)
{
    const keel::usize m = argcheck::arrayDim(mVal, "randerr");
    const keel::usize n = !nVal.isEmpty() ? argcheck::arrayDim(nVal, "randerr") : m;
    keel::u32 state = 0u;
    const bool haveState = parseStateOpt(stateVal, "randerr", state);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::i32> counts(scratch.allocator());
    keel::Array<keel::f64> cdf(scratch.allocator());

    if (errSpecVal.isEmpty()) {
        if (n == 0u) throw Error("randerr: error count exceeds n", 0, 0, "randerr", "", "numkit:randerr:InvalidErrorsForm");
        counts.push_back(1);
        cdf.push_back(1.0);
    } else {
        const keel::usize er = errSpecVal.dims().rows();
        const keel::usize ec = errSpecVal.dims().cols();
        if ((er != 1u && er != 2u) || ec == 0u)
            throw Error("randerr: errors must be a row vector or 2-row matrix", 0, 0, "randerr", "", "numkit:randerr:InvalidErrorsDims");
        const auto err = stem::comm::parse_randerr_spec(
            keel::MatRef<keel::f64>(coerce::viewDouble(errSpecVal, scratch), er, ec), n, counts, cdf);
        if (!err.is_ok()) {
            if (err == keel::ErrorCode::InvalidData)
                throw Error("randerr: error counts must be non-negative integers", 0, 0, "randerr", "", "numkit:randerr:InvalidErrorsElements");
            if (err == keel::ErrorCode::InvalidArgument)
                throw Error("randerr: probabilities must be in [0, 1]", 0, 0, "randerr", "", "numkit:randerr:Invalid2ndRowErrorsVal");
            if (err == keel::ErrorCode::OutOfRange) {
                if (counts.size() == ec)
                    throw Error("randerr: probabilities must sum to 1", 0, 0, "randerr", "", "numkit:randerr:InvalidProbabilitySum");
                throw Error("randerr: error count exceeds n", 0, 0, "randerr", "", "numkit:randerr:InvalidErrorsForm");
            }
            throw Error("randerr: errors must be a row vector or 2-row matrix", 0, 0, "randerr", "", "numkit:randerr:InvalidErrorsDims");
        }
    }

    Value out = Value::matrix(m, n, ValueType::DOUBLE, mr);
    if (m == 0u) return out;
    keel::Array<keel::f64> uniforms(m * (n + 1u), 0.0, scratch.allocator());
    if (haveState) sys::RngContext::fillRes53Seeded(state, uniforms.as_mut_ref());
    else detail::resolveRng(rng).fillRes53(uniforms.as_mut_ref());

    keel::discard(stem::comm::fill_randerr_from_uniforms(
        counts.as_ref(), cdf.as_ref(), uniforms.as_ref(),
        keel::MutMatRef<keel::f64>({out.dataMut<keel::f64>(), m * n}, m, n), scratch.allocator()));
    return out;
}

} // namespace numkit::comm
