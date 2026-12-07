// toolboxes/comm/src/source/arithcoding.cpp
//
// Arithmetic coding encoder + decoder delegating to stem::comm.

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/bits.h>
#include <stem/comm.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <numkit/comm/source/arithcoding.hpp>
#include <numkit/ops/value_factory.hpp>

#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::comm {

namespace {

bool isRow(const Value &v)
{
    return v.dims().rows() == 1 && v.dims().cols() >= 1;
}

void readCounts(const Value &v, keel::Array<keel::u64> &out)
{
    const keel::usize n = v.numel();
    out.resize(n);
    if (!v.tryCopyPositiveU64(out.as_mut_ref()))
        throw Error("arithenco: counts must be positive integers",
                    0, 0, "arithenco", "", "numkit:arithenco:Counts");
}

} // namespace

Value arithenco(const Value &seq, const Value &counts, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::u64> cnt(scratch.allocator());
    readCounts(counts, cnt);
    if (cnt.empty())
        throw Error("arithenco: counts must be non-empty",
                    0, 0, "arithenco", "", "numkit:arithenco:Counts");

    const keel::usize K = cnt.size();
    const keel::usize Nseq = seq.numel();
    keel::Array<keel::usize> svec(Nseq, 0u, scratch.allocator());
    if (!seq.tryCopyIndices1BasedTo0Based(svec.as_mut_ref(), K))
        throw Error("arithenco: symbol out of range [1, length(counts)]",
                    0, 0, "arithenco", "", "numkit:arithenco:Sym");

    auto bitsRes = stem::comm::arith_encode(svec.as_ref(), cnt.as_ref(), scratch.allocator());
    if (!bitsRes.is_ok())
        throw Error("arithenco: failed to encode sequence",
                    0, 0, "arithenco", "", "numkit:arithenco:Encode");
    const auto &bits = *bitsRes;

    return ops::fromVectorDouble(bits.as_ref(), isRow(seq), mr);
}

Value arithdeco(const Value &code, const Value &counts, keel::usize len, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::u64> cnt(scratch.allocator());
    readCounts(counts, cnt);

    keel::u64 total = 0ULL;
    for (keel::usize i = 0; i < cnt.size(); ++i) total += cnt[i];
    const keel::i32 wordLen = keel::bit_ceil_log2(total) + 2;

    const keel::usize Lcode = code.numel();
    if (Lcode < keel::as<keel::usize>(wordLen))
        throw Error("arithdeco: code shorter than required word length",
                    0, 0, "arithdeco", "", "numkit:arithdeco:Short");

    keel::Array<keel::u8> cbits(Lcode, 0u, scratch.allocator());
    if (!code.tryCopyBits01(cbits.as_mut_ref()))
        throw Error("arithdeco: code bits must be 0 or 1",
                    0, 0, "arithdeco", "", "numkit:arithdeco:Bit");

    keel::Array<keel::usize> dseq(len, 0u, scratch.allocator());
    (void)stem::comm::arith_decode(cbits.as_ref(), cnt.as_ref(), len, dseq.as_mut_ref(),
                                   scratch.allocator());

    return ops::fromIndices0Based(dseq.as_ref(), isRow(code), mr);
}

} // namespace numkit::comm
