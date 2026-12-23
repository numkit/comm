// src/module.cpp — Table-driven Communications Toolbox plugin entry point.

#include "comm_internal.hpp"
#include <numkit/comm.hpp>
#include <numkit/sys/bind.hpp>
#include <numkit/sys/plugin.hpp>

namespace numkit::comm {

namespace {

constexpr BuiltinEntry kCommEntries[] = {
    // Digital & analog modulation
    sys::entry<"pskmod", &pskmod, 2u>(),
    sys::entry<"pskdemod", &pskdemod, 2u>(),
    sys::entry<"dpskmod", &dpskmod, 2u>(),
    sys::entry<"dpskdemod", &dpskdemod, 2u>(),
    sys::entry<"pammod", &pammod, 2u>(),
    sys::entry<"pamdemod", &pamdemod, 2u>(),
    sys::entry<"qammod", &qammod, 2u>(),
    sys::entry<"qamdemod", &qamdemod, 2u>(),
    sys::entry<"modnorm", &modnorm, 3u>(),
    sys::entry<"fskmod", &fskmod, 4u>(),
    sys::entry<"fskdemod", &fskdemod, 4u>(),
    sys::entry<"ofdmmod", &ofdmmod, 3u>(),
    sys::entryMulti<"ofdmdemod", 3u, 8u, 2u, &ofdmdemod>(),
    sys::entry<"pmmod", &pmmod, 4u>(),
    sys::entry<"ammod", &ammod, 3u>(),
    sys::entry<"fmmod", &fmmod, 4u>(),
    sys::entry<"pmdemod", &pmdemod, 4u>(),
    sys::entry<"fmdemod", &fmdemod, 4u>(),
    sys::entry<"amdemod", &amdemod, 3u>(),
    sys::entry<"ssbmod", &ssbmod, 3u>(),
    sys::entry<"ssbdemod", &ssbdemod, 3u>(),
    sys::entryMulti<"mskmod", 2u, 4u, 2u, &mskmod>(),
    sys::entryMulti<"mskdemod", 2u, 5u, 3u, &mskdemod>(),
    sys::entry<"genqammod", &genqammod, 2u>(),
    sys::entry<"genqamdemod", &genqamdemod, 2u>(),
    sys::entry<"apskmod", &apskmod, 3u>(),
    sys::entry<"apskdemod", &apskdemod, 3u>(),
    sys::entry<"mil188qammod", &mil188qammod, 2u>(),
    sys::entry<"mil188qamdemod", &mil188qamdemod, 2u>(),

    // Channel models, metrics & visualization
    sys::entry<"awgn", &awgn, 2u>(),
    sys::entry<"wgn", &wgn, 3u>(),
    sys::entryMultiRng<"bsc", 2u, 3u, 2u, &bsc>(),
    sys::entry<"qfunc", &qfunc, 1u>(),
    sys::entry<"qfuncinv", &qfuncinv, 1u>(),
    sys::entry<"marcumq", &marcumq, 2u>(),
    sys::entryMultiOpts<"berawgn", 2u, 3u, 2u, &berawgn>(),
    sys::entry<"noisebw", &noisebw, 4u>(),
    sys::entryMulti<"berconfint", 2u, 3u, 2u, &berconfint>(),
    sys::entry<"convertSNR", &convertSNR, 2u>(),
    sys::entry<"rayleighchan", &rayleighchan, 1u>(),
    sys::entry<"ricianchan", &ricianchan, 2u>(),
    sys::entry<"iqimbal", &iqimbal, 2u>(),
    sys::entry<"eyediagram", &eyediagram, 2u>(),
    sys::entry<"scatterplot", &scatterplot, 1u>(),

    // Pulse shaping, companding, scrambling & error metrics
    sys::entry<"rcosdesign", &rcosdesign, 3u>(),
    sys::entry<"gaussdesign", &gaussdesign, 1u>(),
    sys::entry<"rectpulse", &rectpulse, 2u>(),
    sys::entry<"intdump", &intdump, 2u>(),
    sys::entry<"scrambler", &scrambler, 3u>(),
    sys::entry<"descrambler", &descrambler, 3u>(),
    sys::entryMulti<"biterr", 2u, 4u, 3u, &biterr>(),
    sys::entryMulti<"symerr", 2u, 3u, 3u, &symerr>(),
    sys::entry<"compand", &compand, 3u>(),

    // Random sources & source coding
    sys::entry<"randsrc", &randsrc, 0u>(),
    sys::entry<"randerr", &randerr, 1u>(),
    sys::entryMulti<"huffmandict", 2u, 4u, 2u, &huffmandict>(),
    sys::entry<"huffmanenco", &huffmanenco, 2u>(),
    sys::entry<"huffmandeco", &huffmandeco, 2u>(),
    sys::entryMulti<"dpcmenco", 4u, 4u, 2u, &dpcmenco>(),
    sys::entryMulti<"dpcmdeco", 3u, 3u, 2u, &dpcmdeco>(),
    sys::entryMulti<"quantiz", 2u, 3u, 3u, &quantiz>(),
    sys::entryMulti<"lloyds", 2u, 4u, 4u, &lloyds>(),
    sys::entryMulti<"dpcmopt", 2u, 3u, 3u, &dpcmopt>(),
    sys::entry<"arithenco", &arithenco, 2u>(),
    sys::entry<"arithdeco", &arithdeco, 3u>(),

    // Base conversions & coding
    sys::entry<"bit2int", &bit2int, 2u>(),
    sys::entry<"int2bit", &int2bit, 2u>(),
    sys::entry<"bi2de", &bi2de, 1u>(),
    sys::entry<"de2bi", &de2bi, 1u>(),
    sys::entryMulti<"vec2mat", 2u, 3u, 2u, &vec2mat>(),
    sys::entry<"poly2trellis", &poly2trellis, 2u>(),
    sys::entryMulti<"convenc", 2u, 4u, 2u, &convenc>(),
    sys::entryMulti<"vitdec", 5u, 11u, 4u, &vitdec>(),
    sys::entryMulti<"istrellis", 1u, 1u, 2u, &istrellis>(),
    sys::entry<"gen2par", &gen2par, 1u>(),
    sys::entry<"syndtable", &syndtable, 1u>(),
    sys::entryMulti<"hammgen", 1u, 2u, 4u, &hammgen>(),
    sys::entry<"cyclpoly", &cyclpoly, 2u>(),
    sys::entryMulti<"cyclgen", 2u, 3u, 3u, &cyclgen>(),
    sys::entryMulti<"encode", 3u, 5u, 2u, &encode>(),
    sys::entryMulti<"decode", 3u, 6u, 3u, &decode>(),

    // System Object constructors
    sys::entry<"BarkerCode", &barkerCode, 0u>(),
    sys::entry<"DBPSKModulator", &dbpskModulator, 0u>(),
    sys::entry<"DBPSKDemodulator", &dbpskDemodulator, 0u>(),
    sys::entry<"QPSKModulator", &qpskModulator, 0u>(),
    sys::entry<"QPSKDemodulator", &qpskDemodulator, 0u>(),
    sys::entry<"RaisedCosineTransmitFilter", &raisedCosineTransmitFilter, 0u>(),
    sys::entry<"RaisedCosineReceiveFilter", &raisedCosineReceiveFilter, 0u>(),
    sys::entry<"AWGNChannel", &awgnChannel, 0u>(),
    sys::entry<"CRCGenerator", &crcGenerator, 0u>(),
    sys::entry<"CRCDetector", &crcDetector, 0u>(),
    sys::entry<"OFDMModulator", &ofdmModulator, 0u>(),
    sys::entry<"OFDMDemodulator", &ofdmDemodulator, 0u>(),
    sys::entry<"ConstellationDiagram", &constellationDiagram, 0u>(),
    sys::entry<"SymbolSynchronizer", &symbolSynchronizer, 0u>(),
};

} // namespace

void install(PluginContext &ctx)
{
    detail::registerCommModClasses(ctx);
    detail::registerCommFilterClasses(ctx);
    detail::registerCommSyncClasses(ctx);
    ctx.registerFunctions("comm", keel::ArrayRef<BuiltinEntry>(kCommEntries));
}

} // namespace numkit::comm

#if !defined(NUMKIT_STATIC_PLUGIN)
extern "C" NUMKIT_PLUGIN_EXPORT keel::u32 numkit_plugin_abi_version() noexcept
{
    return NUMKIT_PLUGIN_ABI_VERSION;
}

extern "C" NUMKIT_PLUGIN_EXPORT bool numkit_plugin_init(numkit::PluginContext &ctx)
{
    if (ctx.abiVersion() != NUMKIT_PLUGIN_ABI_VERSION) {
        return false;
    }
    numkit::comm::install(ctx);
    return true;
}
#endif
