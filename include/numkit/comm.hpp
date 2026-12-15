/// @file comm.hpp
/// @defgroup group_comm Communications Toolbox
/// @brief Digital/analog modulation, channel coding, source coding, channel models, pulse shaping, error metrics, and System Objects.
#pragma once

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>

#include <numkit/value/value.hpp>
#include <numkit/value/value_out.hpp>

#ifndef NUMKIT_COMM_API
#  if defined(_WIN32) || defined(__CYGWIN__)
#    if defined(NUMKIT_PLUGIN_BUILD)
#      define NUMKIT_COMM_API __declspec(dllexport)
#    elif defined(NUMKIT_COMM_STATIC)
#      define NUMKIT_COMM_API
#    else
#      define NUMKIT_COMM_API __declspec(dllimport)
#    endif
#  else
#    if defined(__GNUC__) && __GNUC__ >= 4
#      define NUMKIT_COMM_API __attribute__((visibility("default")))
#    else
#      define NUMKIT_COMM_API
#    endif
#  endif
#endif

namespace numkit {
class PluginContext;
namespace sys {
class RngContext;
} // namespace sys
} // namespace numkit

namespace numkit::comm {

/// @addtogroup group_comm
/// @{

/// @brief Register all `comm.*` builtins and System Object classes into a plugin context.
/// @param ctx  Target plugin context receiving the `comm` entries and classes.
NUMKIT_COMM_API void install(PluginContext &ctx);

// ── Digital & Analog Modulation ──────────────────────────────────────────────

/// @brief M-PSK baseband modulation (`pskmod(x, M[, ini_phase[, symbol_order]])`).
/// @param x            Non-negative integer symbol matrix/vector.
/// @param m            Modulation order (positive power of 2 or positive integer).
/// @param iniPhase     Phase offset in radians (`0` default) or symbol order string.
/// @param symbolOrder  Symbol ordering (`'gray'` default or `'bin'`).
/// @param opts         Trailing Name-Value options.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Complex modulated symbols.
[[nodiscard]] NUMKIT_COMM_API Value pskmod(const Value &x, const Value &m, const Value &iniPhase = Value(), const Value &symbolOrder = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief M-PSK baseband demodulation (`pskdemod(y, M[, ini_phase[, symbol_order]])`).
/// @param y            Complex/real modulated signal matrix/vector.
/// @param m            Modulation order.
/// @param iniPhase     Phase offset in radians (`0` default) or symbol order string.
/// @param symbolOrder  Symbol ordering (`'gray'` default or `'bin'`).
/// @param opts         Trailing Name-Value options.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Demodulated integer symbols.
[[nodiscard]] NUMKIT_COMM_API Value pskdemod(const Value &y, const Value &m, const Value &iniPhase = Value(), const Value &symbolOrder = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief M-DPSK baseband modulation (`dpskmod(x, M[, phase_rotation[, symbol_order]])`).
/// @param x              Non-negative integer symbol matrix/vector.
/// @param m              Modulation order.
/// @param phaseRotation  Phase rotation per symbol in radians (`0` default).
/// @param symbolOrder    Symbol ordering (`'gray'` default or `'bin'`).
/// @param opts           Trailing Name-Value options.
/// @param mr             Memory resource for output allocation (`nullptr` for process default).
/// @return               Differentially encoded complex symbols.
[[nodiscard]] NUMKIT_COMM_API Value dpskmod(const Value &x, const Value &m, const Value &phaseRotation = Value(), const Value &symbolOrder = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief M-DPSK baseband demodulation (`dpskdemod(y, M[, phase_rotation[, symbol_order]])`).
/// @param y              Differentially modulated complex signal.
/// @param m              Modulation order.
/// @param phaseRotation  Phase rotation per symbol in radians (`0` default).
/// @param symbolOrder    Symbol ordering (`'gray'` default or `'bin'`).
/// @param opts           Trailing Name-Value options.
/// @param mr             Memory resource for output allocation (`nullptr` for process default).
/// @return               Demodulated integer symbols.
[[nodiscard]] NUMKIT_COMM_API Value dpskdemod(const Value &y, const Value &m, const Value &phaseRotation = Value(), const Value &symbolOrder = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief M-PAM baseband modulation (`pammod(x, M[, ini_phase[, symbol_order]])`).
/// @param x            Non-negative integer symbol matrix/vector.
/// @param m            Modulation order (`>= 2`).
/// @param iniPhase     Initial constellation phase rotation in radians (`0` default).
/// @param symbolOrder  Symbol ordering (`'bin'` default or `'gray'`).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Modulated PAM symbols.
[[nodiscard]] NUMKIT_COMM_API Value pammod(const Value &x, const Value &m, const Value &iniPhase = Value(), const Value &symbolOrder = Value(), keel::Allocator *mr = nullptr);

/// @brief M-PAM baseband demodulation (`pamdemod(y, M[, ini_phase[, symbol_order]])`).
/// @param y            Modulated PAM signal.
/// @param m            Modulation order (`>= 2`).
/// @param iniPhase     Initial constellation phase rotation in radians (`0` default).
/// @param symbolOrder  Symbol ordering (`'bin'` default or `'gray'`).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Demodulated integer symbols.
[[nodiscard]] NUMKIT_COMM_API Value pamdemod(const Value &y, const Value &m, const Value &iniPhase = Value(), const Value &symbolOrder = Value(), keel::Allocator *mr = nullptr);

/// @brief Rectangular/cross QAM baseband modulation (`qammod(x, M[, symbol_order, ...])`).
/// @param x            Integer/bit symbol matrix/vector.
/// @param m            Modulation order (power of 2).
/// @param symbolOrder  Symbol ordering (`'gray'` default or `'bin'`).
/// @param opts         Trailing Name-Value options (e.g. `'UnitAveragePower'`).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Complex QAM symbols.
[[nodiscard]] NUMKIT_COMM_API Value qammod(const Value &x, const Value &m, const Value &symbolOrder = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Rectangular/cross QAM baseband demodulation (`qamdemod(y, M[, symbol_order, ...])`).
/// @param y            Complex QAM signal.
/// @param m            Modulation order (power of 2).
/// @param symbolOrder  Symbol ordering (`'gray'` default or `'bin'`).
/// @param opts         Trailing Name-Value options (e.g. `'UnitAveragePower'`).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Demodulated integer symbols.
[[nodiscard]] NUMKIT_COMM_API Value qamdemod(const Value &y, const Value &m, const Value &symbolOrder = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Constellation power/peak normalization factor (`modnorm(constellation, type, p)`).
/// @param constellation  Reference constellation points.
/// @param normType       Normalization criterion (`'avpow'` or `'peakpow'`).
/// @param targetPower    Desired average or peak power.
/// @param mr             Memory resource for output allocation (`nullptr` for process default).
/// @return               Scalar multiplicative normalization factor.
[[nodiscard]] NUMKIT_COMM_API Value modnorm(const Value &constellation, const Value &normType, const Value &targetPower, keel::Allocator *mr = nullptr);

/// @brief M-FSK baseband modulation (`fskmod(x, M, freq_sep, nsamp[, fs, phase_cont, symbol_order])`).
/// @param x            Integer symbol matrix/vector.
/// @param m            Modulation order.
/// @param freqSep      Frequency separation in Hz.
/// @param nsamp        Samples per symbol (`>= 2`).
/// @param fs           Sampling rate in Hz (`1` default).
/// @param arg6         Phase continuity (`'cont'`/`'discont'`) or symbol order.
/// @param arg7         Symbol order or phase continuity.
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Complex FSK baseband waveform.
[[nodiscard]] NUMKIT_COMM_API Value fskmod(const Value &x, const Value &m, const Value &freqSep, const Value &nsamp, const Value &fs = Value(), const Value &arg6 = Value(), const Value &arg7 = Value(), keel::Allocator *mr = nullptr);

/// @brief M-FSK noncoherent matched-filter demodulation (`fskdemod(y, M, freq_sep, nsamp[, fs, symbol_order])`).
/// @param y            Complex FSK signal.
/// @param m            Modulation order.
/// @param freqSep      Frequency separation in Hz.
/// @param nsamp        Samples per symbol (`>= 2`).
/// @param fs           Sampling rate in Hz (`1` default).
/// @param symbolOrder  Symbol ordering (`'gray'` default or `'bin'`).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Demodulated integer symbols.
[[nodiscard]] NUMKIT_COMM_API Value fskdemod(const Value &y, const Value &m, const Value &freqSep, const Value &nsamp, const Value &fs = Value(), const Value &symbolOrder = Value(), keel::Allocator *mr = nullptr);

/// @brief OFDM modulation (`ofdmmod(x, nfft, cplen[, ...])`).
/// @param x     Subcarrier matrix (`nfft x nsym`).
/// @param nfft  FFT length.
/// @param cplen Cyclic prefix length.
/// @param arg4  Optional null/pilot/oversampling arguments.
/// @param arg5  Optional argument 5.
/// @param arg6  Optional argument 6.
/// @param arg7  Optional argument 7.
/// @param arg8  Optional argument 8.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Time-domain OFDM samples.
[[nodiscard]] NUMKIT_COMM_API Value ofdmmod(const Value &x, const Value &nfft, const Value &cplen, const Value &arg4 = Value(), const Value &arg5 = Value(), const Value &arg6 = Value(), const Value &arg7 = Value(), const Value &arg8 = Value(), keel::Allocator *mr = nullptr);

/// @brief OFDM demodulation (`[data, pilots] = ofdmdemod(y, nfft, cplen[, symoffset, ...])`).
/// @param y          Received time-domain OFDM samples.
/// @param nfft       FFT length.
/// @param cplen      Cyclic prefix length.
/// @param symOffset  Cyclic-prefix sampling offset (`cplen` default).
/// @param arg5       Optional null/pilot/oversampling argument 5.
/// @param arg6       Optional argument 6.
/// @param arg7       Optional argument 7.
/// @param arg8       Optional argument 8.
/// @param outs       Output slice `[data[, pilots]]`.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
NUMKIT_COMM_API void ofdmdemod(const Value &y, const Value &nfft, const Value &cplen, const Value &symOffset, const Value &arg5, const Value &arg6, const Value &arg7, const Value &arg8, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param y          Received time-domain OFDM samples.
/// @param nfft       FFT length.
/// @param cplen      Cyclic prefix length.
/// @param symOffset  Cyclic-prefix sampling offset (`cplen` default).
/// @param arg5       Optional argument 5.
/// @param arg6       Optional argument 6.
/// @param arg7       Optional argument 7.
/// @param arg8       Optional argument 8.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Demodulated frequency-domain data grid.
[[nodiscard]] inline Value ofdmdemod(const Value &y, const Value &nfft, const Value &cplen, const Value &symOffset = Value(), const Value &arg5 = Value(), const Value &arg6 = Value(), const Value &arg7 = Value(), const Value &arg8 = Value(), keel::Allocator *mr = nullptr) { Value o; ofdmdemod(y, nfft, cplen, symOffset, arg5, arg6, arg7, arg8, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref ofdmdemod returning `[data, pilots]`.
/// @tparam N         Number of outputs (`N == 2`).
/// @param y          Received time-domain OFDM samples.
/// @param nfft       FFT length.
/// @param cplen      Cyclic prefix length.
/// @param symOffset  Cyclic-prefix sampling offset (`cplen` default).
/// @param arg5       Optional argument 5.
/// @param arg6       Optional argument 6.
/// @param arg7       Optional argument 7.
/// @param arg8       Optional argument 8.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Structured tuple `[data, pilots]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> ofdmdemod(const Value &y, const Value &nfft, const Value &cplen, const Value &symOffset = Value(), const Value &arg5 = Value(), const Value &arg6 = Value(), const Value &arg7 = Value(), const Value &arg8 = Value(), keel::Allocator *mr = nullptr) { Value b[N]; ofdmdemod(y, nfft, cplen, symOffset, arg5, arg6, arg7, arg8, keel::MutArrayRef<Value>(b, N), mr); return moveValueOut<N>(b); }

/// @brief Phase modulation (`pmmod(x, Fc, Fs, phasedev[, ini_phase])`).
/// @param x         Real message signal.
/// @param fc        Carrier frequency in Hz.
/// @param fs        Sample rate in Hz (`Fs > 2 * Fc`).
/// @param phasedev  Phase sensitivity in radians.
/// @param iniPhase  Initial carrier phase in radians (`0` default).
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
/// @return          Real phase-modulated passband waveform.
[[nodiscard]] NUMKIT_COMM_API Value pmmod(const Value &x, const Value &fc, const Value &fs, const Value &phasedev, const Value &iniPhase = Value(), keel::Allocator *mr = nullptr);

/// @brief Amplitude modulation (`ammod(x, Fc, Fs[, ini_phase[, carr_amp]])`).
/// @param x         Real message signal.
/// @param fc        Carrier frequency in Hz.
/// @param fs        Sample rate in Hz (`Fs > 2 * Fc`).
/// @param iniPhase  Initial carrier phase in radians (`0` default).
/// @param carrAmp   Carrier offset amplitude (`0` DSB-SC default).
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
/// @return          Real amplitude-modulated passband waveform.
[[nodiscard]] NUMKIT_COMM_API Value ammod(const Value &x, const Value &fc, const Value &fs, const Value &iniPhase = Value(), const Value &carrAmp = Value(), keel::Allocator *mr = nullptr);

/// @brief Frequency modulation (`fmmod(x, Fc, Fs, freqdev[, ini_phase])`).
/// @param x         Real message signal.
/// @param fc        Carrier frequency in Hz.
/// @param fs        Sample rate in Hz (`Fs > 2 * Fc`).
/// @param freqdev   Frequency deviation in Hz (`> 0`).
/// @param iniPhase  Initial carrier phase in radians (`0` default).
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
/// @return          Real frequency-modulated passband waveform.
[[nodiscard]] NUMKIT_COMM_API Value fmmod(const Value &x, const Value &fc, const Value &fs, const Value &freqdev, const Value &iniPhase = Value(), keel::Allocator *mr = nullptr);

/// @brief Phase demodulation (`pmdemod(y, Fc, Fs, phasedev[, ini_phase])`).
/// @param y         Real phase-modulated signal.
/// @param fc        Carrier frequency in Hz.
/// @param fs        Sample rate in Hz (`Fs > 2 * Fc`).
/// @param phasedev  Phase sensitivity in radians.
/// @param iniPhase  Initial carrier phase in radians (`0` default).
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
/// @return          Recovered baseband message signal.
[[nodiscard]] NUMKIT_COMM_API Value pmdemod(const Value &y, const Value &fc, const Value &fs, const Value &phasedev, const Value &iniPhase = Value(), keel::Allocator *mr = nullptr);

/// @brief Frequency demodulation (`fmdemod(y, Fc, Fs, freqdev[, ini_phase])`).
/// @param y         Real frequency-modulated signal.
/// @param fc        Carrier frequency in Hz.
/// @param fs        Sample rate in Hz (`Fs > 2 * Fc`).
/// @param freqdev   Frequency deviation in Hz (`> 0`).
/// @param iniPhase  Initial carrier phase in radians (`0` default).
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
/// @return          Recovered baseband message signal.
[[nodiscard]] NUMKIT_COMM_API Value fmdemod(const Value &y, const Value &fc, const Value &fs, const Value &freqdev, const Value &iniPhase = Value(), keel::Allocator *mr = nullptr);

/// @brief Amplitude demodulation (`amdemod(y, Fc, Fs[, ini_phase[, carr_amp[, num, den]]])`).
/// @param y         Real amplitude-modulated signal.
/// @param fc        Carrier frequency in Hz.
/// @param fs        Sample rate in Hz (`Fs > 2 * Fc`).
/// @param iniPhase  Initial carrier phase in radians (`0` default).
/// @param carrAmp   Carrier offset amplitude (`0` default).
/// @param num       Optional lowpass numerator filter argument.
/// @param den       Optional lowpass denominator filter argument.
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
/// @return          Recovered baseband message signal.
[[nodiscard]] NUMKIT_COMM_API Value amdemod(const Value &y, const Value &fc, const Value &fs, const Value &iniPhase = Value(), const Value &carrAmp = Value(), const Value &num = Value(), const Value &den = Value(), keel::Allocator *mr = nullptr);

/// @brief Single-sideband amplitude modulation (`ssbmod(x, Fc, Fs[, ini_phase[, sideband]])`).
/// @param x         Real message signal.
/// @param fc        Carrier frequency in Hz.
/// @param fs        Sample rate in Hz (`Fs > 2 * Fc`).
/// @param iniPhase  Initial carrier phase in radians (`0` default).
/// @param sideband  Optional `'upper'` flag for upper sideband.
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
/// @return          Real SSB modulated passband waveform.
[[nodiscard]] NUMKIT_COMM_API Value ssbmod(const Value &x, const Value &fc, const Value &fs, const Value &iniPhase = Value(), const Value &sideband = Value(), keel::Allocator *mr = nullptr);

/// @brief Single-sideband amplitude demodulation (`ssbdemod(y, Fc, Fs[, ini_phase[, num, den]])`).
/// @param y         Real SSB signal.
/// @param fc        Carrier frequency in Hz.
/// @param fs        Sample rate in Hz (`Fs > 2 * Fc`).
/// @param iniPhase  Initial carrier phase in radians (`0` default).
/// @param num       Optional lowpass numerator filter argument.
/// @param den       Optional lowpass denominator filter argument.
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
/// @return          Recovered baseband message signal.
[[nodiscard]] NUMKIT_COMM_API Value ssbdemod(const Value &y, const Value &fc, const Value &fs, const Value &iniPhase = Value(), const Value &num = Value(), const Value &den = Value(), keel::Allocator *mr = nullptr);

/// @brief Minimum-shift keying modulation (`[y, phaseout] = mskmod(x, nsamp[, dataenc[, ini_phase]])`).
/// @param x         Binary input bits (`0`/`1`).
/// @param nsamp     Samples per symbol (`>= 1`).
/// @param arg3      Encoding mode (`'diff'`/`'nondiff'`) or initial phase.
/// @param arg4      Initial phase in radians when \p arg3 is encoding mode.
/// @param outs      Output slice `[y[, phaseout]]`.
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
NUMKIT_COMM_API void mskmod(const Value &x, const Value &nsamp, const Value &arg3, const Value &arg4, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x      Binary input bits (`0`/`1`).
/// @param nsamp  Samples per symbol (`>= 1`).
/// @param arg3   Encoding mode (`'diff'`/`'nondiff'`) or initial phase.
/// @param arg4   Initial phase in radians.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Complex MSK baseband signal.
[[nodiscard]] inline Value mskmod(const Value &x, const Value &nsamp, const Value &arg3 = Value(), const Value &arg4 = Value(), keel::Allocator *mr = nullptr) { Value o; mskmod(x, nsamp, arg3, arg4, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref mskmod returning `[y, phaseout]`.
/// @tparam N     Number of outputs (`N == 2`).
/// @param x      Binary input bits (`0`/`1`).
/// @param nsamp  Samples per symbol (`>= 1`).
/// @param arg3   Encoding mode (`'diff'`/`'nondiff'`) or initial phase.
/// @param arg4   Initial phase in radians.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Structured tuple `[y, phaseout]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> mskmod(const Value &x, const Value &nsamp, const Value &arg3 = Value(), const Value &arg4 = Value(), keel::Allocator *mr = nullptr) { Value b[N]; mskmod(x, nsamp, arg3, arg4, keel::MutArrayRef<Value>(b, N), mr); return moveValueOut<N>(b); }

/// @brief Minimum-shift keying demodulation (`[z, phaseout, state] = mskdemod(y, nsamp[, dataenc[, ini_phase[, ini_state]]])`).
/// @param y      Complex MSK baseband signal.
/// @param nsamp  Samples per symbol (`>= 2`).
/// @param arg3   Encoding mode (`'diff'`/`'nondiff'`) or initial phase.
/// @param arg4   Initial phase in radians.
/// @param arg5   Optional initial state.
/// @param outs   Output slice `[z[, phaseout[, state]]]`.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
NUMKIT_COMM_API void mskdemod(const Value &y, const Value &nsamp, const Value &arg3, const Value &arg4, const Value &arg5, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param y      Complex MSK baseband signal.
/// @param nsamp  Samples per symbol (`>= 2`).
/// @param arg3   Encoding mode (`'diff'`/`'nondiff'`) or initial phase.
/// @param arg4   Initial phase in radians.
/// @param arg5   Optional initial state.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Demodulated binary bits.
[[nodiscard]] inline Value mskdemod(const Value &y, const Value &nsamp, const Value &arg3 = Value(), const Value &arg4 = Value(), const Value &arg5 = Value(), keel::Allocator *mr = nullptr) { Value o; mskdemod(y, nsamp, arg3, arg4, arg5, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref mskdemod returning `[z, phaseout]` or `[z, phaseout, state]`.
/// @tparam N     Number of outputs (`2` or `3`).
/// @param y      Complex MSK baseband signal.
/// @param nsamp  Samples per symbol (`>= 2`).
/// @param arg3   Encoding mode (`'diff'`/`'nondiff'`) or initial phase.
/// @param arg4   Initial phase in radians.
/// @param arg5   Optional initial state.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Structured tuple `[z, phaseout[, state]]`.
template <keel::usize N> requires (N == 2u || N == 3u)
[[nodiscard]] inline ValueOut<N> mskdemod(const Value &y, const Value &nsamp, const Value &arg3 = Value(), const Value &arg4 = Value(), const Value &arg5 = Value(), keel::Allocator *mr = nullptr) { Value b[N]; mskdemod(y, nsamp, arg3, arg4, arg5, keel::MutArrayRef<Value>(b, N), mr); return moveValueOut<N>(b); }

/// @brief General constellation modulation (`genqammod(x, const[, ...])`).
/// @param x              Input symbol/bit matrix.
/// @param constellation  Arbitrary complex/real constellation vector.
/// @param opts           Trailing Name-Value options (`'InputType'`, `'UnitAveragePower'`).
/// @param mr             Memory resource for output allocation (`nullptr` for process default).
/// @return               Modulated symbols.
[[nodiscard]] NUMKIT_COMM_API Value genqammod(const Value &x, const Value &constellation, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief General constellation hard-decision demodulation (`genqamdemod(y, const[, ...])`).
/// @param y              Received signal.
/// @param constellation  Arbitrary complex/real constellation vector.
/// @param opts           Trailing Name-Value options (`'OutputType'`, `'UnitAveragePower'`).
/// @param mr             Memory resource for output allocation (`nullptr` for process default).
/// @return               Demodulated integer/bit symbols.
[[nodiscard]] NUMKIT_COMM_API Value genqamdemod(const Value &y, const Value &constellation, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Multi-ring APSK modulation (`apskmod(x, M, radii[, phaseoffset, ...])`).
/// @param x      Input symbol/bit matrix.
/// @param m      Vector of ring constellation sizes.
/// @param radii  Vector of strictly increasing ring radii.
/// @param opts   Optional phaseoffset and Name-Value options.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Complex APSK modulated symbols.
[[nodiscard]] NUMKIT_COMM_API Value apskmod(const Value &x, const Value &m, const Value &radii, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Multi-ring APSK demodulation (`apskdemod(y, M, radii[, phaseoffset, ...])`).
/// @param y      Received complex APSK signal.
/// @param m      Vector of ring constellation sizes.
/// @param radii  Vector of strictly increasing ring radii.
/// @param opts   Optional phaseoffset and Name-Value options.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Demodulated integer/bit symbols.
[[nodiscard]] NUMKIT_COMM_API Value apskdemod(const Value &y, const Value &m, const Value &radii, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief MIL-STD-188-110 QAM modulation (`mil188qammod(x, M[, ...])`).
/// @param x     Non-negative integer symbols.
/// @param m     Modulation order (`16`, `32`, `64`, or `256`).
/// @param opts  Trailing options (bounded to 10 total arguments).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Complex MIL-STD-188-110 QAM symbols.
[[nodiscard]] NUMKIT_COMM_API Value mil188qammod(const Value &x, const Value &m, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief MIL-STD-188-110 QAM demodulation (`mil188qamdemod(y, M[, ...])`).
/// @param y     Received complex signal.
/// @param m     Modulation order (`16`, `32`, `64`, or `256`).
/// @param opts  Trailing Name-Value options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Demodulated integer symbols.
[[nodiscard]] NUMKIT_COMM_API Value mil188qamdemod(const Value &y, const Value &m, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

// ── Channel Models & Performance Metrics ─────────────────────────────────────

/// @brief Add white Gaussian noise to signal (`awgn(x, snr[, sigpower[, powertype[, state]]])`).
/// @param x          Input real/complex signal.
/// @param snr        Signal-to-noise ratio in dB.
/// @param sigPower   Signal power or `'measured'` (`0` dBW default).
/// @param powerType  Optional `'dBW'`/`'linear'` qualifier (trailing).
/// @param state      Optional seed/state argument.
/// @param rng        Random stream context (`nullptr` resolves to standalone default).
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Noisy signal array.
[[nodiscard]] NUMKIT_COMM_API Value awgn(const Value &x, const Value &snr, const Value &sigPower = Value(), const Value &powerType = Value(), const Value &state = Value(), sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Generate white Gaussian noise matrix (`wgn(m, n, p[, imp[, state[, powertype[, outputtype]]]])`).
/// @param m     Row count.
/// @param n     Column count.
/// @param p     Noise power.
/// @param arg4  Load impedance or mode/type string.
/// @param arg5  Optional argument 5.
/// @param arg6  Optional argument 6.
/// @param arg7  Optional argument 7.
/// @param rng   Random stream context (`nullptr` resolves to standalone default).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Real or complex Gaussian noise matrix.
[[nodiscard]] NUMKIT_COMM_API Value wgn(const Value &m, const Value &n, const Value &p, const Value &arg4 = Value(), const Value &arg5 = Value(), const Value &arg6 = Value(), const Value &arg7 = Value(), sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Pass binary data through a binary symmetric channel (`[ndata, err] = bsc(data, p[, state])`).
/// @param data   Binary input array (`0`/`1`).
/// @param p      Bit flip probability in `[0, 1]`.
/// @param state  Optional seed/state argument.
/// @param rng    Random stream context (`nullptr` resolves to standalone default).
/// @param outs   Output slice `[ndata[, err]]`.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
NUMKIT_COMM_API void bsc(const Value &data, const Value &p, const Value &state, sys::RngContext *rng, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param data   Binary input array (`0`/`1`).
/// @param p      Bit flip probability in `[0, 1]`.
/// @param state  Optional seed/state argument.
/// @param rng    Random stream context (`nullptr` resolves to standalone default).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Binary output array.
[[nodiscard]] inline Value bsc(const Value &data, const Value &p, const Value &state = Value(), sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr) { Value o; bsc(data, p, state, rng, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref bsc returning `[ndata, err]`.
/// @tparam N     Number of outputs (`N == 2`).
/// @param data   Binary input array (`0`/`1`).
/// @param p      Bit flip probability in `[0, 1]`.
/// @param state  Optional seed/state argument.
/// @param rng    Random stream context (`nullptr` resolves to standalone default).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Structured tuple `[ndata, err]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> bsc(const Value &data, const Value &p, const Value &state = Value(), sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr) { Value b[N]; bsc(data, p, state, rng, keel::MutArrayRef<Value>(b, N), mr); return moveValueOut<N>(b); }

/// @brief Standard Gaussian Q-function (`qfunc(x)`).
/// @param x   Real numeric array or scalar.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Tail probability `Q(x) = 0.5 * erfc(x / sqrt(2))`.
[[nodiscard]] NUMKIT_COMM_API Value qfunc(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Inverse Gaussian Q-function (`qfuncinv(y)`).
/// @param y   Probability array/scalar in `[0, 1]`.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Inverse values `x` such that `Q(x) = y`.
[[nodiscard]] NUMKIT_COMM_API Value qfuncinv(const Value &y, keel::Allocator *mr = nullptr);

/// @brief Generalized Marcum Q-function (`marcumq(a, b[, m])`).
/// @param a   Non-centrality parameter array/scalar.
/// @param b   Threshold parameter array/scalar.
/// @param m   Order (`1` default).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Marcum `Q_m(a, b)`.
[[nodiscard]] NUMKIT_COMM_API Value marcumq(const Value &a, const Value &b, const Value &m = Value(), keel::Allocator *mr = nullptr);

/// @brief Analytical BER/SER in AWGN (`[ber, ser] = berawgn(EbNo, modtype, ...)`).
/// @param ebNo     Bit-energy-to-noise ratio array in dB.
/// @param modType  Modulation type (`'psk'`, `'oqpsk'`, `'dpsk'`, `'pam'`, `'qam'`, `'fsk'`, `'msk'`, `'cpfsk'`).
/// @param m        Modulation order or option flag.
/// @param opts     Trailing modulation option arguments.
/// @param outs     Output slice `[ber[, ser]]`.
/// @param mr       Memory resource for output allocation (`nullptr` for process default).
NUMKIT_COMM_API void berawgn(const Value &ebNo, const Value &modType, const Value &m, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param ebNo     Bit-energy-to-noise ratio array in dB.
/// @param modType  Modulation type string.
/// @param m        Modulation order or option flag.
/// @param opts     Trailing modulation option arguments.
/// @param mr       Memory resource for output allocation (`nullptr` for process default).
/// @return         Theoretical bit error probability.
[[nodiscard]] inline Value berawgn(const Value &ebNo, const Value &modType, const Value &m = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value o; berawgn(ebNo, modType, m, opts, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref berawgn returning `[ber, ser]`.
/// @tparam N       Number of outputs (`N == 2`).
/// @param ebNo     Bit-energy-to-noise ratio array in dB.
/// @param modType  Modulation type string.
/// @param m        Modulation order or option flag.
/// @param opts     Trailing modulation option arguments.
/// @param mr       Memory resource for output allocation (`nullptr` for process default).
/// @return         Structured tuple `[ber, ser]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> berawgn(const Value &ebNo, const Value &modType, const Value &m = Value(), keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr) { Value b[N]; berawgn(ebNo, modType, m, opts, keel::MutArrayRef<Value>(b, N), mr); return moveValueOut<N>(b); }

/// @brief Equivalent noise bandwidth (`noisebw(num, den, Nsamp, Fs)`).
/// @param num    Filter numerator polynomial.
/// @param den    Filter denominator polynomial.
/// @param nSamp  Number of frequency grid samples.
/// @param fs     Sampling rate in Hz.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Equivalent noise bandwidth in Hz.
[[nodiscard]] NUMKIT_COMM_API Value noisebw(const Value &num, const Value &den, const Value &nSamp, const Value &fs, keel::Allocator *mr = nullptr);

/// @brief Empirical BER confidence interval (`[ber, interval] = berconfint(numErrs, numBits[, level])`).
/// @param numErrs  Observed bit error count.
/// @param numBits  Total transmitted bit count.
/// @param level    Confidence level in `(0, 1)` (`0.95` default).
/// @param outs     Output slice `[ber[, interval]]`.
/// @param mr       Memory resource for output allocation (`nullptr` for process default).
NUMKIT_COMM_API void berconfint(const Value &numErrs, const Value &numBits, const Value &level, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param numErrs  Observed bit error count.
/// @param numBits  Total transmitted bit count.
/// @param level    Confidence level in `(0, 1)` (`0.95` default).
/// @param mr       Memory resource for output allocation (`nullptr` for process default).
/// @return         Estimated BER scalar.
[[nodiscard]] inline Value berconfint(const Value &numErrs, const Value &numBits, const Value &level = Value(), keel::Allocator *mr = nullptr) { Value o; berconfint(numErrs, numBits, level, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref berconfint returning `[ber, interval]`.
/// @tparam N       Number of outputs (`N == 2`).
/// @param numErrs  Observed bit error count.
/// @param numBits  Total transmitted bit count.
/// @param level    Confidence level in `(0, 1)` (`0.95` default).
/// @param mr       Memory resource for output allocation (`nullptr` for process default).
/// @return         Structured tuple `[ber, interval]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> berconfint(const Value &numErrs, const Value &numBits, const Value &level = Value(), keel::Allocator *mr = nullptr) { Value b[N]; berconfint(numErrs, numBits, level, keel::MutArrayRef<Value>(b, N), mr); return moveValueOut<N>(b); }

/// @brief Convert between Eb/No, Es/No, and SNR (`convertSNR(snr_in, in_mode[, out_mode, ...])`).
/// @param snrIn   Input SNR array in dB.
/// @param inMode  Input metric (`'ebno'`, `'esno'`, or `'snr'`).
/// @param opts    Optional output mode and Name-Value pairs (`'BitsPerSymbol'`, etc.).
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Converted SNR array in dB.
[[nodiscard]] NUMKIT_COMM_API Value convertSNR(const Value &snrIn, const Value &inMode, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Flat Rayleigh fading multiplication (`rayleighchan(x)`).
/// @param x    Input signal array.
/// @param rng  Random stream context (`nullptr` resolves to standalone default).
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Complex faded signal.
[[nodiscard]] NUMKIT_COMM_API Value rayleighchan(const Value &x, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Flat Rician fading multiplication (`ricianchan(x, K)`).
/// @param x    Input signal array.
/// @param k    Linear Rician K-factor (`>= 0`).
/// @param rng  Random stream context (`nullptr` resolves to standalone default).
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Complex faded signal.
[[nodiscard]] NUMKIT_COMM_API Value ricianchan(const Value &x, const Value &k, sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

// ── Pulse Shaping, Companding, Scrambling & Error Metrics ────────────────────

/// @brief Raised-cosine FIR filter design (`rcosdesign(beta, span, sps[, shape])`).
/// @param beta   Roll-off factor in `[0, 1]`.
/// @param span   Filter span in symbols.
/// @param sps    Samples per symbol.
/// @param shape  Optional `'normal'` or `'sqrt'` (default).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Unit-energy FIR coefficients.
[[nodiscard]] NUMKIT_COMM_API Value rcosdesign(const Value &beta, const Value &span, const Value &sps, const Value &shape = Value(), keel::Allocator *mr = nullptr);

/// @brief Gaussian pulse-shaping FIR design (`gaussdesign(bt[, span[, sps]])`).
/// @param bt    Bandwidth-symbol-time product (`> 0`).
/// @param span  Filter span in symbols (`3` default).
/// @param sps   Samples per symbol (`2` default).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Unit-area Gaussian FIR coefficients.
[[nodiscard]] NUMKIT_COMM_API Value gaussdesign(const Value &bt, const Value &span = Value(), const Value &sps = Value(), keel::Allocator *mr = nullptr);

/// @brief Rectangular pulse shaping (`rectpulse(x, nsamp)`).
/// @param x      Input signal vector/matrix.
/// @param nsamp  Upsampling factor (`>= 1`).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Pulse-shaped signal.
[[nodiscard]] NUMKIT_COMM_API Value rectpulse(const Value &x, const Value &nsamp, keel::Allocator *mr = nullptr);

/// @brief Integrate-and-dump downsampling (`intdump(x, nsamp)`).
/// @param x      Input oversampled signal vector/matrix.
/// @param nsamp  Downsampling factor (`>= 1`).
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Averaged symbol-rate signal.
[[nodiscard]] NUMKIT_COMM_API Value intdump(const Value &x, const Value &nsamp, keel::Allocator *mr = nullptr);

/// @brief Self-synchronizing bit scrambler (`scrambler(x, poly, init)`).
/// @param x     Binary input vector/matrix.
/// @param poly  Scrambler generator polynomial vector.
/// @param init  Initial shift-register state.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Scrambled binary sequence.
[[nodiscard]] NUMKIT_COMM_API Value scrambler(const Value &x, const Value &poly, const Value &init, keel::Allocator *mr = nullptr);

/// @brief Self-synchronizing bit descrambler (`descrambler(x, poly, init)`).
/// @param x     Scrambled binary input vector/matrix.
/// @param poly  Scrambler generator polynomial vector.
/// @param init  Initial shift-register state.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Descrambled binary sequence.
[[nodiscard]] NUMKIT_COMM_API Value descrambler(const Value &x, const Value &poly, const Value &init, keel::Allocator *mr = nullptr);

/// @brief Bit error count and BER (`[num, ratio] = biterr(x, y[, K[, flg]])`).
/// @param x    First non-negative integer array.
/// @param y    Second non-negative integer array.
/// @param k    Optional bits per symbol (`0`/empty for automatic).
/// @param flg  Optional comparison dimension flag.
/// @param outs Output slice `[num[, ratio]]`.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
NUMKIT_COMM_API void biterr(const Value &x, const Value &y, const Value &k, const Value &flg, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x    First non-negative integer array.
/// @param y    Second non-negative integer array.
/// @param k    Optional bits per symbol.
/// @param flg  Optional comparison dimension flag.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Total bit error count.
[[nodiscard]] inline Value biterr(const Value &x, const Value &y, const Value &k = Value(), const Value &flg = Value(), keel::Allocator *mr = nullptr) { Value o; biterr(x, y, k, flg, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref biterr returning `[num, ratio[, loc]]`.
/// @tparam N   Number of outputs (`N == 2 || N == 3`).
/// @param x    First non-negative integer array.
/// @param y    Second non-negative integer array.
/// @param k    Optional bits per symbol.
/// @param flg  Optional comparison dimension flag.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Structured tuple `[num, ratio[, loc]]`.
template <keel::usize N> requires (N == 2u || N == 3u)
[[nodiscard]] inline ValueOut<N> biterr(const Value &x, const Value &y, const Value &k = Value(), const Value &flg = Value(), keel::Allocator *mr = nullptr) { Value b[N]; biterr(x, y, k, flg, keel::MutArrayRef<Value>(b, N), mr); return moveValueOut<N>(b); }

/// @brief Symbol error count and SER (`[num, ratio] = symerr(x, y[, flg])`).
/// @param x    First symbol array.
/// @param y    Second symbol array.
/// @param flg  Comparison mode (`'overall'`, `'column-wise'`, or `'row-wise'`).
/// @param outs Output slice `[num[, ratio]]`.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
NUMKIT_COMM_API void symerr(const Value &x, const Value &y, const Value &flg, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param x    First symbol array.
/// @param y    Second symbol array.
/// @param flg  Comparison mode.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Symbol error count(s).
[[nodiscard]] inline Value symerr(const Value &x, const Value &y, const Value &flg = Value(), keel::Allocator *mr = nullptr) { Value o; symerr(x, y, flg, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref symerr returning `[num, ratio[, loc]]`.
/// @tparam N   Number of outputs (`N == 2 || N == 3`).
/// @param x    First symbol array.
/// @param y    Second symbol array.
/// @param flg  Comparison mode.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Structured tuple `[num, ratio[, loc]]`.
template <keel::usize N> requires (N == 2u || N == 3u)
[[nodiscard]] inline ValueOut<N> symerr(const Value &x, const Value &y, const Value &flg = Value(), keel::Allocator *mr = nullptr) { Value b[N]; symerr(x, y, flg, keel::MutArrayRef<Value>(b, N), mr); return moveValueOut<N>(b); }

/// @brief Mu-law / A-law nonlinear companding (`compand(in, param, V[, method])`).
/// @param in      Real numeric input array.
/// @param param   Mu or A compression parameter.
/// @param v       Peak signal magnitude (`> 0`).
/// @param method  `'mu/compressor'` (default), `'mu/expander'`, `'A/compressor'`, or `'A/expander'`.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Companded or expanded output array.
[[nodiscard]] NUMKIT_COMM_API Value compand(const Value &in, const Value &param, const Value &v, const Value &method = Value(), keel::Allocator *mr = nullptr);

// ── Random Data & Source Coding ──────────────────────────────────────────────

/// @brief Generate random samples from a finite discrete alphabet (`randsrc([m, n[, alphabet[, state]]])`).
/// @param m         Row count (`1` default).
/// @param n         Column count (\p m default).
/// @param alphabet  Values (and optional second row of probabilities).
/// @param state     Optional deterministic MT seed.
/// @param rng       Random stream context (`nullptr` resolves to standalone default).
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
/// @return          Matrix of sampled alphabet entries.
[[nodiscard]] NUMKIT_COMM_API Value randsrc(const Value &m = Value(), const Value &n = Value(), const Value &alphabet = Value(), const Value &state = Value(), sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Generate binary error patterns (`randerr(m[, n[, errors[, state]]])`).
/// @param m       Row count.
/// @param n       Column count (\p m default).
/// @param errors  Error-count scalar or probability specification.
/// @param state   Optional deterministic MT seed.
/// @param rng     Random stream context (`nullptr` resolves to standalone default).
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Binary `m x n` matrix of 0/1 errors.
[[nodiscard]] NUMKIT_COMM_API Value randerr(const Value &m, const Value &n = Value(), const Value &errors = Value(), const Value &state = Value(), sys::RngContext *rng = nullptr, keel::Allocator *mr = nullptr);

/// @brief Build a binary Huffman dictionary (`[dict, avglen] = huffmandict(symbols, p[, ...])`).
/// @param symbols  Distinct source symbols vector/cell.
/// @param probs    Non-negative probability vector summing to 1.
/// @param arg3     Optional variance/min-max option.
/// @param arg4     Optional variance value.
/// @param outs     Output slice `[dict[, avglen]]`.
/// @param mr       Memory resource for output allocation (`nullptr` for process default).
NUMKIT_COMM_API void huffmandict(const Value &symbols, const Value &probs, const Value &arg3, const Value &arg4, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param symbols  Distinct source symbols vector/cell.
/// @param probs    Non-negative probability vector.
/// @param arg3     Optional argument 3.
/// @param arg4     Optional argument 4.
/// @param mr       Memory resource for output allocation (`nullptr` for process default).
/// @return         `N x 2` cell dictionary.
[[nodiscard]] inline Value huffmandict(const Value &symbols, const Value &probs, const Value &arg3 = Value(), const Value &arg4 = Value(), keel::Allocator *mr = nullptr) { Value o; huffmandict(symbols, probs, arg3, arg4, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref huffmandict returning `[dict, avglen]`.
/// @tparam N       Number of outputs (`N == 2`).
/// @param symbols  Distinct source symbols vector/cell.
/// @param probs    Non-negative probability vector.
/// @param arg3     Optional argument 3.
/// @param arg4     Optional argument 4.
/// @param mr       Memory resource for output allocation (`nullptr` for process default).
/// @return         Structured tuple `[dict, avglen]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> huffmandict(const Value &symbols, const Value &probs, const Value &arg3 = Value(), const Value &arg4 = Value(), keel::Allocator *mr = nullptr) { Value b[N]; huffmandict(symbols, probs, arg3, arg4, keel::MutArrayRef<Value>(b, N), mr); return moveValueOut<N>(b); }

/// @brief Huffman encode a sequence (`huffmanenco(sig, dict)`).
/// @param sig   Symbol sequence matching \p dict.
/// @param dict  Huffman dictionary cell (`N x 2`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Encoded binary codeword stream.
[[nodiscard]] NUMKIT_COMM_API Value huffmanenco(const Value &sig, const Value &dict, keel::Allocator *mr = nullptr);

/// @brief Huffman decode a bit stream (`huffmandeco(comp, dict)`).
/// @param comp  Binary encoded bit vector.
/// @param dict  Huffman dictionary cell (`N x 2`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Decoded source symbol sequence.
[[nodiscard]] NUMKIT_COMM_API Value huffmandeco(const Value &comp, const Value &dict, keel::Allocator *mr = nullptr);

/// @brief DPCM encoding (`[indx, quanterr] = dpcmenco(sig, codebook, partition, predictor)`).
/// @param sig        Input signal vector.
/// @param codebook   Quantizer codebook vector.
/// @param partition  Quantizer threshold partition vector.
/// @param predictor  Linear predictor coefficients (`predictor(1) == 0`).
/// @param outs       Output slice `[indx[, quanterr]]`.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
NUMKIT_COMM_API void dpcmenco(const Value &sig, const Value &codebook, const Value &partition, const Value &predictor, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param sig        Input signal vector.
/// @param codebook   Quantizer codebook vector.
/// @param partition  Quantizer threshold partition vector.
/// @param predictor  Linear predictor coefficients.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Quantizer index vector `indx`.
[[nodiscard]] inline Value dpcmenco(const Value &sig, const Value &codebook, const Value &partition, const Value &predictor, keel::Allocator *mr = nullptr) { Value o; dpcmenco(sig, codebook, partition, predictor, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref dpcmenco returning `[indx, quanterr]`.
/// @tparam N         Number of outputs (`N == 2`).
/// @param sig        Input signal vector.
/// @param codebook   Quantizer codebook vector.
/// @param partition  Quantizer threshold partition vector.
/// @param predictor  Linear predictor coefficients.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Structured tuple `[indx, quanterr]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> dpcmenco(const Value &sig, const Value &codebook, const Value &partition, const Value &predictor, keel::Allocator *mr = nullptr) { Value b[N]; dpcmenco(sig, codebook, partition, predictor, keel::MutArrayRef<Value>(b, N), mr); return moveValueOut<N>(b); }

/// @brief DPCM decoding (`[sig, quanterr] = dpcmdeco(indx, codebook, predictor)`).
/// @param indx       Quantizer index vector.
/// @param codebook   Quantizer codebook vector.
/// @param predictor  Linear predictor coefficients (`predictor(1) == 0`).
/// @param outs       Output slice `[sig[, quanterr]]`.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
NUMKIT_COMM_API void dpcmdeco(const Value &indx, const Value &codebook, const Value &predictor, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param indx       Quantizer index vector.
/// @param codebook   Quantizer codebook vector.
/// @param predictor  Linear predictor coefficients.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Reconstructed signal vector.
[[nodiscard]] inline Value dpcmdeco(const Value &indx, const Value &codebook, const Value &predictor, keel::Allocator *mr = nullptr) { Value o; dpcmdeco(indx, codebook, predictor, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref dpcmdeco returning `[sig, quanterr]`.
/// @tparam N         Number of outputs (`N == 2`).
/// @param indx       Quantizer index vector.
/// @param codebook   Quantizer codebook vector.
/// @param predictor  Linear predictor coefficients.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Structured tuple `[sig, quanterr]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> dpcmdeco(const Value &indx, const Value &codebook, const Value &predictor, keel::Allocator *mr = nullptr) { Value b[N]; dpcmdeco(indx, codebook, predictor, keel::MutArrayRef<Value>(b, N), mr); return moveValueOut<N>(b); }

/// @brief Scalar quantization (`[indx, quants, distor] = quantiz(sig, partition[, codebook])`).
/// @param sig        Input signal vector.
/// @param partition  Strictly increasing decision thresholds.
/// @param codebook   Optional quantizer reproduction levels.
/// @param outs       Output slice `[indx[, quants[, distor]]]`.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
NUMKIT_COMM_API void quantiz(const Value &sig, const Value &partition, const Value &codebook, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param sig        Input signal vector.
/// @param partition  Strictly increasing decision thresholds.
/// @param codebook   Optional quantizer reproduction levels.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Zero-based quantization index vector.
[[nodiscard]] inline Value quantiz(const Value &sig, const Value &partition, const Value &codebook = Value(), keel::Allocator *mr = nullptr) { Value o; quantiz(sig, partition, codebook, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref quantiz returning `[indx, quants[, distor]]`.
/// @tparam N         Number of outputs (`2 <= N <= 3`).
/// @param sig        Input signal vector.
/// @param partition  Strictly increasing decision thresholds.
/// @param codebook   Quantizer reproduction levels.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Structured tuple `[indx, quants[, distor]]`.
template <keel::usize N> requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> quantiz(const Value &sig, const Value &partition, const Value &codebook, keel::Allocator *mr = nullptr) { Value b[N]; quantiz(sig, partition, codebook, keel::MutArrayRef<Value>(b, N), mr); return moveValueOut<N>(b); }

/// @brief Lloyd-Max scalar quantizer design (`[partition, codebook, distor, rel] = lloyds(training, init[, tol[, plotflag]])`).
/// @param training      Training sample vector.
/// @param initCodebook  Level count scalar or initial codebook vector.
/// @param tol           Convergence tolerance (`1e-7` default).
/// @param plotFlag      Optional plotting flag.
/// @param outs          Output slice `[partition[, codebook[, distor[, rel]]]]`.
/// @param mr            Memory resource for output allocation (`nullptr` for process default).
NUMKIT_COMM_API void lloyds(const Value &training, const Value &initCodebook, const Value &tol, const Value &plotFlag, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param training      Training sample vector.
/// @param initCodebook  Level count scalar or initial codebook vector.
/// @param tol           Convergence tolerance.
/// @param plotFlag      Optional plotting flag.
/// @param mr            Memory resource for output allocation (`nullptr` for process default).
/// @return              Optimized decision partition vector.
[[nodiscard]] inline Value lloyds(const Value &training, const Value &initCodebook, const Value &tol = Value(), const Value &plotFlag = Value(), keel::Allocator *mr = nullptr) { Value o; lloyds(training, initCodebook, tol, plotFlag, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref lloyds returning `[partition, codebook[, distor[, rel]]]`.
/// @tparam N            Number of outputs (`2 <= N <= 4`).
/// @param training      Training sample vector.
/// @param initCodebook  Level count scalar or initial codebook vector.
/// @param tol           Convergence tolerance.
/// @param plotFlag      Optional plotting flag.
/// @param mr            Memory resource for output allocation (`nullptr` for process default).
/// @return              Structured tuple of quantizer parameters and distortion metrics.
template <keel::usize N> requires (N >= 2u && N <= 4u)
[[nodiscard]] inline ValueOut<N> lloyds(const Value &training, const Value &initCodebook, const Value &tol = Value(), const Value &plotFlag = Value(), keel::Allocator *mr = nullptr) { Value b[N]; lloyds(training, initCodebook, tol, plotFlag, keel::MutArrayRef<Value>(b, N), mr); return moveValueOut<N>(b); }

/// @brief Optimal DPCM predictor & quantizer design (`[predictor, codebook, partition] = dpcmopt(training, ord[, ini])`).
/// @param training  Training signal vector.
/// @param ord       Predictor order (`>= 1`).
/// @param ini       Initial codebook or level count for residual quantizer design.
/// @param outs      Output slice `[predictor[, codebook[, partition]]]`.
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
NUMKIT_COMM_API void dpcmopt(const Value &training, const Value &ord, const Value &ini, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param training  Training signal vector.
/// @param ord       Predictor order (`>= 1`).
/// @param ini       Optional initial codebook or level count.
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
/// @return          Optimal predictor vector (`[0, p_1, ..., p_ord]`).
[[nodiscard]] inline Value dpcmopt(const Value &training, const Value &ord, const Value &ini = Value(), keel::Allocator *mr = nullptr) { Value o; dpcmopt(training, ord, ini, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref dpcmopt returning `[predictor, codebook[, partition]]`.
/// @tparam N        Number of outputs (`2 <= N <= 3`).
/// @param training  Training signal vector.
/// @param ord       Predictor order (`>= 1`).
/// @param ini       Initial codebook or level count.
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
/// @return          Structured tuple `[predictor, codebook[, partition]]`.
template <keel::usize N> requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> dpcmopt(const Value &training, const Value &ord, const Value &ini, keel::Allocator *mr = nullptr) { Value b[N]; dpcmopt(training, ord, ini, keel::MutArrayRef<Value>(b, N), mr); return moveValueOut<N>(b); }

/// @brief Binary arithmetic coding (`arithenco(seq, counts)`).
/// @param seq     1-based symbol sequence.
/// @param counts  Positive symbol occurrence counts.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Encoded bit vector.
[[nodiscard]] NUMKIT_COMM_API Value arithenco(const Value &seq, const Value &counts, keel::Allocator *mr = nullptr);

/// @brief Binary arithmetic decoding (`arithdeco(code, counts, len)`).
/// @param code    Encoded bit vector.
/// @param counts  Positive symbol occurrence counts.
/// @param len     Number of symbols to decode.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Decoded 1-based symbol sequence.
[[nodiscard]] NUMKIT_COMM_API Value arithdeco(const Value &code, const Value &counts, const Value &len, keel::Allocator *mr = nullptr);

// ── Base Conversions & Matrix Reshaping ──────────────────────────────────────

/// @brief Convert bit groups to integers (`bit2int(x, n[, msbfirst[, signedness, ...]])`).
/// @param x         Binary input matrix/vector.
/// @param n         Bits per integer (`>= 1`).
/// @param msbFirst  Logical MSB-first flag (`true` default).
/// @param arg4      Optional output signedness flag.
/// @param arg5      Optional trailing flag.
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
/// @return          Integer output array.
[[nodiscard]] NUMKIT_COMM_API Value bit2int(const Value &x, const Value &n, const Value &msbFirst = Value(), const Value &arg4 = Value(), const Value &arg5 = Value(), keel::Allocator *mr = nullptr);

/// @brief Convert integers to bit groups (`int2bit(x, n[, msbfirst])`).
/// @param x         Integer input matrix/vector.
/// @param n         Bits per integer (`>= 1`).
/// @param msbFirst  Logical MSB-first flag (`true` default).
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
/// @return          Binary output array.
[[nodiscard]] NUMKIT_COMM_API Value int2bit(const Value &x, const Value &n, const Value &msbFirst = Value(), keel::Allocator *mr = nullptr);

/// @brief Convert binary/base-p rows to decimal integers (`bi2de(b[, p[, flag]])`).
/// @param b     Matrix of digit rows.
/// @param arg2  Base `p` (`>= 2`) or `'left-msb'`/`'right-msb'` flag.
/// @param arg3  Base `p` or `'left-msb'`/`'right-msb'` flag.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Column vector of decimal integers.
[[nodiscard]] NUMKIT_COMM_API Value bi2de(const Value &b, const Value &arg2 = Value(), const Value &arg3 = Value(), keel::Allocator *mr = nullptr);

/// @brief Convert non-negative decimal integers to base-p rows (`de2bi(d[, n[, p[, flag]]])`).
/// @param d     Vector of non-negative integers.
/// @param arg2  Width `n` or flag string.
/// @param arg3  Base `p` or flag string.
/// @param arg4  Flag `'left-msb'`/`'right-msb'` or base.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Matrix of base-`p` digits.
[[nodiscard]] NUMKIT_COMM_API Value de2bi(const Value &d, const Value &arg2 = Value(), const Value &arg3 = Value(), const Value &arg4 = Value(), keel::Allocator *mr = nullptr);

/// @brief Reshape a vector into a matrix row-wise with padding (`[mat, padded] = vec2mat(vec, matcol[, padding])`).
/// @param vec      Input vector/matrix.
/// @param matCol   Number of output columns.
/// @param padding  Scalar pad value (`0` default).
/// @param outs     Output slice `[mat[, padded]]`.
/// @param mr       Memory resource for output allocation (`nullptr` for process default).
NUMKIT_COMM_API void vec2mat(const Value &vec, const Value &matCol, const Value &padding, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param vec      Input vector/matrix.
/// @param matCol   Number of output columns.
/// @param padding  Scalar pad value (`0` default).
/// @param mr       Memory resource for output allocation (`nullptr` for process default).
/// @return         Row-wise reshaped matrix.
[[nodiscard]] inline Value vec2mat(const Value &vec, const Value &matCol, const Value &padding = Value(), keel::Allocator *mr = nullptr) { Value o; vec2mat(vec, matCol, padding, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref vec2mat returning `[mat, padded]`.
/// @tparam N       Number of outputs (`N == 2`).
/// @param vec      Input vector/matrix.
/// @param matCol   Number of output columns.
/// @param padding  Scalar pad value (`0` default).
/// @param mr       Memory resource for output allocation (`nullptr` for process default).
/// @return         Structured tuple `[mat, padded]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> vec2mat(const Value &vec, const Value &matCol, const Value &padding = Value(), keel::Allocator *mr = nullptr) { Value b[N]; vec2mat(vec, matCol, padding, keel::MutArrayRef<Value>(b, N), mr); return moveValueOut<N>(b); }

// ── Error Correction Coding (Convolutional & Linear Block) ───────────────────

/// @brief Convert polynomial specification to convolutional trellis (`poly2trellis(ConstraintLength, CodeGenerator[, FeedbackConnection])`).
/// @param constraintLength    Scalar or vector constraint length(s).
/// @param codeGenerator       Octal generator polynomial vector/matrix.
/// @param feedbackConnection  Optional feedback connection (unsupported if nonempty).
/// @param mr                  Memory resource for output allocation (`nullptr` for process default).
/// @return                    Trellis structure.
[[nodiscard]] NUMKIT_COMM_API Value poly2trellis(const Value &constraintLength, const Value &codeGenerator, const Value &feedbackConnection = Value(), keel::Allocator *mr = nullptr);

/// @brief Convolutional encoder (`[code, fstate] = convenc(msg, trellis[, puncpat[, initState]])`).
/// @param msg        Binary input message vector.
/// @param trellis    Trellis structure.
/// @param puncPat    Optional puncture pattern.
/// @param initState  Optional initial encoder state.
/// @param outs       Output slice `[code[, fstate]]`.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
NUMKIT_COMM_API void convenc(const Value &msg, const Value &trellis, const Value &puncPat, const Value &initState, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param msg        Binary input message vector.
/// @param trellis    Trellis structure.
/// @param puncPat    Optional puncture pattern.
/// @param initState  Optional initial encoder state.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Encoded binary bit stream.
[[nodiscard]] inline Value convenc(const Value &msg, const Value &trellis, const Value &puncPat = Value(), const Value &initState = Value(), keel::Allocator *mr = nullptr) { Value o; convenc(msg, trellis, puncPat, initState, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref convenc returning `[code, fstate]`.
/// @tparam N         Number of outputs (`N == 2`).
/// @param msg        Binary input message vector.
/// @param trellis    Trellis structure.
/// @param puncPat    Optional puncture pattern.
/// @param initState  Optional initial encoder state.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Structured tuple `[code, fstate]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> convenc(const Value &msg, const Value &trellis, const Value &puncPat = Value(), const Value &initState = Value(), keel::Allocator *mr = nullptr) { Value b[N]; convenc(msg, trellis, puncPat, initState, keel::MutArrayRef<Value>(b, N), mr); return moveValueOut<N>(b); }

/// @brief Hard/soft/unquant Viterbi decoder (`[dec[, metric, states, inputs]] = vitdec(code, trellis, tblen, opmode, dectype[, ...])`).
/// @param code     Encoded symbol/LLR vector.
/// @param trellis  Trellis structure.
/// @param tblen    Traceback depth (`>= 1`).
/// @param opMode   Operation mode (`'cont'`, `'trunc'`, `'term'`).
/// @param decType  Decision type (`'hard'`, `'soft'`, `'unquant'`).
/// @param arg6     Optional argument 6 (`nsdec` or `puncpat`).
/// @param arg7     Optional argument 7.
/// @param arg8     Optional argument 8.
/// @param arg9     Optional argument 9.
/// @param arg10    Optional argument 10.
/// @param arg11    Optional argument 11.
/// @param outs     Output slice `[dec[, metric, states, inputs]]`.
/// @param mr       Memory resource for output allocation (`nullptr` for process default).
NUMKIT_COMM_API void vitdec(const Value &code, const Value &trellis, const Value &tblen, const Value &opMode, const Value &decType, const Value &arg6, const Value &arg7, const Value &arg8, const Value &arg9, const Value &arg10, const Value &arg11, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param code     Encoded bit/soft vector.
/// @param trellis  Trellis structure.
/// @param tblen    Traceback depth (`>= 1`).
/// @param opMode   Operation mode (`'cont'`, `'trunc'`, `'term'`).
/// @param decType  Decision type (`'hard'`, `'soft'`, `'unquant'`).
/// @param arg6     Optional argument 6.
/// @param arg7     Optional argument 7.
/// @param arg8     Optional argument 8.
/// @param arg9     Optional argument 9.
/// @param arg10    Optional argument 10.
/// @param arg11    Optional argument 11.
/// @param mr       Memory resource for output allocation (`nullptr` for process default).
/// @return         Decoded binary bit stream.
[[nodiscard]] inline Value vitdec(const Value &code, const Value &trellis, const Value &tblen, const Value &opMode, const Value &decType, const Value &arg6 = Value(), const Value &arg7 = Value(), const Value &arg8 = Value(), const Value &arg9 = Value(), const Value &arg10 = Value(), const Value &arg11 = Value(), keel::Allocator *mr = nullptr) { Value o; vitdec(code, trellis, tblen, opMode, decType, arg6, arg7, arg8, arg9, arg10, arg11, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref vitdec returning continuous state outputs.
/// @tparam N       Number of outputs (`2 <= N <= 4`).
/// @param code     Encoded bit/soft vector.
/// @param trellis  Trellis structure.
/// @param tblen    Traceback depth (`>= 1`).
/// @param opMode   Operation mode (`'cont'`).
/// @param decType  Decision type (`'hard'`, `'soft'`, `'unquant'`).
/// @param arg6     Optional argument 6.
/// @param arg7     Optional argument 7.
/// @param arg8     Optional argument 8.
/// @param arg9     Optional argument 9.
/// @param arg10    Optional argument 10.
/// @param arg11    Optional argument 11.
/// @param mr       Memory resource for output allocation (`nullptr` for process default).
/// @return         Structured tuple `[dec, metric, states, inputs]`.
template <keel::usize N> requires (N >= 2u && N <= 4u)
[[nodiscard]] inline ValueOut<N> vitdec(const Value &code, const Value &trellis, const Value &tblen, const Value &opMode, const Value &decType, const Value &arg6 = Value(), const Value &arg7 = Value(), const Value &arg8 = Value(), const Value &arg9 = Value(), const Value &arg10 = Value(), const Value &arg11 = Value(), keel::Allocator *mr = nullptr) { Value b[N]; vitdec(code, trellis, tblen, opMode, decType, arg6, arg7, arg8, arg9, arg10, arg11, keel::MutArrayRef<Value>(b, N), mr); return moveValueOut<N>(b); }

/// @brief Validate convolutional trellis structure (`[ok, err] = istrellis(t)`).
/// @param trellis  Candidate trellis structure.
/// @param outs     Output slice `[ok[, errMsg]]`.
/// @param mr       Memory resource for output allocation (`nullptr` for process default).
NUMKIT_COMM_API void istrellis(const Value &trellis, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param trellis  Candidate trellis structure.
/// @param mr       Memory resource for output allocation (`nullptr` for process default).
/// @return         Logical scalar `true` if \p trellis is a valid trellis struct.
[[nodiscard]] inline Value istrellis(const Value &trellis, keel::Allocator *mr = nullptr) { Value o; istrellis(trellis, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref istrellis returning `[ok, errMsg]`.
/// @tparam N       Number of outputs (`N == 2`).
/// @param trellis  Candidate trellis structure.
/// @param mr       Memory resource for output allocation (`nullptr` for process default).
/// @return         Structured tuple `[ok, errMsg]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> istrellis(const Value &trellis, keel::Allocator *mr = nullptr) { Value b[N]; istrellis(trellis, keel::MutArrayRef<Value>(b, N), mr); return moveValueOut<N>(b); }

/// @brief Systematic generator / parity-check matrix duality (`gen2par(mat)`).
/// @param mat  Binary systematic matrix (`G` or `H`).
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Dual binary matrix (`H` or `G`).
[[nodiscard]] NUMKIT_COMM_API Value gen2par(const Value &mat, keel::Allocator *mr = nullptr);

/// @brief Standard-array syndrome decoding table (`syndtable(h)`).
/// @param h   Binary parity-check matrix `(n - k) x n`.
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Binary coset-leader matrix `2^(n - k) x n`.
[[nodiscard]] NUMKIT_COMM_API Value syndtable(const Value &h, keel::Allocator *mr = nullptr);

/// @brief Hamming parity-check and generator matrices (`[h, g, n, k] = hammgen(m[, poly])`).
/// @param m     Parity-bit count (`2 <= m <= 16`).
/// @param poly  Optional primitive polynomial.
/// @param outs  Output slice `[h[, g[, n[, k]]]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_COMM_API void hammgen(const Value &m, const Value &poly, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param m     Parity-bit count (`2 <= m <= 16`).
/// @param poly  Optional primitive polynomial.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Parity-check matrix `h`.
[[nodiscard]] inline Value hammgen(const Value &m, const Value &poly = Value(), keel::Allocator *mr = nullptr) { Value o; hammgen(m, poly, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref hammgen returning `[h, g[, n[, k]]]`.
/// @tparam N    Number of outputs (`2 <= N <= 4`).
/// @param m     Parity-bit count (`2 <= m <= 16`).
/// @param poly  Optional primitive polynomial.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[h, g[, n[, k]]]`.
template <keel::usize N> requires (N >= 2u && N <= 4u)
[[nodiscard]] inline ValueOut<N> hammgen(const Value &m, const Value &poly = Value(), keel::Allocator *mr = nullptr) { Value b[N]; hammgen(m, poly, keel::MutArrayRef<Value>(b, N), mr); return moveValueOut<N>(b); }

/// @brief Cyclic code generator polynomials (`cyclpoly(n, k[, opt])`).
/// @param n    Codeword length.
/// @param k    Message length.
/// @param opt  `'min'`, `'max'`, or `'all'`.
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Row-wise binary generator polynomial(s).
[[nodiscard]] NUMKIT_COMM_API Value cyclpoly(const Value &n, const Value &k, const Value &opt = Value(), keel::Allocator *mr = nullptr);

/// @brief Cyclic parity-check and generator matrices (`[h, g, k] = cyclgen(n, poly[, opt])`).
/// @param n     Codeword length.
/// @param poly  Binary generator polynomial coefficients.
/// @param opt   `'system'` (default) or `'nonsystem'`.
/// @param outs  Output slice `[h[, g[, k]]]`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_COMM_API void cyclgen(const Value &n, const Value &poly, const Value &opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param n     Codeword length.
/// @param poly  Binary generator polynomial coefficients.
/// @param opt   `'system'` (default) or `'nonsystem'`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Parity-check matrix `h`.
[[nodiscard]] inline Value cyclgen(const Value &n, const Value &poly, const Value &opt = Value(), keel::Allocator *mr = nullptr) { Value o; cyclgen(n, poly, opt, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref cyclgen returning `[h, g[, k]]`.
/// @tparam N    Number of outputs (`2 <= N <= 3`).
/// @param n     Codeword length.
/// @param poly  Binary generator polynomial coefficients.
/// @param opt   `'system'` (default) or `'nonsystem'`.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Structured tuple `[h, g[, k]]`.
template <keel::usize N> requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> cyclgen(const Value &n, const Value &poly, const Value &opt = Value(), keel::Allocator *mr = nullptr) { Value b[N]; cyclgen(n, poly, opt, keel::MutArrayRef<Value>(b, N), mr); return moveValueOut<N>(b); }

/// @brief Linear block encoder (`[code, added] = encode(msg, n, k[, method[, opt]])`).
/// @param msg     Binary message matrix or vector.
/// @param n       Codeword length.
/// @param k       Message length.
/// @param method  Coding method (`'hamming/binary'`, `'linear/binary'`, `'cyclic/binary'`, etc.).
/// @param opt     Optional generator/polynomial argument.
/// @param outs    Output slice `[code[, added]]`.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
NUMKIT_COMM_API void encode(const Value &msg, const Value &n, const Value &k, const Value &method, const Value &opt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param msg     Binary message matrix or vector.
/// @param n       Codeword length.
/// @param k       Message length.
/// @param method  Coding method.
/// @param opt     Optional generator/polynomial argument.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Encoded codeword matrix/vector.
[[nodiscard]] inline Value encode(const Value &msg, const Value &n, const Value &k, const Value &method = Value(), const Value &opt = Value(), keel::Allocator *mr = nullptr) { Value o; encode(msg, n, k, method, opt, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref encode returning `[code, added]`.
/// @tparam N      Number of outputs (`N == 2`).
/// @param msg     Binary message matrix or vector.
/// @param n       Codeword length.
/// @param k       Message length.
/// @param method  Coding method.
/// @param opt     Optional generator/polynomial argument.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Structured tuple `[code, added]`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> encode(const Value &msg, const Value &n, const Value &k, const Value &method = Value(), const Value &opt = Value(), keel::Allocator *mr = nullptr) { Value b[N]; encode(msg, n, k, method, opt, keel::MutArrayRef<Value>(b, N), mr); return moveValueOut<N>(b); }

/// @brief Linear block decoder (`[msg, err] = decode(code, n, k[, method[, opt[, trt]]])`).
/// @param code    Received binary codeword matrix or vector.
/// @param n       Codeword length.
/// @param k       Message length.
/// @param method  Decoding method.
/// @param opt     Optional parity/generator/polynomial argument.
/// @param trt     Optional truth table.
/// @param outs    Output slice `[msg[, err]]`.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
NUMKIT_COMM_API void decode(const Value &code, const Value &n, const Value &k, const Value &method, const Value &opt, const Value &trt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
/// @param code    Received binary codeword matrix or vector.
/// @param n       Codeword length.
/// @param k       Message length.
/// @param method  Decoding method.
/// @param opt     Optional parity/generator/polynomial argument.
/// @param trt     Optional truth table.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Decoded message matrix/vector.
[[nodiscard]] inline Value decode(const Value &code, const Value &n, const Value &k, const Value &method = Value(), const Value &opt = Value(), const Value &trt = Value(), keel::Allocator *mr = nullptr) { Value o; decode(code, n, k, method, opt, trt, keel::MutArrayRef<Value>(&o, 1u), mr); return o; }

/// @brief Typed multi-output @ref decode returning `[msg, err[, ccode]]`.
/// @tparam N      Number of outputs (`2 <= N <= 3`).
/// @param code    Received binary codeword matrix or vector.
/// @param n       Codeword length.
/// @param k       Message length.
/// @param method  Decoding method.
/// @param opt     Optional parity/generator/polynomial argument.
/// @param trt     Optional truth table.
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Structured tuple `[msg, err[, ccode]]`.
template <keel::usize N> requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> decode(const Value &code, const Value &n, const Value &k, const Value &method = Value(), const Value &opt = Value(), const Value &trt = Value(), keel::Allocator *mr = nullptr) { Value b[N]; decode(code, n, k, method, opt, trt, keel::MutArrayRef<Value>(b, N), mr); return moveValueOut<N>(b); }

// ── RF Impairments, Visualization & System Object Constructors ───────────────

/// @brief Apply I/Q gain and phase imbalance (`iqimbal(x, ampImb[, phImb])`).
/// @param x       Input real or complex IQ signal.
/// @param ampImb  Amplitude imbalance in dB.
/// @param phImb   Phase imbalance in degrees (`0` default).
/// @param mr      Memory resource for output allocation (`nullptr` for process default).
/// @return        Complex impaired IQ signal.
[[nodiscard]] NUMKIT_COMM_API Value iqimbal(const Value &x, const Value &ampImb, const Value &phImb = Value(), keel::Allocator *mr = nullptr);

/// @brief Plot an eye diagram (`eyediagram(x, n[, period[, offset[, plotstring[, h]]]])`).
/// @param x           Non-empty real or complex signal array.
/// @param n           Samples per trace (`>= 1`).
/// @param period      Trace time period (`1` default).
/// @param offset      Sample offset (`0` default).
/// @param plotString  Optional line-style specification.
/// @param h           Optional target figure handle.
/// @param ctx         Plugin host context for plotting (`nullptr` suppresses graphics calls).
/// @param mr          Memory resource for output allocation (`nullptr` for process default).
/// @return            Figure handle when plotting is active, otherwise empty `Value`.
[[nodiscard]] NUMKIT_COMM_API Value eyediagram(const Value &x, const Value &n, const Value &period = Value(), const Value &offset = Value(), const Value &plotString = Value(), const Value &h = Value(), PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr);

/// @brief Plot a constellation scatter diagram (`scatterplot(x[, n[, offset[, plotstring[, h]]]])`).
/// @param x           Numeric signal vector/matrix.
/// @param n           Decimation factor (`1` default).
/// @param offset      Initial sample offset (`0` default).
/// @param plotString  Optional marker/color string (`'b.'` default).
/// @param h           Optional target figure handle.
/// @param ctx         Plugin host context for plotting (`nullptr` suppresses graphics calls).
/// @param mr          Memory resource for output allocation (`nullptr` for process default).
/// @return            Figure handle when plotting is active, otherwise empty `Value`.
[[nodiscard]] NUMKIT_COMM_API Value scatterplot(const Value &x, const Value &n = Value(), const Value &offset = Value(), const Value &plotString = Value(), const Value &h = Value(), PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr);

/// @brief Construct a `comm.BarkerCode` sequence generator (`comm.BarkerCode([opts...])`).
/// @param opts  Optional Name-Value property pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `comm.BarkerCode` System Object.
[[nodiscard]] NUMKIT_COMM_API Value barkerCode(keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Construct a `comm.DBPSKModulator` object (`comm.DBPSKModulator([opts...])`).
/// @param opts  Optional Name-Value property pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `comm.DBPSKModulator` System Object.
[[nodiscard]] NUMKIT_COMM_API Value dbpskModulator(keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Construct a `comm.DBPSKDemodulator` object (`comm.DBPSKDemodulator([opts...])`).
/// @param opts  Optional Name-Value property pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `comm.DBPSKDemodulator` System Object.
[[nodiscard]] NUMKIT_COMM_API Value dbpskDemodulator(keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Construct a `comm.QPSKModulator` object (`comm.QPSKModulator([opts...])`).
/// @param opts  Optional Name-Value property pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `comm.QPSKModulator` System Object.
[[nodiscard]] NUMKIT_COMM_API Value qpskModulator(keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Construct a `comm.QPSKDemodulator` object (`comm.QPSKDemodulator([opts...])`).
/// @param opts  Optional Name-Value property pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `comm.QPSKDemodulator` System Object.
[[nodiscard]] NUMKIT_COMM_API Value qpskDemodulator(keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Construct a `comm.RaisedCosineTransmitFilter` object (`comm.RaisedCosineTransmitFilter([opts...])`).
/// @param opts  Optional Name-Value property pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `comm.RaisedCosineTransmitFilter` System Object.
[[nodiscard]] NUMKIT_COMM_API Value raisedCosineTransmitFilter(keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Construct a `comm.RaisedCosineReceiveFilter` object (`comm.RaisedCosineReceiveFilter([opts...])`).
/// @param opts  Optional Name-Value property pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `comm.RaisedCosineReceiveFilter` System Object.
[[nodiscard]] NUMKIT_COMM_API Value raisedCosineReceiveFilter(keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Construct a `comm.AWGNChannel` object (`comm.AWGNChannel([opts...])`).
/// @param opts  Optional Name-Value property pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `comm.AWGNChannel` System Object.
[[nodiscard]] NUMKIT_COMM_API Value awgnChannel(keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Construct a `comm.CRCGenerator` object (`comm.CRCGenerator([opts...])`).
/// @param opts  Optional Name-Value property pairs or polynomial first argument.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `comm.CRCGenerator` System Object.
[[nodiscard]] NUMKIT_COMM_API Value crcGenerator(keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Construct a `comm.CRCDetector` object (`comm.CRCDetector([opts...])`).
/// @param opts  Optional Name-Value property pairs or polynomial first argument.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `comm.CRCDetector` System Object.
[[nodiscard]] NUMKIT_COMM_API Value crcDetector(keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Construct a `comm.OFDMModulator` object (`comm.OFDMModulator([opts...])`).
/// @param opts  Optional Name-Value property pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `comm.OFDMModulator` System Object.
[[nodiscard]] NUMKIT_COMM_API Value ofdmModulator(keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Construct a `comm.OFDMDemodulator` object (`comm.OFDMDemodulator([opts...])`).
/// @param opts  Optional Name-Value property pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `comm.OFDMDemodulator` System Object.
[[nodiscard]] NUMKIT_COMM_API Value ofdmDemodulator(keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Construct a `comm.ConstellationDiagram` scope (`comm.ConstellationDiagram([opts...])`).
/// @param opts  Optional Name-Value property pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `comm.ConstellationDiagram` System Object.
[[nodiscard]] NUMKIT_COMM_API Value constellationDiagram(keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Construct a `comm.SymbolSynchronizer` object (`comm.SymbolSynchronizer([opts...])`).
/// @param opts  Optional Name-Value property pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `comm.SymbolSynchronizer` System Object.
[[nodiscard]] NUMKIT_COMM_API Value symbolSynchronizer(keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @}

} // namespace numkit::comm
