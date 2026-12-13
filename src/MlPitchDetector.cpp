#include "MlPitchDetector.h"
#include "PitchSharedWeights.h"

#include <algorithm>
#include <cmath>

namespace realtime_midi
{
namespace
{
// Match the causal envelope used to evaluate the embedded pitch-shared checkpoint.
constexpr double targetPeak = 0.12;
constexpr double gainLimit = 3.9810717055349722; // 12 dB
constexpr double releaseSeconds = 0.75;
const double peakDecay = std::exp(-double(MlPitchDetector::hopSize)
                                  / (MlPitchDetector::modelRate * releaseSeconds));

template <std::size_t Outputs, std::size_t Inputs>
std::array<float, Outputs> linear(const std::array<float, Inputs>& input,
                                 const std::array<float, Outputs * Inputs>& weights,
                                 const std::array<float, Outputs>& bias) noexcept
{
    auto output = bias;
    for (std::size_t row = 0; row < Outputs; ++row)
    {
        float sum = 0.0f;
        for (std::size_t column = 0; column < Inputs; ++column)
            sum += input[column] * weights[row * Inputs + column];
        output[row] += sum;
    }
    return output;
}

float sigmoid(float x) noexcept
{
    return 1.0f / (1.0f + std::exp(-x));
}

void silu(float& x) noexcept
{
    x *= sigmoid(x);
}
}

MlPitchDetector::MlPitchDetector()
    : attackThreshold(ml_weights::onset), normalizedActivity(ml_weights::activity)
{
    constexpr auto twoPi = juce::MathConstants<double>::twoPi;
    for (int i = 0; i < windowSize; ++i)
        taper[i] = static_cast<float>(0.5 - 0.5 * std::cos(twoPi * i / (windowSize - 1)));

    constexpr std::array subpartials{0.5, 1.5, 2.5, 1.0 / 3, 2.0 / 3, 4.0 / 3};
    const auto bin = [](double frequency)
    {
        const auto location = frequency * fftSize / modelRate;
        const auto index = static_cast<int>(location);
        return Bin{index, static_cast<float>(location - index)};
    };
    for (int pitch = 0; pitch < pitches; ++pitch)
    {
        const auto base = 440.0 * std::exp2((firstPitch + pitch - 69) / 12.0);
        for (int h = 0; h < 6; ++h)
        {
            const auto center = base * (h + 1);
            const auto shoulder = std::max(0.8 * modelRate / windowSize, 0.028 * center);
            bins[pitch][h] = bin(center);
            bins[pitch][h + 6] = bin(std::max(0.0, center - shoulder));
            bins[pitch][h + 12] = bin(center + shoulder);
            bins[pitch][h + 18] = bin(base * subpartials[h]);
        }
    }
}

void MlPitchDetector::prepare(double sampleRate) noexcept
{
    hostStep = std::max(8000.0, sampleRate) / modelRate;
    reset();
}

void MlPitchDetector::reset() noexcept
{
    audio.fill(0.0f);
    previousHigh.fill(false);
    voices = {};
    frame = 0;
    write = hop = 0;
    peakEnvelope = targetPeak;
    hopPeak = 0.0;
    havePrevious = false;
}

MlPitchDetector::Events MlPitchDetector::push(float sample) noexcept
{
    Events events;
    if (hostStep == 1.0)
    {
        pushModelSample(sample, events);
    }
    else if (!havePrevious)
    {
        pushModelSample(sample, events);
        previousSample = sample;
        untilNext = hostStep;
        havePrevious = true;
    }
    else
    {
        // Use the two most recent host samples. Emit any resulting MIDI
        // at the current host sample, once both inputs are available.
        while (untilNext <= 1.0)
        {
            const auto fraction = static_cast<float>(untilNext);
            pushModelSample(previousSample + fraction * (sample - previousSample), events);
            untilNext += hostStep;
        }
        untilNext -= 1.0;
        previousSample = sample;
    }
    return events;
}

void MlPitchDetector::pushModelSample(float sample, Events& events) noexcept
{
    audio[write] = sample;
    if (autoLevel)
        hopPeak = std::max(hopPeak, std::abs(static_cast<double>(sample)));
    write = (write + 1) % windowSize;
    if (++hop == hopSize)
    {
        hop = 0;
        analyse(events);
        ++frame;
    }
}

float MlPitchDetector::band(Bin bin) const noexcept
{
    return std::log1p(magnitude[bin.index] * (1.0f - bin.fraction) + magnitude[bin.index + 1] * bin.fraction);
}

void MlPitchDetector::analyse(Events& events) noexcept
{
    for (int i = 0; i < windowSize; ++i)
        fftInput[i] = audio[(write + i) % windowSize] * taper[i];

    fft.perform(fftInput.data(), fftOutput.data(), false);
    auto scale = 0.5f;
    if (autoLevel)
    {
        peakEnvelope = std::max({hopPeak, peakEnvelope * peakDecay, targetPeak / gainLimit});
        hopPeak = 0.0;
        scale *= static_cast<float>(std::max(targetPeak / peakEnvelope, 1.0 / gainLimit));
    }
    for (std::size_t i = 0; i < magnitude.size(); ++i)
        magnitude[i] = scale * std::abs(fftOutput[i]);
    const auto loudness = std::log1p(*std::max_element(magnitude.begin(), magnitude.end()));

    constexpr std::array delays{0, 1, 3, 8, 16};
    constexpr std::array<float, encodedSize> zeros{};
    std::array<float, pitches> activity;
    struct Candidate { int pitch; float score; };
    std::array<Candidate, pitches> candidates;
    std::size_t count = 0;
    const auto activityThreshold = autoLevel ? normalizedActivity : ml_weights::activity;

    for (int pitch = 0; pitch < pitches; ++pitch)
    {
        const auto& pitchBins = bins[pitch];
        std::array<float, 20> input;
        for (int h = 0; h < 6; ++h)
        {
            input[h] = band(pitchBins[h]);
            input[h + 6] = input[h] - 0.5f * (band(pitchBins[h + 6]) + band(pitchBins[h + 12]));
            input[h + 12] = band(pitchBins[h + 18]);
        }
        input[18] = -1.0f + 2.0f * pitch / (pitches - 1);
        input[19] = loudness;
        auto encoded = linear(input, ml_weights::encode_weight, ml_weights::encode_bias);
        for (auto& value : encoded)
            silu(value);

        std::array<float, encodedSize * delays.size()> context;
        for (std::size_t i = 0; i < delays.size(); ++i)
        {
            const auto delay = static_cast<std::uint64_t>(delays[i]);
            const auto& tap = delay == 0 ? encoded : frame < delay ? zeros
                            : history[(frame - delay) % historyLength][pitch];
            std::copy(tap.begin(), tap.end(), context.begin() + i * encodedSize);
        }
        history[frame % historyLength][pitch] = encoded;

        auto mixed = linear(context, ml_weights::mix_weight, ml_weights::mix_bias);
        for (auto& value : mixed)
            silu(value);
        const auto logits = linear(mixed, ml_weights::head_weight, ml_weights::head_bias);
        const auto attack = sigmoid(logits[0]);
        activity[pitch] = sigmoid(logits[1]);
        const auto high = attack >= attackThreshold;
        if (high && !previousHigh[pitch] && activity[pitch] >= activityThreshold)
            candidates[count++] = {pitch, attack * activity[pitch]};
        previousHigh[pitch] = high;
    }

    for (std::size_t i = 0; i < voices.size(); ++i)
    {
        auto& voice = voices[i];
        if (voice.pitch < 0)
            continue;
        voice.quietFrames = activity[voice.pitch] < activityThreshold * 0.65f ? voice.quietFrames + 1 : 0;
        if (voice.quietFrames >= 3)
        {
            events.values[events.count++] = {static_cast<int>(i), voice.pitch + firstPitch, false};
            voice = {};
        }
    }
    std::sort(candidates.begin(), candidates.begin() + count, [](Candidate a, Candidate b)
    {
        return a.score == b.score ? a.pitch < b.pitch : a.score > b.score;
    });
    for (std::size_t i = 0; i < count; ++i)
    {
        const auto pitch = candidates[i].pitch;
        auto found = std::find_if(voices.begin(), voices.end(), [pitch](const auto& voice) { return voice.pitch == pitch; });
        if (found != voices.end())
        {
            if (frame - found->started < 5)
                continue;
            events.values[events.count++] = {static_cast<int>(found - voices.begin()), pitch + firstPitch, false};
        }
        else
        {
            found = std::find_if(voices.begin(), voices.end(), [](const auto& voice) { return voice.pitch < 0; });
            if (found == voices.end())
                continue;
        }
        *found = {pitch, frame, 0};
        events.values[events.count++] = {static_cast<int>(found - voices.begin()), pitch + firstPitch, true};
    }
}
}
