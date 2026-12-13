#pragma once

#include <juce_dsp/juce_dsp.h>

#include <array>
#include <cstddef>
#include <cstdint>

namespace realtime_midi
{
class MlPitchDetector
{
public:
    static constexpr int modelRate = 44100;
    static constexpr int windowSize = 1024;
    static constexpr int hopSize = 256;

    struct Event
    {
        int voice;
        int pitch;
        bool on;
    };
    struct Events
    {
        std::array<Event, 4> values{};
        std::size_t count = 0;
    };

    MlPitchDetector();
    void prepare(double sampleRate) noexcept;
    void setControls(float threshold, bool normalize) noexcept
    {
        attackThreshold = threshold;
        autoLevel = normalize;
    }
    void setControls(float threshold, bool normalize, float normalizedActivityThreshold) noexcept
    {
        setControls(threshold, normalize);
        normalizedActivity = normalizedActivityThreshold;
    }
    void reset() noexcept;
    Events push(float sample) noexcept;

private:
    static constexpr int firstPitch = 24;
    static constexpr int pitches = 65;
    static constexpr int fftOrder = 12;
    static constexpr int fftSize = 1 << fftOrder;
    static constexpr int historyLength = 16;
    static constexpr int encodedSize = 16;

    struct Bin
    {
        int index;
        float fraction;
    };
    struct Voice
    {
        int pitch = -1;
        std::uint64_t started = 0;
        int quietFrames = 0;
    };

    void pushModelSample(float sample, Events& events) noexcept;
    void analyse(Events& events) noexcept;
    float band(Bin bin) const noexcept;

    juce::dsp::FFT fft{fftOrder};
    std::array<juce::dsp::Complex<float>, fftSize> fftInput{}, fftOutput;
    std::array<float, fftSize / 2 + 1> magnitude;
    std::array<float, windowSize> taper, audio{};
    std::array<std::array<Bin, 24>, pitches> bins;
    std::array<std::array<std::array<float, encodedSize>, pitches>, historyLength> history{};
    std::array<bool, pitches> previousHigh{};
    std::array<Voice, 2> voices{};
    int write = 0, hop = 0;
    std::uint64_t frame = 0;
    double hostStep = 1.0, untilNext = 0.0;
    float previousSample = 0.0f;
    float attackThreshold;
    float normalizedActivity;
    double peakEnvelope = 0.0;
    double hopPeak = 0.0;
    bool autoLevel = false;
    bool havePrevious = false;
};
}
