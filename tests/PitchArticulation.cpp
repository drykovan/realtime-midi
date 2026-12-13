#include "PitchDetector.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

struct Event { double time; int note; };
std::vector<Event> detect(const std::vector<float>& samples, int rate, bool continuous = false) {
    realtime_midi::PitchDetector detector;
    detector.enableSustain(.28f, .007f);
    detector.enableContinuousPitchTracking(continuous);
    detector.setControls(75, 45);
    detector.prepare(rate);
    std::vector<Event> events;
    for (std::size_t i = 0; i < samples.size(); ++i) {
        auto e = detector.push(samples[i]);
        if (e.emit) events.push_back({double(i) / rate, e.root});
    }
    return events;
}
int noteOns(const std::vector<Event>& events) {
    int count = 0;
    for (auto e : events) count += e.note >= 0;
    return count;
}
// Fixtures are mono little-endian PCM16 WAV, with a canonical 44-byte header.
std::vector<float> fixture(const char* name) {
    std::ifstream f(std::string(PITCH_FIXTURE_DIR) + "/" + name, std::ios::binary);
    if (!f) throw std::runtime_error("Missing recorded pluck fixture");
    f.seekg(44);
    std::vector<float> samples;
    unsigned char bytes[2];
    while (f.read(reinterpret_cast<char*>(bytes), 2)) {
        auto value = static_cast<std::int16_t>(unsigned(bytes[0]) | unsigned(bytes[1]) << 8);
        samples.push_back(value / 32768.0f);
    }
    return samples;
}
void recordings(bool continuous = false) {
    const auto fast = detect(fixture("jaw-fast-plucks.wav"), 44100, continuous);
    if (noteOns(fast) != 20) throw std::runtime_error("Recorded fast series: expected 20 attacks, got " + std::to_string(noteOns(fast)));
    for (auto e : fast)
        if (e.note >= 0 && e.note != 44) throw std::runtime_error("Recorded fast series: pitch changed on a tail");
    const auto single = detect(fixture("jaw-single-tail.wav"), 44100, continuous);
    if (noteOns(single) != 1) throw std::runtime_error("One recorded pluck retriggered on its decay");
    if (single.empty() || single.back().note >= 0) throw std::runtime_error("Recorded tail did not release");
}
void repeatedPlucks(int rate, double interval, bool continuous = false) {
    constexpr double pi = 3.14159265358979323846;
    std::vector<float> samples(rate * 2);
    const int count = 8;
    for (int i = 0; i < int(samples.size()); ++i) {
        double t = double(i) / rate, value = 0;
        for (int j = 0; j < count; ++j) {
            const double age = t - (.1 + j * interval);
            if (age < 0) continue;
            const double phase = 2 * pi * 110 * t;
            const double amplitude = j % 3 == 1 ? .09 : .15;
            value += amplitude * std::exp(-age / .055) * (std::sin(phase) + .4 * std::sin(3 * phase));
        }
        samples[i] = float(value);
    }
    const auto events = detect(samples, rate, continuous);
    if (noteOns(events) != count) throw std::runtime_error("Rapid plucks lost or doubled: " + std::to_string(rate) + " Hz, interval " + std::to_string(interval) + ", got " + std::to_string(noteOns(events)));
}
void sustainedRelease(int rate, bool continuous = false) {
    constexpr double pi = 3.14159265358979323846;
    std::vector<float> samples(rate * 2);
    for (int i = rate / 10; i < rate; ++i)
        samples[i] = .1f * std::sin(2 * pi * 110 * (i - rate / 10) / rate);
    const auto events = detect(samples, rate, continuous);
    if (events.size() != 2 || events.front().note < 0 || events.back().note != -1)
        throw std::runtime_error("A sustained note retriggered or did not release");
    if (events.back().time < 1 || events.back().time > 1.15)
        throw std::runtime_error("Sustain ended early or release was delayed");
}
void beatingTail(int rate, bool continuous = false) {
    constexpr double pi = 3.14159265358979323846;
    std::vector<float> samples(rate * 3);
    for (int i = rate / 10; i < rate * 2; ++i) {
        const double t = double(i) / rate - .1;
        const double envelope = .12 * std::exp(-t / .7) * (1 + .3 * std::sin(2 * pi * 8 * t));
        samples[i] = float(envelope * (std::sin(2 * pi * 110 * t) + .3 * std::sin(2 * pi * 330 * t)));
    }
    const auto events = detect(samples, rate, continuous);
    if (noteOns(events) != 1) throw std::runtime_error("Amplitude beating was mistaken for another pluck");
    if (events.empty() || events.back().note >= 0) throw std::runtime_error("Beating tail did not release");
}
void legatoMelody(int rate) {
    constexpr double pi = 3.14159265358979323846;
    const int pitches[] = {57, 59, 60, 57, 69};
    constexpr double start = .1, duration = .3;
    std::vector<float> samples(rate * 2);
    double phase = 0;
    for (int i = 0; i < int(samples.size()); ++i) {
        const double t = double(i) / rate;
        if (t < start || t >= start + 5 * duration) continue;
        const int index = std::min(4, int((t - start) / duration));
        const double frequency = 440 * std::pow(2., (pitches[index] - 69) / 12.);
        phase += 2 * pi * frequency / rate;
        // Continuous phase and level: pitch changes without a fresh pluck.
        samples[i] = float(.12 * (std::sin(phase) + .25 * std::sin(3 * phase)));
    }
    const auto events = detect(samples, rate, true);
    int index = 0;
    for (auto e : events) {
        if (e.note < 0) {
            if (e.time < start + 5 * duration)
                throw std::runtime_error("Legato melody released between notes");
            continue;
        }
        if (index >= 5 || e.note != pitches[index])
            throw std::runtime_error("Legato pitch was missed, doubled, or unstable");
        const double onset = start + index * duration;
        if (e.time < onset || e.time - onset > .100)
            throw std::runtime_error("Legato pitch transition exceeded 100 ms latency");
        ++index;
    }
    if (index != 5 || events.back().note >= 0)
        throw std::runtime_error("Legato melody was not followed to its end");
}

void rejectBriefPitchExcursion(int rate) {
    constexpr double pi = 3.14159265358979323846;
    std::vector<float> samples(rate * 2);
    double phase = 0;
    for (int i = rate / 10; i < rate; ++i) {
        const double t = double(i) / rate;
        const double frequency = t >= .5 && t < .515 ? 246.94165 : 220.;
        phase += 2 * pi * frequency / rate;
        samples[i] = float(.12 * std::sin(phase));
    }
    const auto events = detect(samples, rate, true);
    if (noteOns(events) != 1 || events.front().note != 57)
        throw std::runtime_error("A 15 ms pitch excursion generated an extra MIDI note");
}
void classifyUpperAttack(bool delayed)
{
    constexpr int rate = 44100;
    constexpr double pi = 3.14159265358979323846;
    realtime_midi::PitchDetector detector;
    detector.prepare(rate);
    detector.enableUpperNoteClassification();
    int fundamentals = 0, overtones = 0, independent = 0;
    for (int i = 0; i < rate / 2; ++i)
    {
        const double time = double(i) / rate;
        const double phase = 2.0 * pi * 220.0 * time;
        const double upperStart = delayed ? 0.18 : 0.05;
        const auto change = detector.push(static_cast<float>(
            (time >= 0.05 ? 0.10 * std::sin(phase) : 0.0)
            + (time >= upperStart ? 0.13 * std::sin(2.0 * phase) : 0.0)));
        if (!change.emit || change.root < 0)
            continue;
        if (change.root != 57)
            throw std::runtime_error("Upper attack displaced the lower fundamental");
        ++fundamentals;
        overtones += change.overtone == 69;
        independent += change.independentUpper == 69;
        if (change.independentUpper == 69 && time < upperStart)
            throw std::runtime_error("Upper note emitted before its attack");
    }
    if (fundamentals != (delayed ? 2 : 1) || overtones != (delayed ? 0 : 1)
        || independent != (delayed ? 1 : 0))
        throw std::runtime_error("Shared and independent octave attacks were classified incorrectly");
}

int main() {
    try {
        classifyUpperAttack(false);
        classifyUpperAttack(true);
        recordings();
        recordings(true);
        for (int rate : {44100, 44101, 48000, 96000}) {
            for (double interval : {.08, .10, .15}) repeatedPlucks(rate, interval);
            sustainedRelease(rate);
            beatingTail(rate);
            for (double interval : {.08, .10, .15}) repeatedPlucks(rate, interval, true);
            sustainedRelease(rate, true);
            beatingTail(rate, true);
            legatoMelody(rate);
            rejectBriefPitchExcursion(rate);
        }
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
