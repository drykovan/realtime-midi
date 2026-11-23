#include "PitchDetector.h"

#include <algorithm>
#include <cmath>

namespace realtime_midi
{
namespace
{
constexpr double pi = 3.14159265358979323846;
constexpr double hintBoost = 1.15;

int midi(double frequency)
{
    return std::clamp(static_cast<int>(std::lround(69.0 + 12.0 * std::log2(frequency / 440.0))), 0, 127);
}
}

void PitchDetector::setControls(float sensitivityPercent, float windowMs) noexcept
{
    const auto adjustment = (std::clamp(sensitivityPercent, 0.0f, 100.0f) - defaultSensitivity) / 100.0f;
    relativeRise = 1.62f - 0.7f * adjustment;
    attackFloor = 0.00065f * (1.0f - adjustment);
    requestedWindowMs = std::clamp(windowMs, minWindowMs, maxWindowMs);
}

void PitchDetector::updateWindow() noexcept
{
    const auto requestedSize = std::clamp(static_cast<int>(rate * (requestedWindowMs / 1000.0)), 1,
                                          static_cast<int>(frame.size()));
    if (size == requestedSize)
        return;

    size = requestedSize;
    for (int i = 0; i < size; ++i)
        window[i] = static_cast<float>(0.5 - 0.5 * std::cos(2.0 * pi * i / size));
}

void PitchDetector::enableSustain(float fullVelocityRms, float minVelocityRms) noexcept
{
    sustain = true;
    velocityReferenceRms = std::clamp(fullVelocityRms, 0.001f, 1.0f);
    velocityFloorRms = std::clamp(minVelocityRms, 0.0f, velocityReferenceRms * 0.99f);
}

void PitchDetector::prepare(double sampleRate) noexcept
{
    stride = std::max(1, static_cast<int>(std::lround(sampleRate / 10000.0)));
    rate = sampleRate / stride;
    updateWindow();
    maxLag = std::min(static_cast<int>(rate / 45.0), static_cast<int>(difference.size()) - 1);
    fastStep = static_cast<float>(1.0 - std::exp(-1.0 / (rate * 0.002)));
    slowStep = static_cast<float>(1.0 - std::exp(-1.0 / (rate * 0.036)));
    levelStep = static_cast<float>(1.0 - std::exp(-1.0 / (rate * 0.018)));
    reset();
}

void PitchDetector::reset() noexcept
{
    fast = slow = level = last = sum = attackEnergy = 0.0f;
    attackSamples = 0;
    count = collected = cooldown = quiet = age = 0;
    capturing = sounding = retried = false;
    attackArmed = true;
    recentRoot = 0.0;
    rootAge = 0;
}

PitchDetector::Change PitchDetector::push(float input) noexcept
{
    if (rate <= 0.0)
        return {};

    sum += input;
    if (++count < stride)
        return {};

    const float sample = sum / stride;
    sum = 0.0f;
    count = 0;
    const float edge = std::abs(sample - last);
    last = sample;
    fast += fastStep * (edge - fast);
    slow += slowStep * (edge - slow);
    level += levelStep * (std::abs(sample) - level);

    if (rootAge > 0)
        --rootAge;
    if (cooldown > 0)
        --cooldown;
    if (sustain && fast <= std::max(attackFloor, slow * 1.13f))
        attackArmed = true;
    if (!capturing && cooldown == 0 && attackArmed && fast > std::max(attackFloor, slow * relativeRise))
    {
        updateWindow();
        collected = 0;
        attackEnergy = 0.0f;
        attackSamples = 0;
        capturing = true;
        retried = false;
        if (sustain)
            attackArmed = false;
        cooldown = static_cast<int>(rate * (sustain ? 0.065 : 0.09));
    }

    if (capturing)
    {
        if (sustain && attackSamples < rate * 0.030)
        {
            attackEnergy += sample * sample;
            ++attackSamples;
        }
        frame[collected++] = sample;
        if (collected == size)
        {
            capturing = false;
            auto change = estimate();
            if (!change.emit && !retried)
            {
                // Give the pitched tail one more look after the noisy attack.
                const int shift = std::max(1, size / 3);
                std::move(frame.begin() + shift, frame.begin() + size, frame.begin());
                collected = size - shift;
                capturing = retried = true;
            }
            if (change.emit)
            {
                if (sustain)
                {
                    change.attackRms = std::sqrt(attackEnergy / attackSamples);
                    const float scaled = std::clamp(
                        (change.attackRms - velocityFloorRms) / (velocityReferenceRms - velocityFloorRms),
                        0.0f, 1.0f);
                    change.velocity = 1 + static_cast<int>(std::lround(126.0f * std::pow(scaled, 1.5f)));
                }
                sounding = true;
                quiet = age = 0;
                return change;
            }
        }
    }

    if (sounding)
    {
        quiet = level < 0.0014f ? quiet + 1 : 0;
        if ((!sustain && ++age >= rate * 0.45) || quiet >= rate * 0.045)
        {
            sounding = false;
            return {true, -1, -1};
        }
    }
    return {};
}

double PitchDetector::harmonicPower(double frequency) const noexcept
{
    const double coefficient = 2.0 * std::cos(2.0 * pi * frequency / rate);
    double previous = 0.0, before = 0.0;
    for (int i = 0; i < size; ++i)
    {
        const double next = tapered[i] + coefficient * previous - before;
        before = previous;
        previous = next;
    }
    return std::max(0.0, previous * previous + before * before - coefficient * previous * before);
}

PitchDetector::Harmonics PitchDetector::measureHarmonics(double root, bool countSupport) const noexcept
{
    Harmonics result;
    const int last = std::min(32, static_cast<int>(std::min(3600.0, rate * 0.44) / root));
    std::array<double, 32> power{};
    std::array<double, 33> gap{};
    double overtoneScore = 0.0;
    gap[0] = harmonicPower(root * 0.5);
    for (int h = 1; h <= last; ++h)
    {
        const double hz = h * root;
        const auto index = static_cast<std::size_t>(h - 1);
        const double value = harmonicPower(hz);
        power[index] = value;
        result.onGrid += value;
        result.between += gap[index];
        if (h >= 2 && value > result.brightest)
        {
            result.brightest = value;
            result.overtone = midi(hz);
        }
        if (h < last || countSupport)
            gap[index + 1] = harmonicPower(hz + root * 0.5);
    }
    for (int h = 2; overtoneHints.any() && h <= last; ++h)
    {
        const auto value = power[static_cast<std::size_t>(h - 1)];
        if (value < result.onGrid * 0.12)
            continue;
        const auto note = midi(h * root);
        const auto score = value * (overtoneHints[note] ? hintBoost : 1.0);
        if (score > overtoneScore)
        {
            overtoneScore = score;
            result.overtone = note;
        }
    }
    if (countSupport)
    {
        const auto dominant = *std::max_element(power.begin(), power.end());
        // An occupied bin must stand above its local noise floor on both sides.
        for (int index = 0; index < last; ++index)
            if (power[index] >= dominant * 0.06
                && power[index] > 3.0 * std::max(gap[index], gap[index + 1]))
                ++result.supported;
    }
    return result;
}

PitchDetector::Change PitchDetector::estimate() noexcept
{
    const int support = size - maxLag;
    if (support <= 0)
        return {};

    double cumulative = 0.0;
    difference[0] = 1.0;
    for (int lag = 1; lag <= maxLag; ++lag)
    {
        double energy = 0.0;
        for (int i = 0; i < support; ++i)
        {
            const double delta = frame[i] - frame[i + lag];
            energy += delta * delta;
        }
        cumulative += energy;
        difference[lag] = cumulative > 0.0 ? energy * lag / cumulative : 1.0;
    }

    double spectralEnergy = 0.0;
    for (int i = 0; i < size; ++i)
    {
        tapered[i] = frame[i] * window[i];
        spectralEnergy += tapered[i] * tapered[i];
    }
    spectralEnergy *= size / 3.0;

    const int minLag = std::max(2, static_cast<int>(rate / 1000.0));
    double bestScore = 0.0, bestRoot = 0.0;
    Change best{};
    // Check multiple plausible periods. Comparing on-grid energy with the
    // halfway points helps reject octaves when odd harmonics are present.
    for (int lag = minLag; lag < maxLag; ++lag)
    {
        const double center = difference[lag];
        const double left = difference[lag - 1], right = difference[lag + 1];
        if (center >= 0.28 || center > left || center >= right)
            continue;
        const double period = lag + 0.5 * (left - right) / (left + right - 2.0 * center);
        const double root = rate / period;
        const auto harmonics = measureHarmonics(root, false);
        if (harmonics.onGrid < 1e-8)
            continue;
        const double agreement = harmonics.onGrid / (harmonics.onGrid + harmonics.between);
        const double coverage = std::min(1.0, harmonics.onGrid / spectralEnergy);
        const auto note = midi(root);
        const double score = (1.0 - center) * agreement * coverage
                           * (fundamentalHints[note] ? hintBoost : 1.0);
        if (agreement >= 0.68 && coverage >= 0.37 && score > bestScore * 1.015)
        {
            bestScore = score;
            bestRoot = root;
            best = {true, midi(root), harmonics.brightest >= harmonics.onGrid * 0.12
                                          ? harmonics.overtone : -1};
        }
    }
    if (best.emit)
    {
        recentRoot = bestRoot;
        rootAge = static_cast<int>(2.5 * rate);
    }
    else if (rootAge > 0 && spectralEnergy > 1e-8)
    {
        // A weak pluck can retain a harmonic comb even if period confidence
        // dropped. Reuse a recent root only with fresh spectral evidence.
        const auto harmonics = measureHarmonics(recentRoot, true);
        if (harmonics.supported >= 3 && harmonics.onGrid >= spectralEnergy * 0.38
            && harmonics.onGrid >= harmonics.between * 2.8)
        {
            best = {true, midi(recentRoot), harmonics.brightest >= harmonics.onGrid * 0.12
                                               ? harmonics.overtone : -1};
        }
    }
    return best;
}
}
