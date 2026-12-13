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

double frequencyForNote(int note)
{
    return 440.0 * std::exp2((note - 69) / 12.0);
}

int frequencyBand(double hz)
{
    return std::clamp(static_cast<int>(std::log2(hz / 80.0)), 0, 5);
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
    trackingPosition = trackingFilled = trackingHop = 0;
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
    edgeBackgroundStep = static_cast<float>(1.0 - std::exp(-1.0 / (rate * 0.008)));
    levelStep = static_cast<float>(1.0 - std::exp(-1.0 / (rate * 0.018)));
    reset();
}

void PitchDetector::reset() noexcept
{
    fast = slow = level = last = sum = attackEnergy = 0.0f;
    onsetLevel = onsetBackground = edgeBackground = 0.0f;
    captureRetries = 0;
    beforeAttackSize = 0;
    attackPowerLength = 0;
    beforeAttackPower = lastAttackPower = 0.0;
    soundingRootHz = 0.0;
    rootRelease = upperRelease = {};
    tail = {};
    periodHistory.fill(0.0f);
    periodPosition = predictionWarmup = 0;
    predictionFast = predictionSlow = 0.0f;
    attackSamples = 0;
    count = collected = cooldown = quiet = 0;
    capturing = sounding = retried = false;
    attackArmed = true;
    recentRoot = 0.0;
    rootAge = 0;
    trackingPosition = trackingFilled = trackingHop = 0;
    candidateNote = trackedNote = -1;
    candidateFrames = unvoicedSamples = trackedVelocity = 0;
    estimatedRoot = 0.0;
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
    onsetLevel += fastStep * (std::abs(sample) - onsetLevel);
    onsetBackground += slowStep * (std::abs(sample) - onsetBackground);
    edgeBackground += edgeBackgroundStep * (edge - edgeBackground);

    // A weaker fresh pluck may not beat the edge-ratio threshold while a
    // previous note rings. Compare against the preceding pitch period: a
    // periodic tail largely predicts itself, a new attack does not.
    bool periodNovelty = false;
    if (sustain && rootAge > 0 && recentRoot > 0.0)
    {
        const double delay = std::clamp(rate / recentRoot, 1.0, double(periodHistory.size() - 2));
        const int whole = static_cast<int>(delay);
        const float fraction = float(delay - whole);
        const int a = (periodPosition + int(periodHistory.size()) - whole) % int(periodHistory.size());
        const int b = (a + int(periodHistory.size()) - 1) % int(periodHistory.size());
        const float predicted = periodHistory[a] + fraction * (periodHistory[b] - periodHistory[a]);
        const float residual = std::abs(sample - predicted);
        predictionFast += fastStep * (residual - predictionFast);
        predictionSlow += slowStep * (residual - predictionSlow);
        if (predictionWarmup > 0)
        {
            --predictionWarmup;
            predictionSlow = std::max(predictionSlow, predictionFast);
        }
        else
        {
            periodNovelty = predictionFast > std::max(predictionSlow * 2.7f, onsetLevel * .20f);
        }
    }
    periodHistory[periodPosition] = sample;
    periodPosition = (periodPosition + 1) % int(periodHistory.size());
    if (rootAge > 0)
        --rootAge;
    if (cooldown > 0)
        --cooldown;
    if (sustain && fast <= std::max(attackFloor, slow * 1.13f))
        attackArmed = true;
    // Tail beating or a vowel change can raise edge energy alone. Require a
    // sharp rise against an 8 ms background AND a fresh amplitude rise. This
    // leaves the inter-attack interval unchanged instead of extending a lockout.
    const bool freshPluck = onsetLevel > onsetBackground * 1.3f
                         && (fast > edgeBackground * 1.8f || periodNovelty);
    const bool newAttack = (!capturing || sustain) && cooldown == 0 && attackArmed
                       && fast > std::max(attackFloor, slow * relativeRise) && (!sustain || freshPluck);
    if (learnProfile && !newAttack && tail.harmonic > 0)
        updateTailProfile();
    if (sustain && continuousPitch && !capturing && !newAttack)
        return trackSample(sample);
    if (newAttack)
    {
        tail = {};
        updateWindow();
        beforeAttackPower = 0.0;
        attackPowerLength = classifyUpperNotes && !sustain
                          ? std::min({size, static_cast<int>(rate * .023),
                                      static_cast<int>(periodHistory.size()) - 1})
                          : 0;
        if (rootAge > 0 && attackPowerLength > 0)
        {
            const auto capacity = static_cast<int>(periodHistory.size());
            const auto start = periodPosition + capacity - attackPowerLength - 1;
            for (int i = 0; i < attackPowerLength; ++i)
            {
                const auto value = periodHistory[(start + i) % capacity];
                beforeAttackPower += value * value;
            }
            beforeAttackPower /= attackPowerLength;
        }
        beforeAttackSize = 0;
        if (classifyUpperNotes && sounding && soundingRootHz > 0.0)
        {
            beforeAttackSize = std::min({size, static_cast<int>(beforeAttack.size()),
                                         static_cast<int>(rate * 0.023)});
            const auto historySize = static_cast<int>(periodHistory.size());
            const auto start = periodPosition + historySize - beforeAttackSize - 1;
            for (int i = 0; i < beforeAttackSize; ++i)
                beforeAttack[i] = periodHistory[(start + i) % historySize];
        }
        collected = 0;
        attackEnergy = 0.0f;
        attackSamples = 0;
        capturing = true;
        retried = false;
        captureRetries = 0;
        candidateNote = -1;
        candidateFrames = 0;
        trackingFilled = trackingPosition = trackingHop = 0;
        if (sustain)
        {
            quiet = 0;
            attackArmed = false;
        }
        cooldown = static_cast<int>(rate * (sustain ? 0.065 : 0.09));
    }

    if (sustain)
    {
        const int quietLimit = std::max(1, static_cast<int>(rate * 0.045));
        quiet = level < 0.0014f ? std::min(quiet + 1, quietLimit) : 0;
        if (quiet >= quietLimit)
        {
            // Do not let a pending pitch retry resurrect a note after silence.
            capturing = false;
            if (sounding)
            {
                sounding = false;
                trackedNote = -1;
                return {true, -1, -1};
            }
        }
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
            double currentAttackPower = 0.0;
            if (attackPowerLength > 0)
            {
                for (int i = 0; i < attackPowerLength; ++i)
                    currentAttackPower += frame[i] * frame[i];
                currentAttackPower /= attackPowerLength;
                // A quiet fluctuation in an existing tail needs a new rise in energy.
                if (!retried && currentAttackPower < lastAttackPower * 0.30
                    && currentAttackPower < beforeAttackPower * 1.25)
                    return updateNoteReleases();
            }
            auto change = estimate(!continuousPitch);
            if (continuousPitch)
            {
                if (!change.emit || change.confidence < 0.55f)
                {
                    candidateNote = -1;
                    candidateFrames = 0;
                }
                else if (candidateNote == change.root)
                    ++candidateFrames;
                else
                {
                    candidateNote = change.root;
                    candidateFrames = 1;
                }
                // Do not voice a brief octave error in the noisy attack and
                // then "correct" it with a second MIDI note a moment later.
                if (candidateFrames < 2)
                    change.emit = false;
            }
            if (!change.emit && (!retried || (sustain && ++captureRetries < 6)))
            {
                // Follow one attack into its pitched tail without inventing
                // another attack. A fresh pluck can replace this pending capture.
                // Sustain permits up to six overlapping tail retries; the
                // default one-shot mode keeps its existing single retry.
                const int shift = std::max(1, size / 3);
                std::move(frame.begin() + shift, frame.begin() + size, frame.begin());
                collected = size - shift;
                capturing = retried = true;
            }
            if (change.emit)
            {
                lastAttackPower = currentAttackPower;
                if (classifyUpperNotes)
                {
                    classifyUpperAttack(change);
                    if (!change.emit)
                        return change;
                    soundingRootHz = estimatedRoot;
                    if (learnProfile && unweightedConfidence >= 0.70f && beforeAttackSize == 0)
                    {
                        learnSpectralEnvelope(soundingRootHz);
                        if (!retried && size / rate <= 0.024)
                        {
                            auto& shape = profile.notes[change.root];
                            shape.examples = std::min(16, shape.examples + 1);
                            for (std::size_t i = 0; i < shape.proportions.size(); ++i)
                                shape.proportions[i] += (estimatedShape[i] - shape.proportions[i]) / shape.examples;
                        }
                        profileChanged = true;
                    }
                    const int upperNote = std::max(change.overtone, change.independentUpper);
                    if (learnProfile && upperNote >= 0 && soundingRootHz > 0.0)
                    {
                        const auto upper = frequencyForNote(upperNote);
                        const auto ratio = upper / soundingRootHz;
                        const int harmonic = static_cast<int>(std::lround(ratio));
                        if (harmonic >= 2 && harmonic < 2 + static_cast<int>(profile.tailEvidence.size())
                            && std::abs(std::log2(ratio / harmonic)) < 0.035)
                            tail = {soundingRootHz, upper, 0, 0, harmonic};
                    }
                }
                if (sustain)
                {
                    setVelocity(change, std::sqrt(attackEnergy / attackSamples));
                }
                else
                {
                    if (change.independentUpper < 0 || !sounding)
                        rootRelease = {estimatedRoot > 0.0 ? estimatedRoot : frequencyForNote(change.root)};
                    upperRelease = change.independentUpper >= 0
                                 ? ReleaseVoice{frequencyForNote(change.independentUpper)} : ReleaseVoice{};
                }
                sounding = true;
                trackedNote = change.root;
                trackedVelocity = change.velocity;
                unvoicedSamples = 0;
                if (continuousPitch)
                    rememberRoot(estimatedRoot);
                trackingFilled = size;
                trackingPosition = trackingHop = 0;
                quiet = 0;
                return change;
            }
            if (!capturing)
                trackingFilled = trackingPosition = trackingHop = 0;
        }
    }

    return updateNoteReleases();
}

void PitchDetector::classifyUpperAttack(Change& change) noexcept
{
    if (beforeAttackSize < 2 || !sounding || trackedNote < 0)
        return;

    const bool rootCandidate = change.root > trackedNote;
    const int upperNote = rootCandidate ? change.root : change.overtone;
    if (upperNote <= trackedNote || change.root < trackedNote)
        return;

    const double upperHz = rootCandidate && estimatedRoot > 0.0
                         ? estimatedRoot : frequencyForNote(upperNote);
    const double ratio = upperHz / soundingRootHz;
    const double harmonic = std::round(ratio);
    const bool harmonicMatch = harmonic >= 2.0 && std::abs(std::log2(ratio / harmonic)) < 0.035;
    if (!rootCandidate && !harmonicMatch)
        return;

    const auto energy = [&](const float* samples, double hz)
    {
        const double coefficient = 2.0 * std::cos(2.0 * pi * hz / rate);
        double previous = 0.0, before = 0.0;
        for (int i = 0; i < beforeAttackSize; ++i)
        {
            const double weight = 0.5 - 0.5 * std::cos(2.0 * pi * i / beforeAttackSize);
            const double next = samples[i] * weight + coefficient * previous - before;
            before = previous;
            previous = next;
        }
        return std::max(0.0, previous * previous + before * before - coefficient * previous * before);
    };
    const auto* afterAttack = frame.data() + size - beforeAttackSize;
    const double lowerBefore = energy(beforeAttack.data(), soundingRootHz);
    const double lowerAfter = energy(afterAttack, soundingRootHz);
    const double upperBefore = energy(beforeAttack.data(), upperHz);
    const double upperAfter = energy(afterAttack, upperHz);
    // Require a surviving lower tone and a rise concentrated in the upper tone.
    const bool lowerContinues = lowerBefore > 1e-6 && lowerAfter >= lowerBefore * 0.35
                            && lowerAfter <= lowerBefore * 2.0;
    double upperRise = harmonicMatch ? 4.0 : 2.5;
    if (harmonicMatch && harmonic < 2 + profile.tailEvidence.size())
        upperRise *= 1.0 - 0.025 * profile.tailEvidence[static_cast<std::size_t>(harmonic) - 2];
    if (!lowerContinues)
        return;
    const bool attackSupportsUpper = upperAfter > std::max(upperBefore * upperRise, lowerBefore * 0.10);
    if (harmonicMatch && upperResidual != UpperResidual::off)
    {
        // Use the preceding lower note as a local template. Scale its partials
        // by the change in lower fundamental power before subtracting them.
        const double lowerScale = lowerAfter / lowerBefore;
        double total = 0.0, residual = 0.0;
        int supportedPartials = 0;
        for (int partial = 1; partial <= 3; ++partial)
        {
            const double hz = partial * upperHz;
            if (hz >= rate * 0.44)
                break;
            const double before = partial == 1 ? upperBefore : energy(beforeAttack.data(), hz);
            const double after = partial == 1 ? upperAfter : energy(afterAttack, hz);
            const double excess = std::max(0.0, after - 1.5 * lowerScale * before);
            total += after;
            residual += excess;
            if (excess > std::max(0.35 * after, 0.04 * lowerAfter))
                ++supportedPartials;
        }
        change.harmonicCandidate = upperNote;
        change.residualShare = static_cast<float>(residual / std::max(total, 1e-12));
        change.attackSupportsUpper = attackSupportsUpper;
        change.residualSupportsUpper = supportedPartials >= 2 && change.residualShare >= 0.45f;
        if (upperResidual == UpperResidual::filter
            && attackSupportsUpper && !change.residualSupportsUpper)
        {
            // The lower voice is already sounding. Reject the candidate without
            // replacing or retriggering either held voice.
            change.emit = false;
            estimatedRoot = soundingRootHz;
            rememberRoot(soundingRootHz);
            return;
        }
    }
    if (attackSupportsUpper)
    {
        change.independentUpper = upperNote;
        change.overtone = -1;
    }
    else if (rootCandidate && harmonicMatch)
        change.overtone = upperNote;
    else
        return;
    change.root = trackedNote;
    estimatedRoot = soundingRootHz;
    rememberRoot(soundingRootHz);
}

void PitchDetector::setInstrumentProfile(const InstrumentProfile& value) noexcept
{
    profile = value;
    profileChanged = false;
    tail = {};
}

void PitchDetector::setProfileLearning(bool enabled) noexcept
{
    learnProfile = enabled;
    if (!enabled)
        tail = {};
}

void PitchDetector::learnSpectralEnvelope(double root) noexcept
{
    if (root <= 0.0)
        return;
    std::array<double, 6> peaks{};
    for (int h = 1; h <= 12 && h * root < std::min(3600.0, rate * 0.44); ++h)
    {
        const auto band = frequencyBand(h * root);
        peaks[band] = std::max(peaks[band], harmonicPower(h * root));
    }
    const auto peak = *std::max_element(peaks.begin(), peaks.end());
    if (peak <= 1e-8)
        return;
    for (std::size_t band = 0; band < peaks.size(); ++band)
    {
        if (peaks[band] < peak * 0.01)
            continue;
        auto& count = profile.bandSamples[band];
        count = std::min(32, count + 1);
        const auto db = static_cast<float>(10.0 * std::log10(peaks[band] / peak));
        profile.bandDb[band] += (db - profile.bandDb[band]) / static_cast<float>(count);
    }
}

double PitchDetector::historyPower(double hz, int length) const noexcept
{
    const auto capacity = static_cast<int>(periodHistory.size());
    const auto start = periodPosition + capacity - length;
    const double coefficient = 2.0 * std::cos(2.0 * pi * hz / rate);
    double previous = 0.0, before = 0.0;
    for (int i = 0; i < length; ++i)
    {
        const double weight = 0.5 - 0.5 * std::cos(2.0 * pi * i / length);
        const double next = periodHistory[(start + i) % capacity] * weight + coefficient * previous - before;
        before = previous;
        previous = next;
    }
    return std::max(0.0, previous * previous + before * before - coefficient * previous * before);
}

bool PitchDetector::voiceEnded(ReleaseVoice& voice, double overlappingUpper) noexcept
{
    if (voice.frequency <= 0.0)
        return false;
    if (++voice.samples < static_cast<int>(rate * 5.0))
    {
        const auto hop = std::max(1, static_cast<int>(rate * 0.005));
        if (voice.samples % hop != 0)
            return false;
        const auto length = std::clamp(static_cast<int>(rate * 0.025), 2,
                                       static_cast<int>(periodHistory.size()));
        double energy = 0.0;
        for (int harmonic = 1; harmonic <= 3 && harmonic * voice.frequency < rate * 0.44; ++harmonic)
        {
            const auto hz = harmonic * voice.frequency;
            // An independently sounding upper note cannot sustain the lower MIDI note.
            if (harmonic > 1 && overlappingUpper > 0.0 && std::abs(hz / overlappingUpper - 1.0) < 0.03)
                continue;
            energy += historyPower(hz, length);
        }
        energy *= 16.0 / (length * length);
        voice.peakPower = std::max(voice.peakPower, energy);
        voice.quietSamples = energy < std::max(1e-6, voice.peakPower * 0.05)
                           ? voice.quietSamples + hop : 0;
        if (voice.quietSamples < static_cast<int>(rate * 0.040))
            return false;
    }
    voice = {};
    return true;
}

PitchDetector::Change PitchDetector::updateNoteReleases() noexcept
{
    if (sustain)
        return {};
    Change change;
    change.releaseRoot = voiceEnded(rootRelease, upperRelease.frequency);
    change.releaseUpper = voiceEnded(upperRelease);
    change.emit = change.releaseRoot || change.releaseUpper;
    if (change.releaseRoot)
        sounding = false;
    return change;
}

void PitchDetector::updateTailProfile() noexcept
{
    const auto hop = std::max(1, static_cast<int>(rate * 0.015));
    if (++tail.samples % hop != 0)
        return;
    const auto length = std::min(static_cast<int>(periodHistory.size()), static_cast<int>(rate * 0.025));
    const auto lower = historyPower(tail.lower, length);
    const auto upper = historyPower(tail.upper, length);
    tail.lowerPeak = std::max(tail.lowerPeak, lower);
    tail.upperPeak = std::max(tail.upperPeak, upper);
    const auto lowerFraction = lower / std::max(1e-8, tail.lowerPeak);
    const auto upperFraction = upper / std::max(1e-8, tail.upperPeak);
    if (tail.samples >= 3 * hop && tail.lowerPeak >= 1e-6 && tail.upperPeak >= tail.lowerPeak * 0.02)
    {
        if (lowerFraction <= 0.12 && upperFraction >= 0.35)
            ++tail.separateFrames;
        else if (lowerFraction < 0.60 && lowerFraction > 0.03
                 && upperFraction > lowerFraction * 0.67 && upperFraction < lowerFraction * 1.5)
            ++tail.linkedFrames;
    }
    if (tail.separateFrames >= 2 || (tail.linkedFrames >= 4 && lowerFraction < 0.12)
        || tail.samples >= 22 * hop)
    {
        auto& evidence = profile.tailEvidence[static_cast<std::size_t>(tail.harmonic - 2)];
        const int vote = tail.separateFrames >= 2 ? 1 : (tail.linkedFrames >= 4 ? -1 : 0);
        evidence = std::clamp(evidence + vote, -8, 8);
        profileChanged |= vote != 0;
        tail = {};
    }
}

void PitchDetector::setVelocity(Change& change, float rms) const noexcept
{
    change.attackRms = rms;
    const float scaled = std::clamp((rms - velocityFloorRms) / (velocityReferenceRms - velocityFloorRms),
                                    0.0f, 1.0f);
    change.velocity = 1 + static_cast<int>(std::lround(126.0f * std::pow(scaled, 1.5f)));
}

PitchDetector::Change PitchDetector::trackSample(float sample) noexcept
{
    updateWindow();
    frame[trackingPosition] = sample;
    trackingPosition = (trackingPosition + 1) % size;
    trackingFilled = std::min(trackingFilled + 1, size);
    const int quietLimit = std::max(1, static_cast<int>(rate * 0.045));
    quiet = level < 0.0014f ? std::min(quiet + 1, quietLimit) : 0;
    if (quiet >= quietLimit)
    {
        candidateNote = -1;
        candidateFrames = 0;
        unvoicedSamples = 0;
        if (sounding)
        {
            sounding = false;
            trackedNote = -1;
            return {true, -1, -1};
        }
        return {};
    }

    const int hop = std::max(1, static_cast<int>(rate * 0.010));
    if (++trackingHop < hop || trackingFilled < size)
        return {};
    trackingHop = 0;
    // Reuse the existing pitch buffer: no second 6 KB frame on Teensy's stack/RAM.
    std::rotate(frame.begin(), frame.begin() + trackingPosition, frame.begin() + size);
    trackingPosition = 0;
    auto change = estimate(false, false);
    const bool reliable = change.emit && change.confidence >= 0.55f;
    if (!reliable)
    {
        candidateNote = -1;
        candidateFrames = 0;
        const int unvoicedLimit = std::max(1, static_cast<int>(rate * 0.120));
        unvoicedSamples = std::min(unvoicedSamples + hop, unvoicedLimit);
        if (sounding && unvoicedSamples >= unvoicedLimit)
        {
            sounding = false;
            trackedNote = -1;
            return {true, -1, -1};
        }
        return {};
    }
    unvoicedSamples = 0;
    if (change.root == candidateNote)
        candidateFrames = std::min(candidateFrames + 1, 5);
    else
    {
        candidateNote = change.root;
        candidateFrames = 1;
    }
    const bool octaveChange = sounding && std::abs(change.root - trackedNote) == 12;
    const int requiredFrames = octaveChange ? 5 : 3;
    if (sounding && change.root == trackedNote)
        rememberRoot(estimatedRoot);
    const bool pitchChanged = !sounding || change.root != trackedNote;
    if (candidateFrames < requiredFrames || !pitchChanged)
        return {};

    if (sounding)
        change.velocity = trackedVelocity;
    else
    {
        double energy = 0.0;
        for (int i = 0; i < size; ++i)
            energy += frame[i] * frame[i];
        setVelocity(change, static_cast<float>(std::sqrt(energy / size)));
    }
    sounding = true;
    trackedNote = change.root;
    trackedVelocity = change.velocity;
    rememberRoot(estimatedRoot);
    return change;
}

void PitchDetector::rememberRoot(double frequency) noexcept
{
    if (frequency <= 0.0)
        return;
    if (recentRoot <= 0.0 || std::abs(frequency / recentRoot - 1.0) > .03)
    {
        predictionWarmup = static_cast<int>(2 * rate / frequency);
        predictionFast = predictionSlow = 0.0f;
    }
    recentRoot = frequency;
    rootAge = static_cast<int>(2.5 * rate);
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
        if (index < result.partials.size())
            result.partials[index] = value;
        result.onGrid += value;
        result.between += gap[index];
        const auto band = frequencyBand(hz);
        const auto weight = profile.bandSamples[band] >= 3
                          ? std::pow(10.0, std::min(3.0f, -profile.bandDb[band] * 0.2f) / 10.0)
                          : 1.0;
        result.normalizedOnGrid += weight * value;
        result.normalizedBetween += weight * gap[index];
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

std::array<float, 8> PitchDetector::noteShape(const std::array<double, 4>& partials) const noexcept
{
    std::array<float, 8> shape{};
    double totalEnergy = 0.0, totalPartials = 0.0;
    for (int i = 0; i < size; ++i)
    {
        const auto energy = frame[i] * frame[i];
        shape[i * 4 / size] += energy;
        totalEnergy += energy;
    }
    for (const auto energy : partials)
        totalPartials += energy;
    for (std::size_t i = 0; i < partials.size(); ++i)
    {
        shape[i] = static_cast<float>(shape[i] / std::max(totalEnergy, 1e-12));
        shape[i + 4] = static_cast<float>(partials[i] / std::max(totalPartials, 1e-12));
    }
    return shape;
}

PitchDetector::Change PitchDetector::estimate(bool remember, bool attack) noexcept
{
    unweightedConfidence = 0.0f;
    // Keep at least half the frame for the difference calculation at each lag.
    const int searchLag = std::min(maxLag, size / 2);
    const int support = size - searchLag;
    if (support <= 0)
        return {};

    double cumulative = 0.0;
    difference[0] = 1.0;
    for (int lag = 1; lag <= searchLag; ++lag)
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
    for (int lag = minLag; lag < searchLag; ++lag)
    {
        const double center = difference[lag];
        const double left = difference[lag - 1], right = difference[lag + 1];
        if (center >= 0.28 || center > left || center >= right)
            continue;
        const double period = lag + 0.5 * (left - right) / (left + right - 2.0 * center);
        const double root = rate / period;
        const auto harmonics = measureHarmonics(root, false);
        // Very low periods can fit a sparse higher harmonic series by chance.
        if (harmonics.onGrid < 1e-8 || !harmonics.supportsRoot(root))
            continue;
        const double agreement = harmonics.onGrid / (harmonics.onGrid + harmonics.between);
        const double coverage = std::min(1.0, harmonics.onGrid / spectralEnergy);
        const auto note = midi(root);
        const double confidence = (1.0 - center) * agreement * coverage;
        const double normalizedAgreement = harmonics.normalizedOnGrid
                                         / (harmonics.normalizedOnGrid + harmonics.normalizedBetween);
        double score = (1.0 - center) * normalizedAgreement * coverage
                     * (fundamentalHints[note] ? hintBoost : 1.0);
        const auto& learned = profile.notes[note];
        std::array<float, 8> shape{};
        const bool compareShape = attack && !retried && size / rate <= 0.024;
        if (compareShape && (learned.examples >= 3 || learnProfile))
            shape = noteShape(harmonics.partials);
        if (compareShape && learned.examples >= 3)
        {
            double distance = 0.0;
            for (std::size_t i = 0; i < shape.size(); ++i)
                distance += std::abs(shape[i] - learned.proportions[i]);
            score *= 1.0 + 0.06 * std::clamp(1.0 - distance, -1.0, 1.0);
        }
        if (agreement >= 0.68 && coverage >= 0.37 && score > bestScore * 1.015)
        {
            bestScore = score;
            bestRoot = root;
            estimatedShape = shape;
            unweightedConfidence = static_cast<float>(confidence);
            best = {true, midi(root), harmonics.brightest >= harmonics.onGrid * 0.12
                                          ? harmonics.overtone : -1};
        }
    }
    if (best.emit)
    {
        best.confidence = static_cast<float>(bestScore);
        estimatedRoot = bestRoot;
        if (remember)
            rememberRoot(bestRoot);
    }
    else if (rootAge > 0 && spectralEnergy > 1e-8)
    {
        // A weak pluck can retain a harmonic comb even if period confidence
        // dropped. Reuse a recent root only with fresh spectral evidence.
        const auto harmonics = measureHarmonics(recentRoot, true);
        if (harmonics.supportsRoot(recentRoot) && harmonics.supported >= 3
            && harmonics.onGrid >= spectralEnergy * 0.38
            && harmonics.onGrid >= harmonics.between * 2.8)
        {
            best = {true, midi(recentRoot), harmonics.brightest >= harmonics.onGrid * 0.12
                                               ? harmonics.overtone : -1};
            estimatedRoot = recentRoot;
        }
    }
    return best;
}
}
