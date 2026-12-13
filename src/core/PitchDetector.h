#pragma once

#include <array>
#include <bitset>

namespace realtime_midi
{
class PitchDetector
{
public:
    struct InstrumentProfile
    {
        struct NoteShape
        {
            std::array<float, 8> proportions{};
            int examples = 0;
        };
        std::array<float, 6> bandDb{};
        std::array<int, 6> bandSamples{};
        std::array<int, 8> tailEvidence{};
        std::array<NoteShape, 128> notes{};
    };

    enum class UpperResidual { off, measure, filter };

    struct Change
    {
        bool emit = false;
        int root = -1;
        int overtone = -1;
        int velocity = 0;
        float attackRms = 0.0f;
        float confidence = 0.0f;
        int independentUpper = -1;
        bool releaseRoot = false;
        bool releaseUpper = false;
        int harmonicCandidate = -1;
        float residualShare = 0.0f;
        bool attackSupportsUpper = false;
        bool residualSupportsUpper = false;
    };

    static constexpr float defaultSensitivity = 50.0f;
    static constexpr float minWindowMs = 23.0f;
    static constexpr float defaultWindowMs = 23.0f;
    static constexpr float maxWindowMs = 90.0f;

    void setControls(float sensitivityPercent, float windowMs) noexcept;
    using NoteSet = std::bitset<128>;
    void setPitchHints(NoteSet fundamental, NoteSet overtones) noexcept
    {
        fundamentalHints = fundamental;
        overtoneHints = overtones;
    }
    void enableSustain(float fullVelocityRms = 1.0f, float minVelocityRms = 0.0f) noexcept;
    // Sustain mode can follow legato pitch changes without requiring a new pluck.
    void enableContinuousPitchTracking(bool enabled = true) noexcept { continuousPitch = enabled; }
    void enableUpperNoteClassification() noexcept { classifyUpperNotes = true; }
    void setUpperResidual(UpperResidual mode) noexcept { upperResidual = mode; }
    const InstrumentProfile& instrumentProfile() const noexcept { return profile; }
    bool profileHasChanges() const noexcept { return profileChanged; }
    void acknowledgeProfileChanges() noexcept { profileChanged = false; }
    void setInstrumentProfile(const InstrumentProfile& value) noexcept;
    void setProfileLearning(bool enabled) noexcept;
    void prepare(double sampleRate) noexcept;
    void reset() noexcept;
    Change push(float input) noexcept;

private:
    void updateWindow() noexcept;
    Change estimate(bool remember = true, bool attack = true) noexcept;
    std::array<float, 8> noteShape(const std::array<double, 4>& partials) const noexcept;
    Change trackSample(float sample) noexcept;
    void rememberRoot(double frequency) noexcept;
    void setVelocity(Change& change, float rms) const noexcept;
    struct Harmonics
    {
        double onGrid = 0.0;
        double between = 0.0;
        double normalizedOnGrid = 0.0, normalizedBetween = 0.0;
        std::array<double, 4> partials{};
        double brightest = 0.0;
        int overtone = -1;
        int supported = 0;
        bool supportsRoot(double frequency) const noexcept
        {
            return frequency >= 75.0 || partials[0] >= onGrid * 0.02;
        }
    };
    Harmonics measureHarmonics(double root, bool countSupport) const noexcept;
    double harmonicPower(double frequency) const noexcept;
    void classifyUpperAttack(Change&) noexcept;
    void learnSpectralEnvelope(double root) noexcept;
    void updateTailProfile() noexcept;
    double historyPower(double hz, int length) const noexcept;
    struct ReleaseVoice
    {
        double frequency = 0.0, peakPower = 0.0;
        int samples = 0, quietSamples = 0;
    };
    bool voiceEnded(ReleaseVoice&, double overlappingUpper = 0.0) noexcept;
    Change updateNoteReleases() noexcept;

    std::array<float, 1536> frame{};
    std::array<float, 1536> tapered{};
    std::array<float, 1536> window{};
    std::array<double, 320> difference{};
    NoteSet fundamentalHints, overtoneHints;
    float attackFloor = 0.00065f, relativeRise = 1.62f;
    float requestedWindowMs = defaultWindowMs;
    double rate = 0.0, recentRoot = 0.0;
    float fast = 0.0f, slow = 0.0f, level = 0.0f, last = 0.0f, sum = 0.0f;
    // A new pluck must rise in level and in short-term edge energy.
    float onsetLevel = 0.0f, onsetBackground = 0.0f, edgeBackground = 0.0f;
    float edgeBackgroundStep = 0.0f;
    int captureRetries = 0;
    std::array<float, 320> periodHistory{};
    std::array<float, 320> beforeAttack{};
    int beforeAttackSize = 0;
    int attackPowerLength = 0;
    double beforeAttackPower = 0.0, lastAttackPower = 0.0;
    double soundingRootHz = 0.0;
    ReleaseVoice rootRelease, upperRelease;
    bool classifyUpperNotes = false;
    UpperResidual upperResidual = UpperResidual::off;
    InstrumentProfile profile;
    bool profileChanged = false;
    std::array<float, 8> estimatedShape{};
    float unweightedConfidence = 0.0f;
    bool learnProfile = false;
    struct TailObservation
    {
        double lower = 0, upper = 0, lowerPeak = 0, upperPeak = 0;
        int harmonic = 0, samples = 0, linkedFrames = 0, separateFrames = 0;
    } tail;
    int periodPosition = 0, predictionWarmup = 0;
    float predictionFast = 0.0f, predictionSlow = 0.0f;
    float attackEnergy = 0.0f;
    float velocityReferenceRms = 1.0f;
    float velocityFloorRms = 0.0f;
    int attackSamples = 0;
    float fastStep = 0.0f, slowStep = 0.0f, levelStep = 0.0f;
    int stride = 1, count = 0, size = 0, maxLag = 0, collected = 0;
    int cooldown = 0, quiet = 0;
    int rootAge = 0;
    bool sustain = false;
    bool attackArmed = true;
    bool capturing = false, sounding = false, retried = false;
    bool continuousPitch = false;
    int trackingPosition = 0, trackingFilled = 0, trackingHop = 0;
    int candidateNote = -1, candidateFrames = 0, trackedNote = -1;
    int unvoicedSamples = 0, trackedVelocity = 0;
    double estimatedRoot = 0.0;
};
}
