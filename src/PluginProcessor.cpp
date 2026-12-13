#include "PitchDetector.h"
#include "MlPitchDetector.h"
#include "PitchSharedWeights.h"
#include "PluginEditor.h"
#include "DevBuild.h"

#include <juce_audio_processors/juce_audio_processors.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

#if JUCE_MAC && defined(REALTIME_MIDI_DEV_BUILD)
#include <unistd.h>
#endif

#if defined(REALTIME_MIDI_ENABLE_IAC)
#include "IacProbe.h"
#endif

namespace
{
constexpr auto attackId = "attackSensitivity";
constexpr auto windowId = "analysisWindow";
constexpr auto hintsId = "pitchHints";
constexpr auto learnProfileId = "learnInstrumentProfile";
constexpr auto sendOvertonesId = "sendOvertones";
constexpr auto engineId = "detectionEngine";
constexpr auto mlGainId = "mlInputGain";
constexpr auto mlAttackId = "mlAttackThreshold";
constexpr auto mlAutoLevelId = "mlAutoLevel";
constexpr auto profileStateId = "InstrumentProfile";
constexpr int midiOutputChannel = 1;
using InstrumentProfile = realtime_midi::PitchDetector::InstrumentProfile;
constexpr std::array<const char*, 2> hintKeys{"fundamentalHints", "overtoneHints"};
constexpr std::array<const char*, 12> noteNames{"C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"};

class StoredHints
{
public:
    using Notes = realtime_midi::PitchDetector::NoteSet;

    Notes load() const noexcept
    {
        return Notes(low.load()) | (Notes(high.load()) << 64);
    }

    juce::String text() const
    {
        const auto notes = load();
        juce::StringArray names;
        for (int note = 0; note < 128; ++note)
            if (notes[note])
                names.add(juce::String(noteNames[note % 12]) + juce::String(note / 12 - 1));
        return names.joinIntoString(", ");
    }

    bool set(const juce::String& input)
    {
        Notes notes;
        for (auto token : juce::StringArray::fromTokens(input.replace("♯", "#").replace("♭", "b"),
                                                       ", \t\r\n", ""))
        {
            if (token.isEmpty())
                continue;
            constexpr std::array<int, 7> naturalNotes{0, 2, 4, 5, 7, 9, 11};
            const int letter = juce::String("CDEFGAB").indexOfChar(juce::CharacterFunctions::toUpperCase(token[0]));
            if (letter < 0)
                return false;
            const auto symbol = juce::CharacterFunctions::toLowerCase(token[1]);
            const int accidental = symbol == '#' ? 1 : symbol == 'b' ? -1 : 0;
            const auto octaveText = token.substring(accidental == 0 ? 1 : 2);
            const int octave = octaveText.getIntValue();
            if (octave < -2 || octave > 10 || octaveText != juce::String(octave))
                return false;
            const int note = (octave + 1) * 12 + naturalNotes[letter] + accidental;
            if (note < 0 || note >= 128)
                return false;
            notes.set(note);
        }
        low.store((notes & Notes(UINT64_MAX)).to_ullong());
        high.store((notes >> 64).to_ullong());
        return true;
    }

private:
    static_assert(std::atomic<std::uint64_t>::is_always_lock_free);
    std::atomic<std::uint64_t> low{0}, high{0};
};

juce::AudioProcessorValueTreeState::ParameterLayout makeParameterLayout()
{
    using Detector = realtime_midi::PitchDetector;
    juce::AudioProcessorValueTreeState::ParameterLayout layout;
    layout.add(
        std::make_unique<juce::AudioParameterFloat>(
            juce::ParameterID{attackId, 1}, "Attack Sensitivity",
            juce::NormalisableRange<float>{0.0f, 100.0f, 1.0f}, Detector::defaultSensitivity,
            juce::AudioParameterFloatAttributes().withLabel("%")),
        std::make_unique<juce::AudioParameterFloat>(
            juce::ParameterID{windowId, 1}, "Analysis Window",
            juce::NormalisableRange<float>{Detector::minWindowMs, Detector::maxWindowMs, 1.0f},
            Detector::defaultWindowMs, juce::AudioParameterFloatAttributes().withLabel("ms")),
        std::make_unique<juce::AudioParameterBool>(
            juce::ParameterID{hintsId, 1}, "Pitch Hints", false),
        std::make_unique<juce::AudioParameterBool>(
            juce::ParameterID{learnProfileId, 1}, "Learn Instrument Profile", true),
        std::make_unique<juce::AudioParameterBool>(
            juce::ParameterID{sendOvertonesId, 1}, "Send Overtones", false),
        std::make_unique<juce::AudioParameterChoice>(
            juce::ParameterID{engineId, 1}, "Detection Engine", juce::StringArray{"ML", "Classic"}, 0),
        std::make_unique<juce::AudioParameterFloat>(
            juce::ParameterID{mlGainId, 1}, "ML Input Gain", juce::NormalisableRange<float>{-12.0f, 18.0f, 1.0f},
            6.0f, juce::AudioParameterFloatAttributes().withLabel("dB")),
        std::make_unique<juce::AudioParameterFloat>(
            juce::ParameterID{mlAttackId, 1}, "ML Attack Threshold", juce::NormalisableRange<float>{30.0f, 85.0f, 1.0f},
            100.0f * realtime_midi::ml_weights::onset, juce::AudioParameterFloatAttributes().withLabel("%")),
        std::make_unique<juce::AudioParameterBool>(
            juce::ParameterID{mlAutoLevelId, 1}, "ML Auto Level", true));
    return layout;
}

class RealtimeMIDI final : public juce::AudioProcessor
{
public:
    RealtimeMIDI()
        : AudioProcessor(BusesProperties()
                             .withInput("Input", juce::AudioChannelSet::stereo(), true)
                             .withOutput("Output", juce::AudioChannelSet::stereo(), true)),
          parameters(*this, nullptr, "RealtimeMIDIParameters", makeParameterLayout())
    {
#if JUCE_MAC && defined(REALTIME_MIDI_DEV_BUILD)
        const auto process = juce::File::getSpecialLocation(juce::File::currentExecutableFile).getFileName();
        const auto log = juce::File::getSpecialLocation(juce::File::userHomeDirectory)
                             .getChildFile("Library/Logs/Realtime MIDI Dev.log");
        log.appendText(juce::Time::getCurrentTime().toISO8601(true) + " build "
                       + REALTIME_MIDI_DEV_BUILD + " pid " + juce::String(static_cast<int>(getpid()))
                       + " " + process + "\n");
#endif
    }

    const juce::String getName() const override { return JucePlugin_Name; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return true; }
    double getTailLengthSeconds() const override { return 0.0; }

    bool isBusesLayoutSupported(const BusesLayout& layout) const override
    {
        const auto input = layout.getMainInputChannelSet();
        return input == layout.getMainOutputChannelSet()
            && (input == juce::AudioChannelSet::mono() || input == juce::AudioChannelSet::stereo());
    }

    void prepareToPlay(double sampleRate, int maxBlockSize) override
    {
        reset();
        detector.enableUpperNoteClassification();
        updateDetectorControls();
        detector.prepare(sampleRate);
        mlDetector.prepare(sampleRate);
        signalCapture.sampleRate.store(juce::roundToInt(sampleRate));
#if defined(REALTIME_MIDI_ENABLE_IAC)
        iac.start();
#endif
        // Even with a release and retrigger, this leaves ample space for
        // four MIDI edges per minimum analysis window and transport cleanup.
        const auto minimumWindow = sampleRate * realtime_midi::MlPitchDetector::hopSize
                                 / realtime_midi::MlPitchDetector::modelRate;
        const auto bytes = 64 * (2 + static_cast<std::size_t>(maxBlockSize / minimumWindow));
        firstOutput.ensureSize(std::max<std::size_t>(2048, bytes));
        nextOutput.ensureSize(std::max<std::size_t>(2048, bytes));
        firstBlock = true;
    }

    void releaseResources() override
    {
        const auto now = juce::Time::getMillisecondCounter();
        for (std::size_t voice = 0; voice < held.size(); ++voice)
            if (held[voice] >= 0)
                detectedNotes.push({now, held[voice], voice, false});
        reset();
#if defined(REALTIME_MIDI_ENABLE_IAC)
        iac.stop();
#endif
    }
    void reset() override
    {
        detector.reset();
        mlDetector.reset();
        pendingOff = true;
#if defined(REALTIME_MIDI_ENABLE_IAC)
        releaseIac();
#endif
    }

    using AudioProcessor::processBlock;
    using AudioProcessor::processBlockBypassed;

    void processBlock(juce::AudioBuffer<float>& audio, juce::MidiBuffer& midi) override
    {
        // JUCE supplies the matching input and output channels in place.
        renderEvents(audio, midi, false);
    }

    void processBlockBypassed(juce::AudioBuffer<float>& audio, juce::MidiBuffer& midi) override
    {
        reset();
        renderEvents(audio, midi, true);
    }

    bool hasEditor() const override { return true; }
    juce::AudioProcessorEditor* createEditor() override
    {
        return new RealtimeMidiEditor(*this, parameters,
            [this](int voice) { return hints[voice].text(); },
            [this](int voice, const juce::String& list) { return hints[voice].set(list); },
            detectedNotes, signalCapture, [this] { replaceProfile({}); });
    }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}
    void getStateInformation(juce::MemoryBlock& state) override
    {
        auto snapshot = parameters.copyState();
        for (std::size_t voice = 0; voice < hints.size(); ++voice)
            snapshot.setProperty(hintKeys[voice], hints[voice].text(), nullptr);
        InstrumentProfile saved;
        {
            const juce::SpinLock::ScopedLockType lock(profileLock);
            saved = sharedProfile;
        }
        juce::ValueTree profileState{profileStateId};
        for (std::size_t i = 0; i < saved.bandDb.size(); ++i)
        {
            const auto suffix = juce::String(static_cast<int>(i));
            profileState.setProperty("db" + suffix, saved.bandDb[i], nullptr);
            profileState.setProperty("samples" + suffix, saved.bandSamples[i], nullptr);
        }
        for (std::size_t i = 0; i < saved.tailEvidence.size(); ++i)
            profileState.setProperty("tail" + juce::String(static_cast<int>(i)), saved.tailEvidence[i], nullptr);
        for (std::size_t i = 0; i < saved.notes.size(); ++i)
        {
            const auto& shape = saved.notes[i];
            if (shape.examples == 0)
                continue;
            juce::ValueTree note{"NoteShape"};
            note.setProperty("pitch", static_cast<int>(i), nullptr);
            note.setProperty("examples", shape.examples, nullptr);
            for (std::size_t j = 0; j < shape.proportions.size(); ++j)
                note.setProperty("part" + juce::String(static_cast<int>(j)), shape.proportions[j], nullptr);
            profileState.addChild(note, -1, nullptr);
        }
        snapshot.addChild(profileState, -1, nullptr);
        if (auto xml = snapshot.createXml())
            copyXmlToBinary(*xml, state);
    }
    void setStateInformation(const void* data, int size) override
    {
        if (auto xml = getXmlFromBinary(data, size); xml && xml->hasTagName(parameters.state.getType()))
        {
            auto snapshot = juce::ValueTree::fromXml(*xml);
            InstrumentProfile restored;
            if (auto profileState = snapshot.getChildWithName(profileStateId); profileState.isValid())
            {
                for (std::size_t i = 0; i < restored.bandDb.size(); ++i)
                {
                    const auto suffix = juce::String(static_cast<int>(i));
                    const auto db = static_cast<float>(profileState.getProperty("db" + suffix, 0.0f));
                    restored.bandDb[i] = std::isfinite(db) ? std::clamp(db, -20.0f, 0.0f) : 0.0f;
                    restored.bandSamples[i] = std::clamp(static_cast<int>(profileState.getProperty("samples" + suffix, 0)), 0, 32);
                }
                for (std::size_t i = 0; i < restored.tailEvidence.size(); ++i)
                    restored.tailEvidence[i] = std::clamp(static_cast<int>(
                        profileState.getProperty("tail" + juce::String(static_cast<int>(i)), 0)), -8, 8);
                for (const auto& note : profileState)
                {
                    const auto pitch = static_cast<int>(note.getProperty("pitch", -1));
                    if (!note.hasType("NoteShape") || pitch < 0 || pitch >= static_cast<int>(restored.notes.size()))
                        continue;
                    auto& shape = restored.notes[pitch];
                    shape.examples = std::clamp(static_cast<int>(note.getProperty("examples", 0)), 0, 16);
                    for (std::size_t j = 0; j < shape.proportions.size(); ++j)
                    {
                        const auto value = static_cast<float>(note.getProperty("part" + juce::String(static_cast<int>(j)), 0.0f));
                        shape.proportions[j] = std::isfinite(value) ? std::clamp(value, 0.0f, 1.0f) : 0.0f;
                    }
                }
                snapshot.removeChild(profileState, nullptr);
            }
            replaceProfile(restored);
            for (std::size_t voice = 0; voice < hints.size(); ++voice)
                if (!hints[voice].set(snapshot.getProperty(hintKeys[voice]).toString()))
                    hints[voice].set({});
            for (const auto* id : {hintsId, learnProfileId, sendOvertonesId, engineId, mlGainId, mlAttackId, mlAutoLevelId})
            {
                if (snapshot.getChildWithProperty("id", id).isValid())
                    continue;
                juce::ValueTree toggle{"PARAM"};
                toggle.setProperty("id", id, nullptr);
                const auto* parameter = parameters.getParameter(id);
                toggle.setProperty("value", parameter->convertFrom0to1(parameter->getDefaultValue()), nullptr);
                snapshot.addChild(toggle, -1, nullptr);
            }
            parameters.replaceState(snapshot);
        }
    }

private:
    void replaceProfile(const InstrumentProfile& value)
    {
        const juce::SpinLock::ScopedLockType lock(profileLock);
        sharedProfile = value;
        ++profileRevision;
    }

    void updateDetectorControls()
    {
        detector.setControls(attack->load(std::memory_order_relaxed),
                             window->load(std::memory_order_relaxed));
        const bool enabled = hintsEnabled->load(std::memory_order_relaxed) > 0.5f;
        detector.setPitchHints(enabled ? hints[0].load() : StoredHints::Notes{},
                               enabled ? hints[1].load() : StoredHints::Notes{});
    }

#if defined(REALTIME_MIDI_ENABLE_IAC)
    void releaseIac()
    {
        for (std::size_t voice = 0; voice < iacHeld.size(); ++voice)
        {
            if (iacHeld[voice] >= 0)
                iac.enqueue(midiOutputChannel, iacHeld[voice], false);
            iacHeld[voice] = -1;
        }
    }
#endif

    void renderEvents(const juce::AudioBuffer<float>& audio, juce::MidiBuffer& midi, bool bypassed)
    {
        const int samples = audio.getNumSamples();
        if (samples == 0)
        {
            midi.clear();
            return;
        }

        if (!isNonRealtime() && signalCapture.enabled.load(std::memory_order_relaxed))
        {
            auto* playhead = getPlayHead();
            const auto position = playhead != nullptr ? playhead->getPosition() : juce::Optional<juce::AudioPlayHead::PositionInfo>{};
            signalCapture.push(audio, !position || position->getIsPlaying() || position->getIsRecording());
        }

        // Park the wrapper's initial MIDI buffer and exchange two stores
        // reserved during prepareToPlay for the rest of the session.
        auto& output = firstBlock ? firstOutput : nextOutput;
        firstBlock = false;
        output.clear();
#if defined(REALTIME_MIDI_ENABLE_IAC)
        // Input monitoring can feed audio with a stopped transport.
        const bool mirror = !isNonRealtime();
        if (!mirror)
            releaseIac();
#endif
        const auto blockTime = juce::Time::getMillisecondCounter();
        const auto millisecondsPerSample = 1000.0 / std::max(1.0, getSampleRate());
        const bool useMl = engine->load(std::memory_order_relaxed) < 0.5f;
        const bool normalize = useMl && mlAutoLevel->load(std::memory_order_relaxed) > 0.5f;
        const bool sendOvertones = !useMl && !bypassed && overtonesEnabled->load(std::memory_order_relaxed) > 0.5f;
        const auto sendMidi = [&](std::size_t voice, int pitch, bool on, int offset)
        {
            output.addEvent(on ? juce::MidiMessage::noteOn(midiOutputChannel, pitch, juce::uint8{100})
                               : juce::MidiMessage::noteOff(midiOutputChannel, pitch), offset);
#if defined(REALTIME_MIDI_ENABLE_IAC)
            if (mirror && (on || iacHeld[voice] == pitch))
            {
                iac.enqueue(midiOutputChannel, pitch, on);
                iacHeld[voice] = on ? pitch : -1;
            }
#endif
        };
        const auto send = [&](std::size_t voice, int pitch, bool on, int offset)
        {
            const auto elapsed = static_cast<std::uint32_t>(offset * millisecondsPerSample);
            detectedNotes.push({blockTime + elapsed, pitch, voice, on});
            if (voice != 1)
                sendMidi(voice, pitch, on, offset);
            else
            {
                if (on ? sendOvertones : overtoneSent)
                    sendMidi(voice, pitch, on, offset);
                overtoneSent = on && sendOvertones;
            }
        };
        const auto release = [&](int offset, std::size_t firstVoice = 0)
        {
            for (std::size_t voice = firstVoice; voice < held.size(); ++voice)
            {
                if (held[voice] >= 0)
                    send(voice, held[voice], false, offset);
                held[voice] = -1;
            }
        };

        if (pendingOff)
        {
            release(0);
            pendingOff = false;
        }
        if (useMl != wasUsingMl || normalize != wasNormalizing)
        {
            release(0);
            detector.reset();
            mlDetector.reset();
            wasUsingMl = useMl;
            wasNormalizing = normalize;
        }
        if (held[1] >= 0 && overtoneSent != sendOvertones)
        {
            sendMidi(1, held[1], sendOvertones, 0);
            overtoneSent = sendOvertones;
        }

        if (!bypassed && audio.getNumChannels() > 0)
        {
            const auto* left = audio.getReadPointer(0);
            const auto* right = audio.getNumChannels() > 1 ? audio.getReadPointer(1) : left;
            if (useMl)
            {
                const auto gain = juce::Decibels::decibelsToGain(mlGain->load(std::memory_order_relaxed));
                mlDetector.setControls(mlAttack->load(std::memory_order_relaxed) / 100.0f, normalize);
                for (int i = 0; i < samples; ++i)
                {
                    const auto events = mlDetector.push(0.5f * gain * (left[i] + right[i]));
                    for (std::size_t edge = 0; edge < events.count; ++edge)
                    {
                        const auto event = events.values[edge];
                        // Slots 0 and 2 carry independent MIDI voices.
                        const auto voice = static_cast<std::size_t>(event.voice * 2);
                        send(voice, event.pitch, event.on, i);
                        held[voice] = event.on ? event.pitch : -1;
                    }
                }
                midi.swapWith(output);
                return;
            }

            updateDetectorControls();
            const bool learning = profileLearning->load(std::memory_order_relaxed) > 0.5f;
            detector.setProfileLearning(learning);
            {
                const juce::SpinLock::ScopedTryLockType lock(profileLock);
                if (lock.isLocked() && detectorProfileRevision != profileRevision)
                {
                    detector.setInstrumentProfile(sharedProfile);
                    detectorProfileRevision = profileRevision;
                }
            }
            for (int i = 0; i < samples; ++i)
            {
                const auto change = detector.push(0.5f * (left[i] + right[i]));
                if (!change.emit)
                    continue;

                if (change.releaseRoot || change.releaseUpper)
                {
                    for (std::size_t voice = 0; voice < held.size(); ++voice)
                    {
                        if (held[voice] < 0 || !(voice == 2 ? change.releaseUpper : change.releaseRoot))
                            continue;
                        send(voice, held[voice], false, i);
                        held[voice] = -1;
                    }
                    continue;
                }
                const std::size_t firstVoice = change.independentUpper >= 0 && held[0] == change.root ? 1 : 0;
                release(i, firstVoice);
                held = {change.root, change.overtone, change.independentUpper};
                for (std::size_t voice = firstVoice; voice < held.size(); ++voice)
                    if (held[voice] >= 0)
                        send(voice, held[voice], true, i);
            }
            if (detector.profileHasChanges())
            {
                const juce::SpinLock::ScopedTryLockType lock(profileLock);
                if (lock.isLocked() && detectorProfileRevision == profileRevision)
                {
                    sharedProfile = detector.instrumentProfile();
                    detector.acknowledgeProfileChanges();
                }
            }
        }

        midi.swapWith(output);
    }

#if defined(REALTIME_MIDI_ENABLE_IAC)
    IacProbe iac;
    std::array<int, 3> iacHeld{-1, -1, -1};
#endif
    juce::AudioProcessorValueTreeState parameters;
    const std::atomic<float>* attack = parameters.getRawParameterValue(attackId);
    const std::atomic<float>* window = parameters.getRawParameterValue(windowId);
    const std::atomic<float>* hintsEnabled = parameters.getRawParameterValue(hintsId);
    const std::atomic<float>* profileLearning = parameters.getRawParameterValue(learnProfileId);
    const std::atomic<float>* overtonesEnabled = parameters.getRawParameterValue(sendOvertonesId);
    const std::atomic<float>* engine = parameters.getRawParameterValue(engineId);
    const std::atomic<float>* mlGain = parameters.getRawParameterValue(mlGainId);
    const std::atomic<float>* mlAttack = parameters.getRawParameterValue(mlAttackId);
    const std::atomic<float>* mlAutoLevel = parameters.getRawParameterValue(mlAutoLevelId);
    bool overtoneSent = false;
    bool wasUsingMl = true;
    bool wasNormalizing = false;
    juce::SpinLock profileLock;
    InstrumentProfile sharedProfile;
    std::uint64_t profileRevision = 0, detectorProfileRevision = 0;
    std::array<StoredHints, 2> hints;
    DetectedNotes detectedNotes;
    SignalCapture signalCapture;
    realtime_midi::PitchDetector detector;
    realtime_midi::MlPitchDetector mlDetector;
    std::array<int, 3> held{-1, -1, -1};
    bool pendingOff = false;
    juce::MidiBuffer firstOutput, nextOutput;
    bool firstBlock = true;
};
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new RealtimeMIDI;
}
