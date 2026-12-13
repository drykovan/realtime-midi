#include <juce_audio_processors/juce_audio_processors.h>

#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter();

namespace
{
void require(bool condition, const char* message)
{
    if (!condition)
        throw std::runtime_error(message);
}

void verifyParameterState()
{
    const std::unique_ptr<juce::AudioProcessor> source(createPluginFilter());
    const std::unique_ptr<juce::AudioProcessor> restored(createPluginFilter());
    const auto& parameters = source->getParameters();
    const auto& copies = restored->getParameters();
    require(parameters.size() == 9 && copies.size() == 9, "Expected nine host parameters");
    require(parameters[0]->getName(64) == "Attack Sensitivity"
            && parameters[1]->getName(64) == "Analysis Window"
            && parameters[2]->getName(64) == "Pitch Hints"
            && parameters[3]->getName(64) == "Learn Instrument Profile"
            && parameters[4]->getName(64) == "Send Overtones"
            && parameters[5]->getName(64) == "Detection Engine"
            && parameters[6]->getName(64) == "ML Input Gain"
            && parameters[7]->getName(64) == "ML Attack Threshold"
            && parameters[8]->getName(64) == "ML Auto Level", "Incorrect host parameter names");
    require(parameters[4]->getValue() == 0.0f, "Overtone MIDI should be off by default");
    require(parameters[5]->getValue() == 0.0f, "ML should be the default detector");
    const auto* mlAttack = static_cast<const juce::RangedAudioParameter*>(parameters[7]);
    require(std::abs(mlAttack->convertFrom0to1(mlAttack->getValue()) - 45.0f) < 0.001f,
            "The embedded acoustic checkpoint should start with its fixed attack gate");
    require(parameters[8]->getValue() == 1.0f, "Auto Level should be on by default");
    parameters[0]->setValueNotifyingHost(0.8f);
    parameters[1]->setValueNotifyingHost(1.0f);
    parameters[2]->setValueNotifyingHost(1.0f);
    parameters[3]->setValueNotifyingHost(0.0f);
    parameters[4]->setValueNotifyingHost(1.0f);
    parameters[5]->setValueNotifyingHost(1.0f);
    parameters[7]->setValueNotifyingHost(mlAttack->convertTo0to1(52.0f));
    parameters[8]->setValueNotifyingHost(0.0f);

    juce::MemoryBlock state;
    source->getStateInformation(state);
    auto xml = juce::AudioProcessor::getXmlFromBinary(state.getData(), static_cast<int>(state.getSize()));
    require(xml != nullptr, "Missing plugin state");
    auto* profile = xml->getChildByName("InstrumentProfile");
    require(profile != nullptr, "Missing instrument profile state");
    profile->setAttribute("db2", -9.0);
    profile->setAttribute("samples2", 7);
    profile->setAttribute("tail0", -3);
    auto* note = profile->createNewChildElement("NoteShape");
    note->setAttribute("pitch", 59);
    note->setAttribute("examples", 3);
    note->setAttribute("part0", 0.25);
    juce::AudioProcessor::copyXmlToBinary(*xml, state);
    restored->setStateInformation(state.getData(), static_cast<int>(state.getSize()));
    require(std::abs(copies[0]->getValue() - 0.8f) < 0.001f && copies[1]->getValue() == 1.0f
            && copies[2]->getValue() == 1.0f && copies[3]->getValue() == 0.0f && copies[4]->getValue() == 1.0f
            && copies[5]->getValue() == 1.0f && copies[7]->getValue() == parameters[7]->getValue()
            && copies[8]->getValue() == 0.0f,
            "Parameter state did not survive loading");
    restored->getStateInformation(state);
    xml = juce::AudioProcessor::getXmlFromBinary(state.getData(), static_cast<int>(state.getSize()));
    profile = xml != nullptr ? xml->getChildByName("InstrumentProfile") : nullptr;
    require(profile != nullptr && profile->getDoubleAttribute("db2") == -9.0
            && profile->getIntAttribute("samples2") == 7 && profile->getIntAttribute("tail0") == -3,
            "Learned instrument profile did not survive loading");
    note = profile->getChildByName("NoteShape");
    require(note != nullptr && note->getIntAttribute("pitch") == 59
            && note->getIntAttribute("examples") == 3 && note->getDoubleAttribute("part0") == 0.25,
            "Learned note shape did not survive loading");
    for (const auto* id : {"detectionEngine", "mlAutoLevel"})
        for (auto* child : xml->getChildIterator())
            if (child->getStringAttribute("id") == id)
            {
                xml->removeChildElement(child, true);
                break;
            }
    juce::AudioProcessor::copyXmlToBinary(*xml, state);
    restored->setStateInformation(state.getData(), static_cast<int>(state.getSize()));
    require(copies[5]->getValue() == 0.0f, "Legacy sessions should load with ML");
    require(copies[8]->getValue() == 1.0f, "Legacy sessions should load with Auto Level");
}

enum class OvertoneOutput { off, on, turnOffDuringNote };

void verifyDecayRelease(double rootEnd, bool withUpper)
{
    constexpr int rate = 44100, blockSize = 128;
    constexpr double start = 0.05, upperStart = 0.18, upperEnd = 0.35;
    const std::unique_ptr<juce::AudioProcessor> plugin(createPluginFilter());
    plugin->getParameters()[5]->setValueNotifyingHost(1.0f);
    plugin->prepareToPlay(rate, blockSize);
    plugin->setNonRealtime(true);
    juce::AudioBuffer<float> audio(2, blockSize);
    juce::MidiBuffer midi;
    std::array<double, 2> on{-1.0, -1.0}, off{-1.0, -1.0};
    for (int position = 0; position < (rootEnd + 0.2) * rate; position += blockSize)
    {
        for (int i = 0; i < blockSize; ++i)
        {
            const double time = double(position + i) / rate;
            const double phase = 2.0 * 3.14159265358979323846 * 220.0 * time;
            const auto lower = time >= start && time < rootEnd ? 0.10 * std::sin(phase) : 0.0;
            const auto upper = withUpper && time >= upperStart && time < upperEnd
                             ? 0.13 * std::sin(2.0 * phase) : 0.0;
            for (int channel = 0; channel < 2; ++channel)
                audio.setSample(channel, i, static_cast<float>(lower + upper));
        }
        plugin->processBlock(audio, midi);
        for (const auto event : midi)
        {
            const auto message = event.getMessage();
            const int pitch = message.getNoteNumber();
            require(message.getChannel() == 1 && (pitch == 57 || (withUpper && pitch == 69)),
                    "Unexpected pitch in note release test");
            const int voice = pitch == 57 ? 0 : 1;
            auto& time = message.isNoteOn() ? on[voice] : off[voice];
            require(time < 0, "Held note repeated");
            time = double(position + event.samplePosition) / rate;
        }
    }
    require(on[0] >= start, "Root note did not start");
    if (rootEnd > start + 5.0)
        require(std::abs(off[0] - on[0] - 5.0) < 0.001, "Watchdog did not release a held note at five seconds");
    else
        require(off[0] >= rootEnd + 0.035 && off[0] <= rootEnd + 0.075, "Root did not release after decay");
    if (withUpper)
        require(on[1] >= upperStart && off[1] >= upperEnd + 0.035 && off[1] <= upperEnd + 0.075
                && off[1] < off[0], "Independent upper note did not release while the root continued");
}

void verify(int channels, int rate, bool withOvertone, int rootNote, bool useLongWindow,
            OvertoneOutput overtoneOutput = OvertoneOutput::off)
{
    std::unique_ptr<juce::AudioProcessor> plugin(createPluginFilter());
    plugin->getParameters()[5]->setValueNotifyingHost(1.0f);
    auto* sendOvertones = plugin->getParameters()[4];
    if (overtoneOutput != OvertoneOutput::off)
        sendOvertones->setValueNotifyingHost(1.0f);
    if (useLongWindow)
    {
        auto* window = dynamic_cast<juce::RangedAudioParameter*>(plugin->getParameters()[1]);
        require(window != nullptr, "Missing analysis window parameter");
        window->setValueNotifyingHost(window->convertTo0to1(45.0f));
    }
    const auto layout = channels == 1 ? juce::AudioChannelSet::mono() : juce::AudioChannelSet::stereo();
    require(plugin->setBusesLayout({{layout}, {layout}}), "Layout rejected");
    constexpr std::array blocks{63, 256, 511, 128, 997, 4096};
    plugin->prepareToPlay(rate, blocks.back());
    plugin->setNonRealtime(true);

    juce::MidiBuffer midi;
    std::array<int, 2> noteOn{0, 0}, noteOff{0, 0};
    const int pitches[]{rootNote, rootNote + 40};
    const double root = 440.0 * std::pow(2.0, (rootNote - 69.0) / 12.0);
    int position = 0;
    int switchedAt = -1;
    for (std::size_t block = 0; position < rate * 2; ++block)
    {
        const int size = blocks[block % blocks.size()];
        juce::AudioBuffer<float> audio(channels, size);
        for (int i = 0; i < size; ++i)
        {
            const double time = static_cast<double>(position + i) / rate;
            const double phase = 2.0 * 3.14159265358979323846 * root * (time - 0.25);
            const auto sample = static_cast<float>(time >= 0.25 && time < 0.42
                ? 0.05 * std::sin(phase) + (withOvertone ? 0.17 * std::sin(phase * 10.0) : 0.0)
                : 0.0);
            for (int ch = 0; ch < channels; ++ch)
                audio.setSample(ch, i, sample);
        }

        const auto input = audio;
        if (overtoneOutput == OvertoneOutput::turnOffDuringNote && switchedAt < 0 && noteOn[1] == 1)
        {
            switchedAt = position;
            sendOvertones->setValueNotifyingHost(0.0f);
        }
        plugin->processBlock(audio, midi);
        for (int ch = 0; ch < channels; ++ch)
            require(std::memcmp(audio.getReadPointer(ch), input.getReadPointer(ch),
                                static_cast<std::size_t>(size) * sizeof(float)) == 0, "Audio changed");

        for (const auto metadata : midi)
        {
            const auto message = metadata.getMessage();
            require(message.getChannel() == 1, "Notes should share one MIDI channel");
            const int voice = message.getNoteNumber() == pitches[0] ? 0 : 1;
            require(message.getNoteNumber() == pitches[voice], "Unexpected pitch");
            require(metadata.samplePosition >= 0 && metadata.samplePosition < size, "Invalid offset");
            require(position + metadata.samplePosition >= rate / 4, "Note emitted on leading silence");
            if (message.isNoteOn())
                ++noteOn[voice];
            else if (message.isNoteOff())
            {
                ++noteOff[voice];
                if (voice == 1 && overtoneOutput == OvertoneOutput::turnOffDuringNote)
                    require(position + metadata.samplePosition == switchedAt, "Overtone was not released immediately");
            }
        }

        position += size;
    }
    require(noteOn[0] == 1 && noteOff[0] == 1, "Expected one root Note On and Off");
    const bool expectOvertone = withOvertone && overtoneOutput != OvertoneOutput::off;
    require(noteOn[1] == expectOvertone && noteOff[1] == expectOvertone,
            "Unexpected overtone Note On or Off");
}

void verifyMl(int rate, bool switchDuringNote, bool useDefaultGain = false,
              bool normalize = false, double amplitude = 0.1)
{
    const std::unique_ptr<juce::AudioProcessor> plugin(createPluginFilter());
    auto* gain = static_cast<juce::RangedAudioParameter*>(plugin->getParameters()[6]);
    require(std::abs(gain->convertFrom0to1(gain->getValue()) - 6.0f) < 0.001f, "Unexpected ML gain default");
    if (!useDefaultGain)
        gain->setValueNotifyingHost(gain->convertTo0to1(0.0f));
    plugin->getParameters()[8]->setValueNotifyingHost(normalize ? 1.0f : 0.0f);
    plugin->setNonRealtime(true);
    constexpr int blockSize = 127;
    plugin->prepareToPlay(rate, blockSize);
    juce::AudioBuffer<float> audio(2, blockSize);
    juce::MidiBuffer midi;
    std::array<int, 128> held{};
    int noteOns = 0, noteOffs = 0, switchAt = -1;
    constexpr int firstPitch = 74, secondPitch = 75;
    const int expectedNotes = switchDuringNote ? 2 : 1;
    const auto pluck = [amplitude](double time, int pitch)
    {
        if (time < 0.0 || time >= 0.25)
            return 0.0;
        const auto hz = 440.0 * std::exp2((pitch - 69) / 12.0);
        const auto phase = juce::MathConstants<double>::twoPi * hz * time;
        return amplitude * (std::sin(phase) + 0.4 * std::sin(2.0 * phase) + 0.25 * std::sin(3.0 * phase))
               * std::exp(-5.0 * time);
    };
    for (int position = 0; position < rate; position += blockSize)
    {
        if (switchDuringNote && noteOns == expectedNotes && switchAt < 0)
        {
            switchAt = position;
            plugin->getParameters()[5]->setValueNotifyingHost(1.0f);
        }
        for (int i = 0; i < blockSize; ++i)
        {
            const auto time = double(position + i) / rate - 0.25;
            const auto second = switchDuringNote ? pluck(time - 0.13, secondPitch) : 0.0;
            const auto sample = switchAt < 0 ? pluck(time, firstPitch) + second : 0.0;
            for (int channel = 0; channel < 2; ++channel)
                audio.setSample(channel, i, static_cast<float>(sample));
        }
        plugin->processBlock(audio, midi);
        for (const auto event : midi)
        {
            const auto message = event.getMessage();
            const int pitch = message.getNoteNumber();
            require(message.getChannel() == 1 && (pitch == firstPitch || (switchDuringNote && pitch == secondPitch)),
                    "ML MIDI differs from the Python reference");
            require(event.samplePosition >= 0 && event.samplePosition < blockSize, "Invalid ML offset");
            if (message.isNoteOn())
            {
                require(!held[pitch], "ML note retriggered without a release");
                if (rate == 44100)
                {
                    // The Python reference timestamps hop boundaries after consuming their samples.
                    const auto referenceSample = pitch == firstPitch ? 11520 : 17408;
                    require(position + event.samplePosition == referenceSample - 1,
                            "ML onset differs from the Python frame");
                }
                held[pitch] = 1;
                ++noteOns;
            }
            else if (message.isNoteOff())
            {
                require(held[pitch], "ML released a note that was not held");
                if (switchDuringNote)
                    require(position == switchAt && event.samplePosition == 0, "Switch left a held ML note");
                held[pitch] = 0;
                ++noteOffs;
            }
        }
    }
    require(noteOns == expectedNotes && noteOffs == expectedNotes, "Missing ML Note On or Note Off");
}
}

int main()
{
    try
    {
        verifyParameterState();
        verifyMl(44100, false);
        verifyMl(44100, false, true, false, 0.05);
        verifyMl(44100, false, false, true, 0.05);
        verifyMl(44100, false, false, true, 0.4);
        verifyMl(48000, false);
        verifyMl(44100, true);
        for (int rate : {44100, 48000, 96000})
            for (int channels : {1, 2})
            {
                for (bool overtone : {false, true})
                    verify(channels, rate, overtone, 41, true, OvertoneOutput::on);
                verify(channels, rate, true, 41, true);
                verify(channels, rate, false, 57, false);
            }
        verify(1, 44100, true, 41, true, OvertoneOutput::turnOffDuringNote);
        verifyDecayRelease(0.20, false);
        verifyDecayRelease(2.05, false);
        verifyDecayRelease(6.05, false);
        verifyDecayRelease(0.80, true);
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
