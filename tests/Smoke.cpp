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
    require(parameters.size() == 5 && copies.size() == 5, "Expected five host parameters");
    require(parameters[0]->getName(64) == "Attack Sensitivity"
            && parameters[1]->getName(64) == "Analysis Window"
            && parameters[2]->getName(64) == "Pitch Hints"
            && parameters[3]->getName(64) == "Learn Instrument Profile"
            && parameters[4]->getName(64) == "Send Overtones", "Incorrect host parameter names");
    require(parameters[4]->getValue() == 0.0f, "Overtone MIDI should be off by default");
    parameters[0]->setValueNotifyingHost(0.8f);
    parameters[1]->setValueNotifyingHost(1.0f);
    parameters[2]->setValueNotifyingHost(1.0f);
    parameters[3]->setValueNotifyingHost(0.0f);
    parameters[4]->setValueNotifyingHost(1.0f);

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
            && copies[2]->getValue() == 1.0f && copies[3]->getValue() == 0.0f && copies[4]->getValue() == 1.0f,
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
}

enum class OvertoneOutput { off, on, turnOffDuringNote };

void verify(int channels, int rate, bool withOvertone, int rootNote, bool useLongWindow,
            OvertoneOutput overtoneOutput = OvertoneOutput::off)
{
    std::unique_ptr<juce::AudioProcessor> plugin(createPluginFilter());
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
}

int main()
{
    try
    {
        verifyParameterState();
        for (int rate : {44100, 48000, 96000})
            for (int channels : {1, 2})
            {
                for (bool overtone : {false, true})
                    verify(channels, rate, overtone, 41, true, OvertoneOutput::on);
                verify(channels, rate, true, 41, true);
                verify(channels, rate, false, 57, false);
            }
        verify(1, 44100, true, 41, true, OvertoneOutput::turnOffDuringNote);
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
