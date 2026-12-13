#include "PitchDetector.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string_view>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

struct Note
{
    std::int64_t on;
    std::int64_t off;
    int pitch;
};

int main(int argc, char** argv)
{
    if (argc != 4 && argc != 5)
        return 2;
    const double rate = std::atof(argv[1]);
    if (rate < 8000 || rate > 192000)
        return 2;

#ifdef _WIN32
    if (_setmode(_fileno(stdin), _O_BINARY) == -1)
        return 2;
#endif

    realtime_midi::PitchDetector detector;
    detector.setControls(static_cast<float>(std::atof(argv[3])), static_cast<float>(std::atof(argv[2])));
    detector.prepare(rate);
    if (argc == 5)
    {
        using Mode = realtime_midi::PitchDetector::UpperResidual;
        const std::string_view mode = argv[4];
        if (mode != "measure" && mode != "filter")
            return 2;
        detector.enableUpperNoteClassification();
        detector.setProfileLearning(true);
        detector.setUpperResidual(mode == "measure" ? Mode::measure : Mode::filter);
    }

    std::array<float, 1024> buffer{};
    std::vector<Note> notes;
    std::int64_t position = 0;
    std::array<int, 2> held{-1, -1};
    const auto release = [&](int voice)
    {
        if (held[voice] < 0)
            return;
        notes[held[voice]].off = position;
        held[voice] = -1;
    };
    while (std::cin.read(reinterpret_cast<char*>(buffer.data()), sizeof(buffer)) || std::cin.gcount())
    {
        const auto samples = std::cin.gcount() / static_cast<std::streamsize>(sizeof(float));
        for (std::streamsize i = 0; i < samples; ++i, ++position)
        {
            const auto event = detector.push(buffer[static_cast<std::size_t>(i)]);
            if (event.harmonicCandidate >= 0)
                std::cerr << position << ',' << event.root << ',' << event.harmonicCandidate
                          << ',' << event.residualShare << ',' << event.attackSupportsUpper
                          << ',' << event.residualSupportsUpper << '\n';
            if (!event.emit)
                continue;
            if (argc == 5)
            {
                if (event.releaseRoot || event.releaseUpper)
                {
                    if (event.releaseRoot)
                        release(0);
                    if (event.releaseUpper)
                        release(1);
                    continue;
                }
                const int first = event.independentUpper >= 0 && held[0] >= 0
                               && notes[held[0]].pitch == event.root ? 1 : 0;
                for (int voice = first; voice < 2; ++voice)
                {
                    release(voice);
                    const int pitch = voice == 0 ? event.root : event.independentUpper;
                    if (pitch < 0)
                        continue;
                    held[voice] = static_cast<int>(notes.size());
                    notes.push_back({position, -1, pitch});
                }
                continue;
            }
            if (!notes.empty() && notes.back().off < 0)
                notes.back().off = position;
            if (event.root >= 0)
                notes.push_back({position, -1, event.root});
        }
    }
    std::cout << '[';
    for (std::size_t i = 0; i < notes.size(); ++i)
    {
        const auto& note = notes[i];
        if (i != 0)
            std::cout << ',';
        std::cout << "{\"on\":" << note.on << ",\"off\":" << (note.off < 0 ? position : note.off)
                  << ",\"pitch\":" << note.pitch << '}';
    }
    std::cout << "]\n";
}
