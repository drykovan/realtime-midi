#include "MlPitchDetector.h"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>

int main(int argc, char** argv)
{
    if (argc != 3)
    {
        std::cerr << "usage: RealtimeMIDIMlReplay attack-threshold activity-threshold < mono-44100hz-f32le\n";
        return 2;
    }
    char* end = nullptr;
    const auto threshold = std::strtof(argv[1], &end);
    if (*end != '\0' || !(threshold > 0.0f && threshold < 1.0f))
        return 2;
    const auto activity = std::strtof(argv[2], &end);
    if (*end != '\0' || !(activity > 0.0f && activity < 1.0f))
        return 2;

    realtime_midi::MlPitchDetector detector;
    detector.prepare(realtime_midi::MlPitchDetector::modelRate);
    detector.setControls(threshold, true, activity);

    std::array<float, 4096> input{};
    std::int64_t sample = 0;
    do
    {
        std::cin.read(reinterpret_cast<char*>(input.data()), sizeof(input));
        const auto bytes = std::cin.gcount();
        if (bytes % sizeof(float) != 0)
            return 2;
        const auto count = static_cast<std::size_t>(bytes) / sizeof(float);
        for (std::size_t i = 0; i < count; ++i)
        {
            ++sample;
            const auto events = detector.push(input[i]);
            for (std::size_t e = 0; e < events.count; ++e)
            {
                const auto& event = events.values[e];
                std::cout << sample << '\t' << event.pitch << '\t' << event.on << '\n';
            }
        }
    } while (std::cin);
    return std::cin.eof() && std::cout ? 0 : 1;
}
