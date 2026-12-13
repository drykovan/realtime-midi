#pragma once

#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_dsp/juce_dsp.h>
#include <atomic>
#include <optional>
#include <vector>

class SignalCapture
{
public:
    void push(const juce::AudioBuffer<float>&, bool transportRunning) noexcept;
    bool isTransportRunning() const noexcept;
    std::atomic<bool> enabled{false};
    std::atomic<int> sampleRate{44100};
    std::atomic<unsigned> playbackStarts{0};
    juce::AbstractFifo fifo{65536};
    std::vector<float> samples = std::vector<float>(65536);

private:
    bool wasRunning = false;
    std::uint32_t lastBlock = 0;
    std::atomic<std::uint32_t> activeUntil{0};
};

class SignalInspector final : public juce::Component, private juce::Timer
{
public:
    explicit SignalInspector(SignalCapture&);
    ~SignalInspector() override;
    void visibilityChanged() override;
    void resized() override;
    void paint(juce::Graphics&) override;
    void mouseDown(const juce::MouseEvent&) override;
    void mouseDrag(const juce::MouseEvent&) override;
    void mouseWheelMove(const juce::MouseEvent&, const juce::MouseWheelDetails&) override;

private:
    void timerCallback() override;
    void updateWindow();
    void applyWindowText();
    void updateWindowControls();
    void setWindowSamples(int);
    void zoomBy(double factor, double position);
    void seekWindowEnd(std::int64_t end, bool keepViewport = false);
    void paintDetailedSpectrum(juce::Graphics&, juce::Rectangle<int>, std::int64_t start, std::int64_t span);
    void transform(std::int64_t end, int length, juce::dsp::FFT&);
    float spectrumLevel(float position, int fftSize, int length, bool contrast) const;
    float sample(std::int64_t index) const;
    std::int64_t oldest() const;
    int windowSamples() const { return displayedWindowSamples; }
    std::int64_t visibleSamples() const;
    std::int64_t viewStart() const;
    juce::Rectangle<int> plot() const;

    SignalCapture& capture;
    juce::ToggleButton spectralContrast{"Contrast"};
    juce::TextButton zoomIn{"+"}, zoomOut{"-"};
    juce::Label windowLabel, timeLabel, levelLabel;
    juce::ComboBox window;
    juce::Slider cursor;
    int rate = 44100;
    static constexpr int defaultWindowSamples = 1024;
    static constexpr int minWindowSamples = 16, maxWindowSamples = 8192;
    int displayedWindowSamples = defaultWindowSamples;
    int zoomSamples = rate * 4;
    std::int64_t written = 0, selected = 0, nextColumn = 1024;
    std::vector<float> history;
    static constexpr int bins = 96, columns = 8192, hop = 1024;
    juce::Image spectrogram{juce::Image::RGB, columns, bins, true};
    juce::Image contrastSpectrogram{juce::Image::RGB, columns, bins, true};
    juce::dsp::FFT historyFft{11}, windowFft{13};
    std::unique_ptr<juce::dsp::FFT> detailFft;
    juce::Image detailImage;
    std::int64_t detailStart = -1, detailSpan = 0, detailWritten = -1;
    int detailWindow = 0, detailRate = 0;
    std::vector<float> fftData = std::vector<float>(16384);
    std::array<float, bins> spectrum{};
    unsigned observedStarts = 0;
    bool following = true;
    std::optional<std::int64_t> pinnedView;
    std::int64_t dragOffset = 0;
};
