#include "SignalInspector.h"
#include <algorithm>
#include <cmath>

namespace
{
const auto ink = juce::Colour(0xffdce7eb);
const auto muted = juce::Colour(0xffa4b5bc);
const auto panel = juce::Colour(0xff11191e);
const auto accent = juce::Colour(0xff9bd9c3);
constexpr int waveHeight = 115;

juce::Colour spectralColour(float db)
{
    const float level = std::clamp((db + 85.0f) / 85.0f, 0.0f, 1.0f);
    return panel.interpolatedWith(juce::Colour(0xff31597d), std::min(1.0f, level * 2))
                .interpolatedWith(juce::Colour(0xffffb664), level * level);
}

float frequency(int bin, double rate)
{
    return 40.0f * std::pow(static_cast<float>(std::min(20000.0, rate * .5) / 40.0),
                            bin / 95.0f);
}
}

void SignalCapture::push(const juce::AudioBuffer<float>& buffer, bool transportRunning) noexcept
{
    if (!transportRunning)
    {
        wasRunning = false;
        activeUntil.store(0, std::memory_order_relaxed);
        return;
    }
    const auto now = juce::Time::getMillisecondCounter();
    const auto blockMs = 1000.0 * buffer.getNumSamples() / std::max(1, sampleRate.load(std::memory_order_relaxed));
    // Some hosts suspend callbacks entirely while stopped.
    const auto idleMs = static_cast<std::uint32_t>(std::ceil(std::max(100.0, 3 * blockMs)));
    if (!wasRunning || now - lastBlock > idleMs)
        playbackStarts.fetch_add(1, std::memory_order_release);
    wasRunning = true;
    lastBlock = now;
    activeUntil.store(now + idleMs, std::memory_order_relaxed);
    if (buffer.getNumChannels() == 0)
        return;
    const auto* left = buffer.getReadPointer(0);
    const auto* right = buffer.getNumChannels() > 1 ? buffer.getReadPointer(1) : left;
    const auto write = fifo.write(buffer.getNumSamples());
    int source = 0;
    write.forEach([&](int index) { samples[index] = (left[source] + right[source]) * .5f; ++source; });
}

bool SignalCapture::isTransportRunning() const noexcept
{
    const auto deadline = activeUntil.load(std::memory_order_relaxed);
    return deadline != 0 && static_cast<std::int32_t>(deadline - juce::Time::getMillisecondCounter()) > 0;
}

SignalInspector::SignalInspector(SignalCapture& source) : capture(source)
{
    for (auto* component : std::initializer_list<juce::Component*>{
             &freeze, &spectralContrast, &live, &fit, &window, &zoom, &cursor, &windowLabel, &zoomLabel, &timeLabel, &levelLabel})
        addAndMakeVisible(component);
    windowLabel.setText("Window", juce::dontSendNotification);
    zoomLabel.setText("Time zoom", juce::dontSendNotification);
    for (auto* label : {&windowLabel, &zoomLabel, &timeLabel, &levelLabel})
        label->setColour(juce::Label::textColourId, ink);
    window.setRange(16, 8192, 1);
    window.setSkewFactorFromMidPoint(256);
    window.setTextBoxStyle(juce::Slider::TextBoxRight, false, 122, 24);
    window.textFromValueFunction = [this](double n)
    {
        return juce::String(static_cast<int>(n)) + " smp / " + juce::String(n * 1000 / rate, 2) + " ms";
    };
    window.valueFromTextFunction = [this](const juce::String& text)
    {
        const auto value = text.getDoubleValue();
        return text.trim().endsWithIgnoreCase("ms") && !text.contains("/")
             ? value * rate / 1000.0 : value;
    };
    window.setValue(defaultWindowSamples);
    zoom.setRange(16, rate * 8.0, 1);
    zoom.setSkewFactorFromMidPoint(rate * .015);
    zoom.setValue(rate * 4.0);
    zoom.setTextBoxStyle(juce::Slider::NoTextBox, false, 0, 0);
    cursor.setTextBoxStyle(juce::Slider::NoTextBox, false, 0, 0);
    cursor.setTitle("History position");
    cursor.setRange(0, 1, 1);
    freeze.onClick = [this]
    {
        const bool frozen = freeze.getToggleState();
        following = !frozen;
    };
    live.onClick = [this]
    {
        freeze.setToggleState(false, juce::dontSendNotification);
        capture.enabled.store(isShowing());
        following = true;
        selected = written;
        updateWindow();
    };
    fit.onClick = [this] { zoom.setValue(windowSamples() * 1.15); };
    spectralContrast.onClick = [this]
    {
        detailImage = {};
        updateWindow();
    };
    window.onValueChange = [this]
    {
        if (written > oldest() && (freeze.getToggleState() || !capture.isTransportRunning()))
        {
            const auto left = std::max(oldest(), selected - displayedWindowSamples);
            const auto previousSpan = std::max(displayedWindowSamples, static_cast<int>(zoom.getValue()));
            const auto start = following ? written - previousSpan
                                         : pinnedView.value_or(selected - (previousSpan + displayedWindowSamples) / 2);
            const auto available = written - left;
            if (available >= window.getMinimum() && windowSamples() > available)
                window.setValue(static_cast<double>(available), juce::dontSendNotification);
            following = false;
            selected = std::min(written, left + windowSamples());
            pinnedView = std::clamp(start, selected - visibleSamples(), left);
            cursor.setValue(static_cast<double>(selected), juce::dontSendNotification);
        }
        else
            pinnedView.reset();

        displayedWindowSamples = windowSamples();
        updateWindow();
    };
    zoom.onValueChange = [this] { pinnedView.reset(); repaint(); };
    cursor.onValueChange = [this]
    {
        following = false;
        pinnedView.reset();
        selected = static_cast<std::int64_t>(cursor.getValue());
        updateWindow();
    };
    history.resize(static_cast<std::size_t>(rate) * 30);
    updateWindow();
    startTimerHz(30);
}

SignalInspector::~SignalInspector() { capture.enabled.store(false); }

void SignalInspector::visibilityChanged()
{
    capture.enabled.store(isShowing());
}

std::int64_t SignalInspector::oldest() const
{
    return std::max<std::int64_t>(0, written - static_cast<std::int64_t>(history.size()));
}

float SignalInspector::sample(std::int64_t index) const
{
    return index >= oldest() && index < written ? history[index % history.size()] : 0.0f;
}

void SignalInspector::transform(std::int64_t end, int length, juce::dsp::FFT& fft)
{
    std::fill(fftData.begin(), fftData.end(), 0.0f);
    for (int i = 0; i < length; ++i)
        fftData[i] = sample(end - length + i)
                   * (.5f - .5f * std::cos(juce::MathConstants<float>::twoPi * i / (length - 1)));
    fft.performFrequencyOnlyForwardTransform(fftData.data(), true);
}

float SignalInspector::spectrumLevel(float position, int fftSize, int length, bool contrast) const
{
    const auto amplitudeAt = [&](float index)
    {
        index = std::clamp(index, 0.0f, fftSize * 0.5f);
        const int lo = std::min(static_cast<int>(index), fftSize / 2 - 1);
        return juce::jmap(index - lo, fftData[lo], fftData[lo + 1]) * 4 / length;
    };
    const auto amplitude = amplitudeAt(position);
    if (!contrast)
        return juce::Decibels::gainToDecibels(amplitude, -90.0f);

    // Sample past the center of the window's main lobe on both sides.
    const auto offset = std::max(2.0f * fftSize / length, position * 0.08f);
    const auto background = std::max({amplitudeAt(position - offset),
                                      amplitudeAt(position + offset), 0.000316f});
    return std::clamp(juce::Decibels::gainToDecibels(amplitude / background), 0.0f, 30.0f);
}

void SignalInspector::timerCallback()
{
    const auto read = capture.fifo.read(capture.fifo.getNumReady());
    if (!isShowing())
        return;
    const auto starts = capture.playbackStarts.load(std::memory_order_acquire);
    if (observedStarts != starts)
    {
        observedStarts = starts;
        following = true;
        pinnedView.reset();
        freeze.setToggleState(false, juce::dontSendNotification);
    }
    if (freeze.getToggleState())
        return;
    const int nextRate = capture.sampleRate.load();
    if (nextRate != rate)
    {
        rate = nextRate;
        history.assign(static_cast<std::size_t>(rate) * 30, 0.0f);
        spectrogram.clear(spectrogram.getBounds());
        contrastSpectrogram.clear(contrastSpectrogram.getBounds());
        written = selected = 0;
        nextColumn = hop;
        zoom.setRange(16, rate * 8.0, 1);
        zoom.setSkewFactorFromMidPoint(rate * .015);
        zoom.setValue(rate * 4.0);
        window.updateText();
    }
    const auto before = written;
    read.forEach([&](int index)
    {
        history[written % history.size()] = capture.samples[index];
        ++written;
    });
    if (written == before)
        return;

    for (; nextColumn <= written; nextColumn += hop)
    {
        transform(nextColumn, 2048, historyFft);
        const int column = static_cast<int>((nextColumn / hop) % columns);
        for (int y = 0; y < bins; ++y)
        {
            const auto position = frequency(y, rate) * 2048 / rate;
            const auto db = spectrumLevel(position, 2048, 2048, false);
            spectrogram.setPixelAt(column, bins - 1 - y, spectralColour(db));
            const auto peakContrast = spectrumLevel(position, 2048, 2048, true);
            contrastSpectrogram.setPixelAt(column, bins - 1 - y, spectralColour(peakContrast * 3 - 90));
        }
    }
    if (following)
        selected = written;
    else if (selected < std::min(written, oldest() + windowSamples()))
    {
        selected = std::min(written, oldest() + windowSamples());
        pinnedView.reset();
    }
    cursor.setRange(static_cast<double>(oldest()), static_cast<double>(written), 1);
    cursor.setValue(static_cast<double>(selected), juce::dontSendNotification);
    updateWindow();
}

void SignalInspector::updateWindow()
{
    const int length = windowSamples();
    transform(selected, length, windowFft);
    for (int y = 0; y < bins; ++y)
    {
        const float index = frequency(y, rate) * 8192 / rate;
        spectrum[y] = spectrumLevel(index, 8192, length, spectralContrast.getToggleState());
    }
    float energy = 0, peak = 0;
    for (auto i = std::max(oldest(), selected - length); i < selected; ++i)
    {
        const auto x = sample(i);
        energy += x * x;
        peak = std::max(peak, std::abs(x));
    }
    levelLabel.setText("RMS " + juce::String(std::sqrt(energy / length), 4)
                        + "   Peak " + juce::String(peak, 4), juce::dontSendNotification);
    timeLabel.setText(juce::String(selected / static_cast<double>(rate), 4) + " s   ·   #"
                       + juce::String(selected), juce::dontSendNotification);
    repaint();
}

std::int64_t SignalInspector::visibleSamples() const
{
    return std::max(windowSamples(), static_cast<int>(zoom.getValue()));
}

std::int64_t SignalInspector::viewStart() const
{
    const auto span = visibleSamples();
    if (!following && pinnedView)
        return *pinnedView;
    if (following)
        return written - span;
    return selected - (span + windowSamples()) / 2;
}

juce::Rectangle<int> SignalInspector::plot() const { return {12, 72, getWidth() - 230, getHeight() - 113}; }

void SignalInspector::mouseDown(const juce::MouseEvent& event)
{
    if (!plot().contains(event.getPosition()))
        return;
    const auto area = plot();
    pinnedView = viewStart();
    const auto clicked = *pinnedView + visibleSamples() * (event.x - area.getX()) / area.getWidth();
    dragOffset = clicked >= selected - windowSamples() && clicked <= selected ? selected - clicked : 0;
    following = false;
    mouseDrag(event);
}

void SignalInspector::mouseDrag(const juce::MouseEvent& event)
{
    if (!pinnedView)
        return;
    const auto area = plot();
    const auto x = std::clamp(event.x, area.getX(), area.getRight());
    selected = std::clamp(viewStart() + visibleSamples() * (x - area.getX()) / area.getWidth() + dragOffset,
                          oldest(), written);
    following = false;
    cursor.setValue(static_cast<double>(selected), juce::dontSendNotification);
    updateWindow();
}

void SignalInspector::mouseWheelMove(const juce::MouseEvent& event,
                                     const juce::MouseWheelDetails& wheel)
{
    const auto area = plot();
    if (!area.contains(event.getPosition()))
    {
        juce::Component::mouseWheelMove(event, wheel);
        return;
    }
    if (event.mods.isShiftDown() && !event.mods.isCommandDown())
    {
        // A mostly vertical trackpad gesture can still contain horizontal drift.
        const double delta = std::abs(wheel.deltaX) >= std::abs(wheel.deltaY)
                           ? wheel.deltaX : wheel.deltaY;
        if (delta == 0.0)
            return;
        const auto span = visibleSamples();
        const auto magnitude = std::max(1LL, std::llround(span * std::abs(delta)));
        const auto step = delta > 0.0 ? magnitude : -magnitude;
        following = false;
        pinnedView.reset();
        const auto earliestEnd = std::min(written, oldest() + windowSamples());
        selected = std::clamp(selected - static_cast<std::int64_t>(step),
                              earliestEnd, written);
        cursor.setValue(static_cast<double>(selected), juce::dontSendNotification);
        updateWindow();
        return;
    }
    if (!event.mods.isCommandDown() || wheel.deltaY == 0.0f)
    {
        juce::Component::mouseWheelMove(event, wheel);
        return;
    }

    const auto previousSpan = visibleSamples();
    const double position = (event.x - area.getX()) / static_cast<double>(area.getWidth());
    const double anchor = viewStart() + position * previousSpan;
    const auto newSpan = previousSpan * std::exp(-2.0 * wheel.deltaY);
    zoom.setValue(newSpan);
    if (!following)
    {
        const auto start = static_cast<std::int64_t>(std::llround(anchor - position * visibleSamples()));
        const auto span = visibleSamples();
        if (span >= windowSamples())
            pinnedView = std::clamp(start, selected - span, selected - windowSamples());
    }
    repaint();
}

void SignalInspector::resized()
{
    freeze.setBounds(12, 4, 76, 26);
    live.setBounds(94, 4, 48, 26);
    fit.setBounds(149, 4, 113, 26);
    windowLabel.setBounds(275, 4, 66, 26);
    window.setBounds(341, 4, 262, 26);
    zoomLabel.setBounds(12, 34, 79, 26);
    zoom.setBounds(93, 34, 170, 26);
    timeLabel.setBounds(275, 34, 194, 26);
    levelLabel.setBounds(470, 34, 240, 26);
    spectralContrast.setBounds(710, 34, std::max(0, getWidth() - 722), 26);
    cursor.setBounds(12, getHeight() - 32, getWidth() - 24, 26);
}

void SignalInspector::paintDetailedSpectrum(juce::Graphics& g, juce::Rectangle<int> area,
                                            std::int64_t start, std::int64_t span)
{
    const int length = windowSamples();
    const int fftSize = juce::nextPowerOfTwo(std::min(8192, length * 2));
    const int count = std::max(1, static_cast<int>(std::min<std::int64_t>(
        span, std::min(area.getWidth(), fftSize >= 4096 ? 192 : 384))));
    // A frozen viewport reuses its columns until its bounds or analysis window change.
    if (!detailImage.isValid() || detailImage.getWidth() != count
        || start != detailStart || span != detailSpan || length != detailWindow
        || rate != detailRate || std::min(written, start + span) != detailWritten)
    {
        if (detailFft == nullptr || detailFft->getSize() != fftSize)
            detailFft = std::make_unique<juce::dsp::FFT>(juce::roundToInt(std::log2(fftSize)));
        detailImage = juce::Image(juce::Image::RGB, count, bins, false);
        juce::Image::BitmapData pixels(detailImage, juce::Image::BitmapData::writeOnly);
        const bool contrast = spectralContrast.getToggleState();
        for (int x = 0; x < count; ++x)
        {
            const auto end = start + span * (2 * x + 1) / (2 * count) + 1;
            const bool available = end > oldest() && end <= written;
            if (available)
                transform(end, length, *detailFft);
            for (int y = 0; y < bins; ++y)
            {
                auto colour = panel;
                if (available)
                {
                    const float position = frequency(y, rate) * fftSize / rate;
                    const auto db = spectrumLevel(position, fftSize, length, contrast);
                    colour = spectralColour(contrast ? db * 3 - 90 : db);
                }
                pixels.setPixelColour(x, bins - 1 - y, colour);
            }
        }
        detailStart = start;
        detailSpan = span;
        detailWindow = length;
        detailRate = rate;
        detailWritten = std::min(written, start + span);
    }
    g.drawImage(detailImage, area.toFloat());
}

void SignalInspector::paint(juce::Graphics& g)
{
    const auto area = plot();
    const auto spectral = area.withTrimmedBottom(waveHeight);
    const auto waveform = area.withTrimmedTop(spectral.getHeight());
    const auto instant = spectral.withX(area.getRight() + 55).withWidth(150);
    const bool contrast = spectralContrast.getToggleState();
    g.setColour(panel);
    g.fillRect(area);
    g.fillRect(instant);
    const auto start = viewStart();
    const auto span = visibleSamples();
    const auto xFor = [&](std::int64_t index)
    {
        return area.getX() + static_cast<float>(index - start) * area.getWidth() / span;
    };
    {
        juce::Graphics::ScopedSaveState clip(g);
        g.reduceClipRegion(spectral);
        g.setImageResamplingQuality(juce::Graphics::lowResamplingQuality);
        if (span < static_cast<std::int64_t>(area.getWidth()) * hop / 4)
            paintDetailedSpectrum(g, spectral, start, span);
        else for (auto end = std::max(hop * (start / hop), hop * (oldest() / hop + 1));
                  end < nextColumn && end <= start + span + hop; end += hop)
        {
            const int x = static_cast<int>(std::floor(xFor(end - hop)));
            const int right = static_cast<int>(std::ceil(xFor(end)));
            g.drawImage(contrast ? contrastSpectrogram : spectrogram, x, spectral.getY(), right - x, spectral.getHeight(),
                        static_cast<int>((end / hop) % columns), 0, 1, bins);
        }
    }
    const auto yFor = [&](float value) { return waveform.getCentreY() - value * waveform.getHeight() * .47f; };
    g.setColour(muted.withAlpha(.38f));
    g.drawHorizontalLine(waveform.getCentreY(), area.getX(), area.getRight());
    {
        juce::Graphics::ScopedSaveState clip(g);
        g.reduceClipRegion(waveform);
        g.setColour(accent);
        if (span <= area.getWidth())
        {
            for (auto i = std::max(oldest(), start); i < std::min(written, start + span); ++i)
            {
                const auto y = yFor(sample(i));
                g.drawLine(xFor(i), y, xFor(i + 1), y);
                g.fillEllipse(xFor(i) - 1.4f, y - 1.4f, 2.8f, 2.8f);
            }
        }
        else
        {
            for (int pixel = 0; pixel < area.getWidth(); ++pixel)
            {
                const auto first = std::max(oldest(), start + span * pixel / area.getWidth());
                const auto end = std::min(written, start + span * (pixel + 1) / area.getWidth());
                if (end <= first)
                    continue;
                float lo = sample(first), hi = lo;
                for (auto i = first + 1; i < end; ++i)
                {
                    lo = std::min(lo, sample(i));
                    hi = std::max(hi, sample(i));
                }
                g.drawVerticalLine(area.getX() + pixel, yFor(hi), std::max(yFor(hi) + 1, yFor(lo)));
            }
        }
    }
    const auto windowStart = std::max(oldest(), selected - windowSamples());
    if (selected >= start && windowStart <= start + span)
    {
        const float left = std::clamp(xFor(windowStart), static_cast<float>(area.getX()),
                                      static_cast<float>(area.getRight()));
        const float right = std::clamp(xFor(selected), static_cast<float>(area.getX()),
                                       static_cast<float>(area.getRight()));
        const float boxLeft = std::max(static_cast<float>(area.getX()), std::min(left, right - 4.0f));
        const juce::Rectangle<float> selection(boxLeft, static_cast<float>(area.getY() + 1),
                                               std::max(4.0f, right - left),
                                               static_cast<float>(area.getHeight() - 2));
        g.setColour(accent.withAlpha(.15f));
        g.fillRect(selection);
        g.setColour(accent);
        g.drawRect(selection, 1.4f);
    }
    juce::Path response;
    for (int i = 0; i < bins; ++i)
    {
        const auto level = contrast ? spectrum[i] / 30.0f : (spectrum[i] + 90.0f) / 90.0f;
        const float x = instant.getX() + instant.getWidth() * std::clamp(level, 0.0f, 1.0f);
        const float y = instant.getBottom() - (instant.getHeight() - 1.0f) * i / (bins - 1);
        if (i == 0) response.startNewSubPath(x, y); else response.lineTo(x, y);
    }
    g.strokePath(response, juce::PathStrokeType(1.4f));
    g.setColour(ink);
    g.setFont(12.0f);
    g.drawText(contrast ? "dB above local floor" : "Window spectrum",
               instant.withY(54).withHeight(18), juce::Justification::centredLeft);
    const auto dbAxis = instant.withY(instant.getBottom() + 3).withHeight(18);
    g.drawText(contrast ? "0" : "-90", dbAxis, juce::Justification::centredLeft);
    g.drawText(contrast ? "+30 dB" : "0 dBFS", dbAxis, juce::Justification::centredRight);
    for (const int hz : {50, 100, 250, 500, 1000, 2500, 5000, 10000})
    {
        const float unit = std::log(hz / 40.0f) / std::log(std::min(20000.0, rate * .5) / 40.0);
        if (unit <= 1)
            g.drawText(juce::String(hz), area.getRight() + 5,
                       juce::roundToInt(spectral.getBottom() - unit * spectral.getHeight()) - 6,
                       45, 12, juce::Justification::centredLeft);
    }
    g.drawText(juce::String(span * 1000.0 / rate, 2) + " ms visible",
               area.getX(), area.getBottom() + 1, 140, 16, juce::Justification::centredLeft);
}
